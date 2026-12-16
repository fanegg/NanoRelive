"""Calibrated rendering and causal replay shared by training and evaluation."""

from dataclasses import dataclass
from itertools import permutations

import torch

from .generator import fixed_prompt
from .render import gaussian_layer, rasterize
from .scene import scene_fields


@torch.no_grad()
def target_cameras(predicted, clip):
    """Match the scale of predicted and reference source points in the source camera frame."""
    from dvlt.common.rays import compute_world_rays

    rays = compute_world_rays(clip.target_pose[None], clip.target_k[None], 480, 832)
    valid = clip.valid & torch.isfinite(predicted).all(-1) & torch.isfinite(clip.points).all(-1)
    if not valid.any():
        raise ValueError("No common valid source points")
    norms = []
    for points in (predicted, clip.points):
        safe = torch.where(valid[..., None], points.float(), 0)
        norms.append(safe.norm(dim=-1).sum() / valid.float().sum())
    scale = (norms[0] / norms[1].clamp_min(1e-6)).clamp(1e-3, 1e3)
    aligned = torch.cat([rays[..., :3], rays[..., 3:] * scale], dim=-1)
    cameras = clip.target_pose.clone()
    cameras[:, :3, 3] = aligned[0, :, 0, 0, 3:]
    if not torch.isfinite(cameras).all() or (clip.target_k[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Invalid target camera")
    return cameras


def reference_views(coverage, ids, first):
    """Assign the three highest-coverage views to distinct latent time slots."""
    sizes = (1, 4, 4) if first else (4, 4, 4)
    start, scores = 0, []
    for size in sizes:
        group = [coverage[i] for i in ids[start:start + size]]
        scores.append([sum(column) for column in zip(*group, strict=True)])
        start += size
    totals = [sum(column) for column in zip(*scores, strict=True)]
    best = sorted(range(len(totals)), key=lambda v: (-totals[v], v))[:3]
    if len(best) != 3 or len(ids) != start:
        raise ValueError("Need three or more source views and a complete block")
    assignment = min(permutations(best), key=lambda p: (-sum(scores[j][v] for j, v in enumerate(p)), p))
    return [v for v, size in zip(assignment, sizes, strict=True) for _ in range(size)]


@dataclass
class Conditions:
    source: torch.Tensor
    memory: torch.Tensor
    render: torch.Tensor
    alpha: torch.Tensor
    coverage: dict[int, list[int]]
    video: bool


def build_scene(builder, clip):
    """Run the fixed 24 iterations in evaluation mode, optionally retaining gradients."""
    if builder.training:
        raise ValueError("Use the fixed-depth scene builder in eval mode")
    prediction = builder.forward_train(clip.images[None], return_features=True)
    fields = scene_fields(builder, clip.images, prediction)
    prediction.pop("final_recurrent_tokens", None)
    prediction.pop("final_scene_memory", None)
    return fields, prediction


def prepare(scene, clip, schedule, *, on_ready=None):
    cameras = target_cameras(scene["world_points"], clip)
    layers = [gaussian_layer(rgb, scene["depth"][i, ..., 0].float(), scene["camera_to_world"][i],
                             scene["intrinsics"][i]) for i, rgb in enumerate(clip.images)]
    if on_ready is not None:
        on_ready()
    if not clip.video:
        merged = {k: torch.cat([layer[k] for layer in layers]) for k in layers[0]}
    render, alpha, coverage = [], [], {}
    needed = set(schedule)
    for i, (pose, k) in enumerate(zip(cameras, clip.target_k, strict=True)):
        image, mask = rasterize(layers[i] if clip.video else merged, pose, k)
        render.append(image)
        alpha.append(mask)
    rgb, opacity = torch.stack(render), torch.stack(alpha)
    if not torch.isfinite(rgb).all() or not torch.isfinite(opacity).all():
        raise FloatingPointError("Nonfinite Gaussian rendering")
    if not clip.video and len(layers) > 1:
        with torch.no_grad():
            for i in sorted(needed):
                coverage[i] = [int((rasterize(layer, cameras[i], clip.target_k[i])[1] >= 1e-4).sum())
                               for layer in layers]
    return Conditions(clip.source_rgb, scene["scene_tokens"], rgb, opacity, coverage, clip.video)


def blocks(conditions, schedule, generator, codec, seed):
    """Yield one supervised block at a time. A new invocation resets all temporal state."""
    if len(schedule) < 9 or (len(schedule) - 9) % 12:
        raise ValueError("Use a nine-frame opening followed by complete twelve-frame blocks")
    device = conditions.source.device
    rng = torch.Generator(device=device).manual_seed(seed)
    prompt = fixed_prompt(device)
    memory = generator.scene_memory.projection(conditions.memory.flatten(0, 1)[None])
    codec.reset()
    history = None
    cache = None if torch.is_grad_enabled() else [{} for _ in generator.blocks]
    start = 0
    while start < len(schedule):
        first = start == 0
        ids = schedule[start:start + (9 if first else 12)]
        if conditions.video:
            refs = ids
        elif len(conditions.source) == 1:
            refs = [0] * len(ids)
        else:
            refs = reference_views(conditions.coverage, ids, first)
        inputs = codec.conditions(conditions.source[refs], conditions.render[ids], conditions.alpha[ids], first)
        latent = generator.refine(*inputs, history, prompt, memory, rng, cache=cache)
        output = codec.decode(latent, first).float()
        if len(output) != len(ids) or not torch.isfinite(output).all():
            raise FloatingPointError("Invalid generated block")
        history = latent.detach()
        codec.detach_history()
        start += len(ids)
        yield ids, output, start == len(schedule)
        del output, latent, inputs
