"""Build a scene once, preview it on the client and refine a stream of camera samples."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .demo import block_indices, refine_blocks
from .render import gaussian_layer, moved_view, rasterize, scene_scale, transform
from .scene import builder_rgb, encode_scene


def preview_bytes(layer):
    """The browser needs only quantized positions, sRGB and log radius."""
    points = layer["means"].float()
    lo = points.amin(0)
    span = (points.amax(0) - lo).clamp(min=1e-8)
    grid = ((points - lo) / span * 65535).round().clamp(0, 65535)
    c = layer["colors"].float().clamp(0, 1)
    srgb = torch.where(c < .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055)
    radius = torch.log2(layer["scales"].float().clamp(min=1e-10)).mean(dim=-1, keepdim=True)
    colors = torch.cat([(255 * srgb).round(), ((radius + 14) * 16).round().clamp(0, 255)], dim=1)
    return (torch.cat([lo, span]).cpu().numpy().astype("<f4").tobytes()
            + grid.int().cpu().numpy().astype("<u2").tobytes()
            + colors.byte().cpu().numpy().tobytes())


@dataclass
class Scene:
    source: torch.Tensor
    tokens: torch.Tensor
    layers: list
    poses: np.ndarray
    intrinsics: np.ndarray
    offsets: np.ndarray
    scale: float
    selected: int = 0
    seed: int = 42
    fps: float = 12.0

    @classmethod
    @torch.no_grad()
    def build(cls, builder, frames=None, example=None):
        device = next(builder.parameters()).device
        mask = None
        if example is None:
            native = frames.float() / 255
            images = builder_rgb(native)
        else:
            rgb = torch.from_numpy(example["rgb"]).permute(2, 0, 1)[None].float() / 255
            mask = torch.from_numpy(example["mask"]).to(device)
            resize = dict(mode="bicubic", align_corners=False, antialias=True)
            native = F.interpolate(rgb, tuple(example["size"]), **resize).clamp(0, 1)
            images = F.interpolate(native, mask.shape, **resize).clamp(0, 1)
        torch.backends.cuda.matmul.allow_tf32 = False
        state = encode_scene(builder, images)
        world = state["world_points"].to(device)
        scale = scene_scale(world)
        layers, selected = [], 0
        for i, image in enumerate(images):
            layer = gaussian_layer(image.to(device), state["depth"][i, ..., 0].to(device),
                                   state["camera_to_world"][i].to(device), state["intrinsics"][i].to(device),
                                   edit_mask=mask)
            if mask is not None:
                hit = layer.pop("selected")
                selected = int(hit.sum())
                order = torch.cat([(~hit).nonzero().flatten(), hit.nonzero().flatten()])
                layer = {k: v[order].contiguous() for k, v in layer.items()}
            layers.append(layer)
        source = (native * 255).round().byte()
        tokens = state["scene_tokens"].to(device)
        if example is not None:
            source = source.contiguous(memory_format=torch.channels_last)
            return cls(source, tokens, layers, example["pose"], example["k"], example["offset"],
                       scale, selected, int(example["seed"]), float(example["fps"]))
        intrinsics = state["intrinsics"].numpy().copy()
        intrinsics[:, 0] *= native.shape[-1] / images.shape[-1]
        intrinsics[:, 1] *= native.shape[-2] / images.shape[-2]
        return cls(source, tokens, layers, state["camera_to_world"].numpy(), intrinsics,
                   np.zeros((len(native), 3)), scale)

    def metadata(self):
        frames = [dict(pose=p.tolist(), k=k.tolist(), edit=t.tolist(), source=i % len(self.layers))
                  for i, (p, k, t) in enumerate(zip(self.poses, self.intrinsics, self.offsets, strict=True))]
        clouds = [dict(n=len(layer["means"]), selected=self.selected) for layer in self.layers]
        if self.selected:
            clouds[0]["pivot"] = self.layers[0]["means"][-self.selected:].median(0).values.tolist()
        return dict(frames=frames, clouds=clouds, fps=self.fps, size=list(self.source.shape[-2:]))

    def render(self, frame, sample):
        if (len(sample) not in (8, 9, 13) or not np.isfinite(sample).all() or
                max(abs(v) for v in sample[:8]) > 100 or not 0 <= frame < len(self.poses)):
            raise ValueError("Invalid frame or camera coordinates")
        anchor = sample[8] if len(sample) >= 9 else 0
        if not isinstance(anchor, int) or not 0 <= anchor <= len(self.poses):
            raise ValueError("Invalid camera anchor")
        camera = anchor - 1 if anchor else frame
        view = moved_view(self.poses[camera], sample[:5], self.scale)
        device = self.tokens.device
        k = torch.as_tensor(self.intrinsics[camera], device=device)
        index = frame % len(self.layers)
        rotation = sample[9:] if len(sample) == 13 else None
        layer = transform(self.layers[index], self.selected, self.offsets[frame] + sample[5:8], rotation)
        return rasterize(layer, None, k, view=torch.as_tensor(view, device=device), hw=self.source.shape[-2:])

    def conditions(self, plan):
        for ids, used in block_indices(len(plan)):
            fields = [self.render(**plan[i]) for i in ids[:used]]
            fields.extend([fields[-1]] * (len(ids) - used))
            rgb, alpha = zip(*fields, strict=True)
            refs = [plan[i]["frame"] % len(self.source) for i in ids]
            yield self.source[refs], torch.stack(rgb), torch.stack(alpha), used

    def refine(self, plan, generator, codec, *, start_block=0):
        """Rebuild the unedited causal prefix when seeking to a later block."""
        prefix = 0 if not start_block else 9 + (start_block - 1) * 12
        if not 0 <= prefix < len(self.poses) or not 1 <= len(plan) <= 1440:
            raise ValueError("Invalid replay interval")
        rows = [dict(frame=i, sample=[0] * 8) for i in range(prefix)] + plan
        stream = refine_blocks(self.conditions(rows), self.tokens, generator, codec, self.seed)
        for i, frames in enumerate(stream):
            if i >= start_block:
                yield frames
