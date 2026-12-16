"""Training initialization, parameter ownership and one microbatch of joint replay."""

from functools import partial
from pathlib import Path
import math

from safetensors.torch import load_file
import torch
from torch.utils.checkpoint import checkpoint

from .generator import Generator
from .replay import blocks, build_scene, prepare
from .scene import load_builder
from .weights import model_directory


def learning_rate_factor(update, recipe):
    """The first successful optimizer update is numbered one."""
    warmup, horizon = recipe["warmup_updates"], recipe["lr_horizon"]
    if not 1 <= update <= horizon:
        raise ValueError(f"Update must be in [1, {horizon}]")
    if update <= warmup:
        return update / warmup
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (update - warmup) / (horizon - warmup)))


def upstream_models(loopvim, inspatio, device):
    """Initialize the backbone and all 30 scene-attention branches from the two base models."""
    from dvlt.evaluation.models import construct_network

    builder = construct_network(dict(family="loopvim", depth=24, capacity=64, seed=0))
    state = load_file(str(loopvim))
    if any(k.startswith("backbone.") for k in state):
        state = {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
    builder.load_state_dict(state, strict=True)
    del state

    with torch.device("meta"):
        generator = Generator()
    native = {k.removeprefix("model."): v for k, v in load_file(str(inspatio)).items()}
    with torch.random.fork_rng(devices=[]):
        # Continue from the CPU RNG position just before the two projection layers.
        state_path = Path(__file__).with_name("assets") / "projection-rng.bin"
        torch.set_rng_state(torch.frombuffer(bytearray(state_path.read_bytes()), dtype=torch.uint8))
        projection = generator.scene_memory.projection.to_empty(device="cpu")
        for module in projection:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    state, used = {}, set()
    for name, template in generator.state_dict().items():
        if name.startswith("scene_memory."):
            tensor = template
        elif ".cross_attn.output." in name:
            tensor = torch.zeros_like(template, device="cpu")
        else:
            key = name.replace(".original.", ".")
            # The pretrained weights enter the generator in BF16 before FP32 joint training.
            tensor = native[key].bfloat16().float()
            used.add(key)
        state[name] = tensor
    if native.keys() != used:
        raise ValueError("Unexpected tensors in the InSpatio checkpoint")
    generator.load_state_dict(state, strict=True, assign=True)
    return builder.float().to(device), generator.float().to(device)


def load_models(weights, device, *, loopvim=None, inspatio=None):
    if loopvim is not None or inspatio is not None:
        if loopvim is None or inspatio is None or weights is not None:
            raise ValueError("Specify both upstream checkpoints together, or a NanoRelive weights directory")
        builder, generator = upstream_models(loopvim, inspatio, device)
    else:
        directory = model_directory(weights)
        builder, generator = load_builder(directory, device), Generator.load(directory, device)
    builder.decode_chunk_size = 21
    return builder.eval(), generator.eval()


def checkpoint_builder(builder):
    modules = [*builder.recurrent_blocks, builder.depth_decoder, builder.ray_decoder,
               *builder.patch_embed_encoder.blocks]
    for layer in modules:
        layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)


def configure(builder, generator, recipe, smoke=False):
    """Return mutually exclusive optimizer groups. The codec is always frozen."""
    builder.eval().requires_grad_(not smoke)
    generator.eval().requires_grad_(not smoke)
    generator.checkpoint_blocks = not smoke
    if smoke:
        generator.head.requires_grad_(True)
    else:
        checkpoint_builder(builder)
    groups = {name: [] for name in recipe["learning_rates"]}
    if not smoke:
        memory = groups["memory"]
        memory.extend(generator.scene_memory.projection.parameters())
        for block in generator.blocks:
            attention = block.original.cross_attn
            for module in (attention.k, attention.v, attention.output, attention.norm_k):
                memory.extend(module.parameters())
    owned = {id(p) for p in groups["memory"]}
    groups["generator"] = [p for p in generator.parameters() if p.requires_grad and id(p) not in owned]
    for name, parameter in builder.named_parameters():
        if parameter.requires_grad:
            groups["image_encoder" if name.startswith("patch_embed_encoder.") else "scene_builder"].append(parameter)
    if not smoke and not all(groups.values()):
        raise ValueError("Missing trainable parameter group")
    return [dict(name=name, params=params, lr=recipe["learning_rates"][name])
            for name, params in groups.items() if params]


def microbatch(sample, builder, generator, codec, perceptual, geometry_loss, accumulation):
    """Backpropagate each block immediately, keeping the shared source graph to the last block."""
    device = next(builder.parameters()).device
    clip = sample.clip.to(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    scene, prediction = build_scene(builder, clip)
    conditions = prepare(scene, clip, sample.schedule)
    geometry = geometry_loss(prediction, clip, sample.family.partition("/")[0])
    signals = {}
    hooks = []
    for key, tensor in (("render", conditions.render), ("tokens", conditions.memory)):
        if tensor.requires_grad:
            def receive(gradient, name=key):
                signals[name] = torch.isfinite(gradient).all()
            hooks.append(tensor.register_hook(receive))
    image_total = 0.0
    for ids, output, last in blocks(conditions, sample.schedule, generator, codec, sample.seed):
        image = perceptual.loss(output, clip.target_rgb[ids]) * (len(ids) / len(sample.schedule))
        objective = image + geometry if last else image
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite training loss")
        signals.clear()
        (objective / accumulation).backward(retain_graph=not last)
        if len(signals) != len(hooks) or not all(signals.values()):
            raise FloatingPointError("A source gradient is missing or nonfinite")
        image_total += float(image.detach())
        del output, objective, image
    for hook in hooks:
        hook.remove()
    codec.reset()
    return image_total, float(geometry.detach())
