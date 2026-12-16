"""Render a short video from a preset moving camera with NanoRelive."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from .codec import VideoCodec
from .generator import Generator, fixed_prompt
from .render import render_video
from .scene import builder_rgb, encode_scene, load_builder
from .video import read_video, save_video
from .weights import model_directory


def block_indices(length):
    """Match the causal codec. Pad only the final input block and trim its output."""
    start = 0
    while start < length:
        size = 9 if start == 0 else 12
        used = min(size, length - start)
        yield list(range(start, start + used)) + [length - 1] * (size - used), used
        start += size


@torch.no_grad()
def refine_blocks(stream, tokens, generator, codec, seed):
    """Keep the one-step refiner and the causal codec in sync for a single camera take."""
    device = next(generator.parameters()).device
    prompt = fixed_prompt(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    memory = generator.scene_memory.projection(tokens.flatten(0, 1)[None].to(device))
    history = None
    cache = [{} for _ in generator.blocks]
    codec.reset()
    for source, rgb, alpha, used in stream:
        torch.backends.cuda.matmul.allow_tf32 = True
        first = history is None
        inputs = codec.conditions(source.to(device), rgb.to(device), alpha.to(device), first)
        history = generator.refine(*inputs, history, prompt, memory, rng, cache=cache)
        frames = codec.decode(history, first).float()
        if len(frames) != len(source) or not torch.isfinite(frames).all():
            raise ValueError("Invalid generated frames")
        yield (frames[:used] * 255).round().byte().cpu()


def synthesize(source, scene, rgb, alpha, generator, codec, seed):
    stream = ((source[ids], rgb[ids], alpha[ids], used) for ids, used in block_indices(len(source)))
    outputs = []
    for frames in refine_blocks(stream, scene["scene_tokens"], generator, codec, seed):
        outputs.append(frames)
        print(f"Refined {sum(map(len, outputs))}/{len(source)} frames", flush=True)
    return torch.cat(outputs)


@torch.no_grad()
def replay(video, output, weights, tae, seed, *, trajectory=None):
    device = torch.device("cuda:0")
    plan = None
    if trajectory is not None:
        with np.load(trajectory, allow_pickle=False) as data:
            plan = dict(data)
    native, clock = read_video(video, window=plan.get("window") if plan else None)
    print(f"Reconstructing {len(native)} frames at {float(clock):g} fps", flush=True)
    codec = VideoCodec.load(tae, device)
    directory = model_directory(weights)
    builder = load_builder(directory, device)
    builder.decode_chunk_size = 8
    torch.backends.cuda.matmul.allow_tf32 = False
    scene = encode_scene(builder, builder_rgb(native))
    del builder
    print("Rendering the camera path", flush=True)
    rgb, alpha = render_video(scene, device, plan)
    source = (native * 255).round().byte()
    if plan is not None:
        source = source.contiguous(memory_format=torch.channels_last)
    del native
    torch.cuda.empty_cache()
    print("Loading the one-step refiner", flush=True)
    generator = Generator.load(directory, device)
    frames = synthesize(source, scene, rgb, alpha, generator, codec, seed)
    save_video(frames, clock, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Short input video")
    parser.add_argument("--output", type=Path, required=True, help="New .mp4 file")
    parser.add_argument("--weights", type=Path, help="Local model directory. Omit to use the Hugging Face Hub.")
    parser.add_argument("--tae", type=Path, help="Path to taew2_1.pth, by default in the local weights directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trajectory", type=Path, help="Camera poses and optional edit masks (.npz)")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        parser.error("Choose a new .mp4 output file")
    tae = args.tae or (args.weights or Path("weights")) / "taew2_1.pth"
    if not tae.is_file():
        parser.error(f"Missing {tae}. Download the Wan 2.1 tiny autoencoder as described in the README.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Video replay needs an NVIDIA CUDA GPU with BF16 support")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    start = time.perf_counter()
    replay(args.video, args.output, args.weights, tae, args.seed, trajectory=args.trajectory)
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"Saved {args.output} in {time.perf_counter() - start:.1f} s (peak GPU allocation {peak:.2f} GiB)")


if __name__ == "__main__":
    main()
