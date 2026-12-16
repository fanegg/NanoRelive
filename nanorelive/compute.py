"""Reproduce the major-operator FLOP counts in the paper with shape-only tensors."""

import json
from statistics import mean

import torch
from torch.utils.flop_counter import FlopCounterMode

from .codec import VideoCodec
from .generator import Generator, frequencies


def tensor(*shape):
    return torch.empty(*shape, device="meta")


def count(function, *args):
    with FlopCounterMode(display=False) as counter:
        function(*args)
    return counter.get_total_flops()


def refiner(model, views):
    prompt = tensor(1, 512, 4096)
    memory = model.scene_memory.projection(tensor(1, views * 64, 768))
    cache = [{} for _ in model.blocks]
    for frames in (3, 6):
        model(tensor(1, frames, 36, 60, 104), prompt, cache)
        model(tensor(1, 3, 36, 60, 104), prompt, cache, memory)
        # Only scene attention persists across blocks.
        for slot in cache:
            del slot["k"], slot["v"]


def video_codec(codec):
    codec.reset()
    for frames in (9, 12):
        clips = tensor(frames, 3, 480, 832)
        codec.conditions(clips, clips, tensor(frames, 480, 832), frames == 9)
        codec.decode(tensor(1, 3, 16, 60, 104), frames == 9)


@torch.no_grad()
def profile():
    """Count two FLOPs per MAC for matmuls, convolutions and attention."""
    from dvlt.evaluation.models import construct_network

    builder = construct_network(dict(family="loopvim", depth=24, capacity=64, seed=0)).eval().to("meta")
    # RoPE only changes values. Its data-dependent position lookup cannot run on meta tensors.
    for layer in builder.modules():
        if type(layer).__name__ in ("RoPE2D", "RotaryPositionEmbedding2D"):
            layer.forward = lambda x, *args, **kwargs: x
    with torch.device("meta"):
        generator = Generator().eval()
        generator.frequencies = frequencies("meta")
        codec = VideoCodec().half().eval()

    builder.decode_chunk_size = 8
    geometry = {n: count(builder.forward_inference, tensor(1, n, 3, 504, 504))
                for n in (2, 4, 8, 16, 24, 32, 50, 100)}
    builder.decode_chunk_size = 21
    views = (1, 4, 8, 16, 21)
    source = {n: count(builder.forward_inference, tensor(1, n, 3, 280, 490)) for n in views}
    denoiser = {n: count(refiner, generator, n) for n in views}
    codec_flops = count(video_codec, codec)

    def per_frame(cost):
        static = mean(cost[n] for n in views[:-1])
        return (static + cost[21]) / (2 * 21 * 1e12)

    totals = {n: source[n] + denoiser[n] + codec_flops for n in views}
    return dict(geometry=geometry, source=source, refiner=denoiser, codec=codec_flops,
                geometry_tflops=mean(geometry.values()) / 1e12,
                raw_tflops_per_frame=per_frame(source), refined_tflops_per_frame=per_frame(totals))


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(profile(), indent=2))
