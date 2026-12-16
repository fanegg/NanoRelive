# Adapted from TAEHV, Copyright (c) 2025 Ollin Boer Bohan (MIT).
"""Wan 2.1 tiny video autoencoder with separate source, render and decoder histories."""


import torch
from torch import nn
from torch.nn import functional as F



def conv(inputs, outputs, **kwargs):
    return nn.Conv2d(inputs, outputs, 3, padding=1, **kwargs)


class MemoryBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(
            conv(2 * width, width), nn.ReLU(), conv(width, width), nn.ReLU(), conv(width, width),
        )

    def forward(self, x, previous):
        return F.relu(x + self.conv(torch.cat((x, previous), 1)))


class TemporalPool(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.conv = nn.Conv2d(width * stride, width, 1, bias=False)

    def forward(self, x):
        return self.conv(x.reshape(-1, self.conv.in_channels, *x.shape[-2:]))


class TemporalGrow(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.conv = nn.Conv2d(width, width * stride, 1, bias=False)

    def forward(self, x):
        return self.conv(x).reshape(-1, *x.shape[1:])


class SoftClamp(nn.Module):
    def forward(self, x):
        return (x / 3).tanh() * 3


class VideoCodec(nn.Module):
    """The time axis is the batch axis of each 2D layer. Use one instance per video."""

    def __init__(self):
        super().__init__()
        encoder = [conv(3, 64), nn.ReLU()]
        for stride in (2, 2, 1):
            encoder.extend([TemporalPool(64, stride), conv(64, 64, stride=2, bias=False)])
            encoder.extend(MemoryBlock(64) for _ in range(3))
        self.encoder = nn.ModuleList([*encoder, conv(64, 16)])

        decoder = [SoftClamp(), conv(16, 256), nn.ReLU()]
        for width, out, stride in [(256, 128, 1), (128, 64, 2), (64, 64, 2)]:
            decoder.extend(MemoryBlock(width) for _ in range(3))
            decoder.extend([nn.Upsample(scale_factor=2), TemporalGrow(width, stride), conv(width, out, bias=False)])
        self.decoder = nn.ModuleList([*decoder, nn.ReLU(), conv(64, 3)])
        self.memory = {}
        self.pending = {}

    @classmethod
    def load(cls, path, device):
        model = cls()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        return model.eval().to(device=device, dtype=torch.float16)

    def reset(self):
        self.memory.clear()
        self.pending.clear()

    def detach_history(self):
        for cache in self.memory.values():
            for key, tensor in cache.items():
                cache[key] = tensor.detach()
        self.pending = {key: value.detach() for key, value in self.pending.items()}

    def _run(self, layers, x, stream):
        cache = self.memory.setdefault(stream, {})
        for i, layer in enumerate(layers):
            if isinstance(layer, MemoryBlock):
                previous = cache[i] if i in cache else torch.zeros_like(x[:1])
                cache[i] = x[-1:].clone()
                if x.requires_grad:
                    from torch.utils.checkpoint import checkpoint
                    x = checkpoint(_apply_memory, layer, x, previous, use_reentrant=False)
                else:
                    x = layer(x, torch.cat([previous, x[:-1]]))
            else:
                x = layer(x)
        return x

    def encode(self, rgb, stream):
        scaled = (rgb.float() * 2 - 1).bfloat16()
        pixels = (scaled * 0.5 + 0.5).clamp(0, 1).half()
        if stream not in self.pending:
            padded = torch.cat([pixels, pixels[-1:].expand(3, -1, -1, -1)])
            result = self._run(self.encoder, padded, stream)
            self.memory[stream] = {}
            self._run(self.encoder, pixels[:-1], stream)
        else:
            # Concatenate along time in BTCHW, including for channel-last source clips.
            actual = torch.cat([self.pending[stream][None], pixels[None]], dim=1)[0]
            encoded = self._run(self.encoder, actual[:-1], stream)
            committed = self.memory[stream].copy()
            pixels = actual
            provisional = self._run(self.encoder, pixels[-1:].expand(4, -1, -1, -1), stream)
            self.memory[stream] = committed
            result = torch.cat([encoded[1:], provisional])
        self.pending[stream] = pixels[-1:].clone()
        return result[None].bfloat16()

    def conditions(self, source, render, alpha, first):
        reference = self.encode(source.float() / 255, "source")
        mask = (alpha > 1e-4).bfloat16() * 2 - 1
        size = tuple(pixel // 8 for pixel in alpha.shape[-2:])
        mask = F.interpolate(mask[:, None], size=size, mode="bilinear", align_corners=False)
        if first:
            mask = torch.cat((mask[:1].repeat_interleave(4, dim=0), mask[1:]))
        return reference, self.encode(render, "render"), mask.reshape(1, 3, 4, *size)

    def decode(self, latents, first):
        pixels = self._run(self.decoder, latents[0].half(), "decoder").clamp_(0, 1)
        return pixels[3:] if first else pixels


def _apply_memory(layer, x, previous):
    return layer(x, torch.cat([previous, x[:-1]]))
