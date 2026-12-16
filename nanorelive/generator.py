# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NanoRelive's one-step refiner, adapted from the InSpatio-World 1.5 causal Wan model."""

from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .weights import load_component


DIM, HEADS, HEAD_DIM = 1536, 12, 128


def frequencies(device):
    """Prepare complex rotary frequencies once for the full spatial and temporal grid."""
    def axis(dim):
        rate = 1.0 / torch.pow(10000, torch.arange(0, dim, 2).double() / dim)
        phase = torch.outer(torch.arange(1024), rate)
        return torch.polar(torch.ones_like(phase), phase)

    return torch.cat([axis(44), axis(42), axis(42)], dim=1).to(device)


def rotary_grid(table, frames, height, width, offset):
    t, y, x = table.split((22, 21, 21), dim=-1)
    grid = torch.cat([
        t[offset:offset+frames, None, None].expand(frames, height, width, -1),
        y[None, :height, None].expand(frames, height, width, -1),
        x[None, None, :width].expand(frames, height, width, -1),
    ], dim=-1)
    return grid.reshape(-1, 1, HEAD_DIM // 2)


def rotate(x, grid):
    pairs = torch.view_as_complex(x.double().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * grid).flatten(-2).to(x.dtype)


def timestep_embedding(step, device):
    freq = torch.pow(10000, -torch.arange(128, device=device, dtype=torch.float64).div(128))
    phase = step * freq
    return torch.cat((phase.cos(), phase.sin()))[None]


def attend(query, key, value):
    q, k, v = (t.transpose(1, 2).to(value.dtype) for t in (query, key, value))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().flatten(2)


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(DIM))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.weight


class LayerNorm(nn.LayerNorm):
    def __init__(self, affine=False):
        super().__init__(DIM, eps=1e-6, elementwise_affine=affine)

    def forward(self, x):
        return super().forward(x).to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(DIM, DIM) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(), RMSNorm()

    def project(self, x, context):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(context))
        v = self.v(context)
        return (t.unflatten(-1, (HEADS, HEAD_DIM)) for t in (q, k, v))

    def forward(self, x, grid, cache, prefill):
        q, k, v = self.project(x, x)
        q, k = rotate(q, grid).to(v.dtype), rotate(k, grid).to(v.dtype)
        if prefill:
            if "k" in cache:
                cache["k"][:, :k.shape[1]] = k
                cache["v"][:, :v.shape[1]] = v
            else:
                cache["k"], cache["v"] = k, v
        else:
            k = torch.cat((cache["k"], k), dim=1)
            v = torch.cat((cache["v"], v), dim=1)
        return self.o(attend(q, k, v))


class SceneAttention(nn.Module):
    """Text and scene attention share queries and have separate softmaxes and outputs."""

    def __init__(self):
        super().__init__()
        self.original = Attention()
        self.k, self.v = nn.Linear(DIM, DIM), nn.Linear(DIM, DIM)
        self.norm_k = RMSNorm()
        self.output = nn.Linear(DIM, DIM)

    def forward(self, x, text, memory, cache):
        q, k, v = self.original.project(x, text)
        result = self.original.o(attend(q, k, v))
        if memory is None:
            return result
        # Compute the two query projections independently, including during backward.
        q = self.original.norm_q(self.original.q(x)).unflatten(-1, (HEADS, HEAD_DIM))
        if "scene" in cache:
            k, v = cache["scene"]
        else:
            k = self.norm_k(self.k(memory)).unflatten(-1, (HEADS, HEAD_DIM)).to(q.dtype)
            v = self.v(memory).unflatten(-1, (HEADS, HEAD_DIM)).to(q.dtype)
            if not torch.is_grad_enabled():
                cache["scene"] = (k, v)
        extra = attend(q, k, v)
        return result + self.output(extra.float()).to(result.dtype)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        # AdamW restores moments by parameter order, so preserve the checkpoint's module order.
        self.norm1 = LayerNorm()
        self.self_attn = Attention()
        self.norm3 = LayerNorm(affine=True)
        self.cross_attn = SceneAttention()
        self.norm2 = LayerNorm()
        self.ffn = nn.Sequential(nn.Linear(DIM, 8960), nn.GELU(approximate="tanh"), nn.Linear(8960, DIM))
        self.modulation = nn.Parameter(torch.empty(1, 6, DIM))

    def prefill(self, x, time, grid, text):
        cache = {}
        output = self(x, time, grid, text, None, cache)
        return output, cache["k"], cache["v"]

    def forward(self, x, time, grid, text, memory, cache):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (self.modulation + time).chunk(6, dim=1)
        y = self.norm1(x) * (1 + scale) + shift
        x = x + self.self_attn(y, grid, cache, prefill=memory is None) * gate
        x = x + self.cross_attn(self.norm3(x), text, memory, cache)
        return x + self.ffn(self.norm2(x) * (1 + ff_scale) + ff_shift) * ff_gate


class OutputHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = LayerNorm()
        self.head = nn.Linear(DIM, 4 * 16)
        self.modulation = nn.Parameter(torch.empty(1, 2, DIM))

    def forward(self, x, time):
        shift, scale = (self.modulation + time[:, None]).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv3d(36, DIM, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.text_embedding = nn.Sequential(nn.Linear(4096, DIM), nn.GELU(approximate="tanh"), nn.Linear(DIM, DIM))
        self.time_embedding = nn.Sequential(nn.Linear(256, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(DIM, DIM * 6))
        self.scene_memory = nn.Module()
        self.scene_memory.projection = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, DIM), nn.GELU(), nn.Linear(DIM, DIM),
        )
        self.blocks = nn.ModuleList()
        for _ in range(30):
            block = nn.Module()
            block.original = TransformerBlock()
            self.blocks.append(block)
        self.head = OutputHead()
        self.checkpoint_blocks = False
        self.register_buffer("frequencies", None, persistent=False)

    @classmethod
    def load(cls, directory, device):
        with torch.device("meta"):
            model = cls()
        return load_component(model, directory, "generator").requires_grad_(False).eval().to(device)

    def compile_for_inference(self):
        """Compile only the DiT. Keep orchestration and codec state outside the graph."""
        if self.training:
            raise ValueError("Set the generator to eval mode before compiling")
        torch._dynamo.config.suppress_errors = False
        torch._dynamo.config.cache_size_limit = 32
        torch._inductor.config.fx_graph_cache = True
        self.compile(backend="inductor", mode="max-autotune", fullgraph=False, dynamic=False)
        self.compiled_inference = True

    def forward(self, latent, prompt, cache, memory=None):
        prefill = memory is None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.patch_embedding(latent.transpose(1, 2).contiguous())
            frames, h, w = x.shape[2:]
            grid = rotary_grid(self.frequencies, frames, h, w, 0 if prefill else 6)
            x = x.flatten(2).transpose(1, 2)
            if torch.compiler.is_compiling():
                # Materialize the BF16 patch embeddings before the first LayerNorm.
                torch._dynamo.graph_break()
            x = x.contiguous()
            time = self.time_embedding(timestep_embedding(0 if prefill else 1000, x.device).to(x.dtype))
            modulation = self.time_projection(time).unflatten(1, (6, DIM))
            text = self.text_embedding(prompt)
            for block, kv in zip(self.blocks, cache, strict=True):
                if torch.is_grad_enabled() and self.checkpoint_blocks:
                    if prefill:
                        x, kv["k"], kv["v"] = checkpoint(
                            block.original.prefill, x, modulation, grid, text, use_reentrant=False,
                        )
                    else:
                        x = checkpoint(block.original, x, modulation, grid, text, memory, kv, use_reentrant=False)
                else:
                    x = block.original(x, modulation, grid, text, memory, kv)
            # Prefill also runs the output head. Only its attention keys and values carry over.
            patches = self.head(x, time)
            if torch.compiler.is_compiling():
                # Round the projection with its bias before unpacking the patches.
                torch._dynamo.graph_break()
            patches = patches.view(1, frames, h, w, 2, 2, 16)
            return patches.permute(0, 1, 6, 2, 4, 3, 5).reshape(1, frames, 16, 2 * h, 2 * w)

    def refine(self, reference, render, mask, history, prompt, memory, rng, *, cache=None):
        if self.frequencies is None:
            self.frequencies = frequencies(reference.device)
        tokens = reference if history is None else torch.cat((reference, history), dim=1)
        padding = tokens.new_zeros((*tokens.shape[:2], 20, *tokens.shape[-2:]))
        context = torch.cat((tokens, padding), dim=2)
        if cache is None:
            cache = [{} for _ in self.blocks]
        if getattr(self, "compiled_inference", False):
            batch, frames, _, height, width = context.shape
            shape = (batch, frames * (height // 2) * (width // 2), HEADS, HEAD_DIM)
            for slot in cache:
                for key in ("k", "v"):
                    slot[key] = torch.zeros(shape, dtype=torch.bfloat16, device=context.device)
        self(context, prompt, cache)

        noise = torch.empty_like(reference).normal_(generator=rng)
        for _ in range(3):
            torch.empty_like(reference.flatten(0, 1)).normal_(generator=rng)
        flow = self(torch.cat((noise, mask, render), dim=2), prompt, cache, memory)
        if not torch.is_grad_enabled():
            for slot in cache:
                del slot["k"], slot["v"]
        return (noise.double() - flow.double()).to(flow.dtype)


@lru_cache(maxsize=2)
@torch.inference_mode(False)
def fixed_prompt(device):
    path = Path(__file__).with_name("assets") / "prompt.safetensors"
    embeddings = load_file(str(path))["prompt_embeds"]
    return F.pad(embeddings, (0, 0, 0, 512 - embeddings.shape[1])).to(device)
