"""Train NanoRelive on calibrated scenes, resume a run or export inference tensors."""

import argparse
import hashlib
import json
import os
import random
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .codec import VideoCodec
from .losses import GeometryLoss, Perceptual
from .sampling import Sampler, TASKS
from .training import configure, learning_rate_factor, load_models, microbatch
from .weights import export_weights, model_directory


# Per-rank random streams for the joint training run. Data draws have independent seeds.
RANK_SEEDS = (
    2086045638, 1600093438, 290508011, 418293229,
    1514921900, 48050971, 1808285785, 814916448,
    1875601947, 334468871, 1612943243, 875252491,
    985634413, 47316059, 1830926493, 1986641190,
)


def seed_rank(rank, seed):
    value = RANK_SEEDS[rank] if seed == 20261031 and rank < len(RANK_SEEDS) else seed + rank
    random.seed(value)
    np.random.seed(value % 2**32)
    torch.manual_seed(value)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root of the converted datasets")
    parser.add_argument("--split", type=Path, default=Path("splits/train.tsv"))
    parser.add_argument("--recipe", type=Path, default=Path("training-recipe.json"))
    parser.add_argument("--output", type=Path, required=True, help="New run directory, or the run being resumed")
    parser.add_argument("--weights", type=Path, help="NanoRelive inference directory, defaults to the Hub")
    parser.add_argument("--loopvim", type=Path, help="LoopViM Stage 4 Conv model.safetensors")
    parser.add_argument("--inspatio", type=Path, help="InSpatio-World 1.5 1.3B safetensors")
    parser.add_argument("--tae", type=Path, default=Path("weights/taew2_1.pth"))
    parser.add_argument("--resume", type=Path, help="Local last.pt from a previous run with the same settings")
    parser.add_argument("--export", type=Path, help="Write raw inference weights to this new directory at the end")
    parser.add_argument("--export-every", type=int, help="Also export update zero and each Nth update for selection")
    parser.add_argument("--steps", type=int, help="Stop at this total update count, including resumed steps")
    parser.add_argument("--batch", type=int, help="Global number of samples per update")
    parser.add_argument("--save-every", type=int, default=1000, help="Replace last.pt every N optimizer updates")
    parser.add_argument("--workers", type=int, default=4, help="Prefetch processes per rank, or zero to read inline")
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--task", choices=("single", "multi", "video"), help="Limit a short run to one task")
    parser.add_argument("--family", help="Limit a short run to one scene group, requires --task")
    parser.add_argument("--smoke", action="store_true", help="Only update the generator output head, batch one")
    args = parser.parse_args()
    if args.family and not args.task:
        parser.error("--family requires --task")
    if bool(args.loopvim) != bool(args.inspatio) or (args.weights and args.loopvim):
        parser.error("Use --weights or the pair --loopvim and --inspatio")
    if args.output.exists() and (not args.resume or args.resume.resolve() != (args.output / "last.pt").resolve()):
        parser.error("Choose a new --output directory or resume its last.pt")
    if args.export and args.export.exists():
        parser.error("Choose an unused --export directory")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.save_every < 1:
        parser.error("--save-every must be positive")
    if args.export_every is not None and args.export_every < 1:
        parser.error("--export-every must be positive")
    return args


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Draws:
    """Map each local microbatch to its rank-independent global position."""
    def __init__(self, sampler, batch, rank, world, start, stop, task, family):
        self.sampler, self.batch, self.rank = sampler, batch, rank
        self.local = batch // world
        self.start, self.stop = start, stop
        self.task, self.family = task, family

    def __len__(self):
        return (self.stop - self.start) * self.local

    def __getitem__(self, index):
        step, micro = divmod(index, self.local)
        return self.sampler.draw(self.start + step, self.rank * self.local + micro, self.batch,
                                 task=self.task, family=self.family)


def check_gradients(groups):
    for group in groups:
        grads = [p.grad for p in group["params"] if p.grad is not None]
        if not grads or not any(bool(torch.count_nonzero(g)) for g in grads):
            raise FloatingPointError(f"No gradient signal for {group['name']}")


@torch.no_grad()
def average_gradients(parameters, world, device):
    if world == 1:
        return
    used = torch.tensor([p.grad is not None for p in parameters], device=device, dtype=torch.int32)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    active = []
    for present, p in zip(used.tolist(), parameters, strict=True):
        if present:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            active.append(p.grad)
    # Keep whole tensors together. Globally unused parameters retain grad=None.
    group, size = [], 0
    for i, grad in enumerate(active):
        group.append(grad)
        size += grad.numel()
        if size >= 8_000_000 or i == len(active) - 1:
            packed = torch.cat([g.flatten() for g in group]).float()
            dist.all_reduce(packed)
            packed.div_(world)
            for dst, src in zip(group, packed.split([g.numel() for g in group]), strict=True):
                dst.copy_(src.view_as(dst))
            group, size = [], 0


def save_checkpoint(path, trainable, optimizer, settings, update, rank, world):
    name, keys, pos, gaussian, cached = np.random.get_state()
    rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), python=random.getstate(),
               numpy=(name, keys.tolist(), pos, gaussian, cached))
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, rng)
    else:
        states[0] = rng
    if rank == 0:
        state = dict(update=update, settings=settings, rng=states, optimizer=optimizer.state_dict(),
                     models={name: module.state_dict() for name, module in trainable.items()})
        temp = path.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(path)
    if world > 1:
        dist.barrier()


def restore(path, trainable, optimizer, settings, rank):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if state["settings"] != settings:
        raise ValueError("Resume requires identical model, split, recipe, sampler and process settings")
    for name, module in trainable.items():
        module.load_state_dict(state["models"][name], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    rng = state["rng"][rank]
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    random.setstate(rng["python"])
    name, keys, pos, gaussian, cached = rng["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    return state["update"]


def run(args, rank, world, device):
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    if recipe["task_cycle"] != list(TASKS) or recipe["microbatch"] != 1:
        raise ValueError("This trainer expects the replay task cycle and one sample per microbatch")
    batch = args.batch if args.batch is not None else (1 if args.smoke else recipe["global_batch"])
    steps = args.steps if args.steps is not None else (1 if args.smoke else recipe["lr_horizon"])
    if batch < world or batch % world or not 1 <= steps <= recipe["lr_horizon"]:
        raise ValueError("The batch must divide evenly across ranks and steps must fit the LR schedule")
    if args.smoke and (world != 1 or batch != 1):
        raise ValueError("Use one process and batch one for --smoke")
    task = args.task or ("single" if args.smoke else None)
    sampler = Sampler(args.data, args.split, args.seed)
    weights = None if args.loopvim else model_directory(args.weights)
    base = [digest(args.loopvim), digest(args.inspatio)] if args.loopvim else digest(weights / "weights.json")
    settings = dict(smoke=args.smoke, batch=batch, world=world, task=task, family=args.family, seed=args.seed,
                    recipe=recipe, split=digest(args.split), initialization=base)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    torch.manual_seed(20261107)
    codec = VideoCodec.load(args.tae, device).requires_grad_(False)
    builder, generator = load_models(weights, device, loopvim=args.loopvim, inspatio=args.inspatio)
    groups = configure(builder, generator, recipe, args.smoke)
    trainable = {"head": generator.head} if args.smoke else {"scene_builder": builder, "generator": generator}
    parameters = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, betas=tuple(recipe["adam_betas"]), eps=recipe["adam_eps"],
                                  weight_decay=recipe["weight_decay"], foreach=False)
    geometry, perceptual = GeometryLoss(), Perceptual(device)
    if args.resume:
        start = restore(args.resume, trainable, optimizer, settings, rank)
    else:
        seed_rank(rank, args.seed)
        start = 0
    if args.export_every is None and args.loopvim and steps >= 250:
        args.export_every = 250
    if steps < start:
        raise ValueError("--steps must be at least the restored update number")
    local = batch // world
    if rank == 0:
        print(json.dumps(dict(start=start, stop=steps, global_batch=batch, world=world, smoke=args.smoke,
                              trainable=sum(p.numel() for p in parameters))), flush=True)
        if args.export_every and not args.resume:
            export_weights(args.output / "candidates" / "000000", builder, generator, 0)
    draws = Draws(sampler, batch, rank, world, start, steps, task, args.family)
    workers = min(args.workers, len(draws)) if not args.smoke else 0
    options = dict(multiprocessing_context="spawn", prefetch_factor=ceil(2 * local / workers)) if workers else {}
    loader = torch.utils.data.DataLoader(draws, batch_size=None, num_workers=workers,
                                         generator=torch.Generator().manual_seed(args.seed), **options)
    samples = iter(loader)
    checked = set()
    for index in range(start, steps):
        update = index + 1
        factor = learning_rate_factor(update, recipe)
        for group in optimizer.param_groups:
            group["lr"] = recipe["learning_rates"][group["name"]] * factor
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        losses = torch.zeros(2, device=device)
        revisit = False
        for _ in range(local):
            sample = next(samples)
            revisit |= len(sample.schedule) == 93
            values = microbatch(sample, builder, generator, codec, perceptual, geometry, local)
            losses += torch.tensor(values, device=device) / batch
        key = sample.task, revisit
        if key not in checked or index % 250 == 0:
            check_gradients(groups)
            checked.add(key)
        average_gradients(parameters, world, device)
        if world > 1:
            dist.all_reduce(losses)
        norm = torch.nn.utils.clip_grad_norm_(parameters, recipe["global_clip"], error_if_nonfinite=True)
        optimizer.step()
        if rank == 0:
            print(json.dumps(dict(update=update, task=sample.task, image=float(losses[0]), geometry=float(losses[1]),
                                  grad_norm=float(norm), generator_lr=recipe["learning_rates"]["generator"] * factor,
                                  peak_mib=torch.cuda.max_memory_allocated() // 2**20)), flush=True)
        if update % args.save_every == 0 or update == steps:
            save_checkpoint(args.output / "last.pt", trainable, optimizer, settings, update, rank, world)
        if rank == 0 and args.export_every and update % args.export_every == 0:
            export_weights(args.output / "candidates" / f"{update:06d}", builder, generator, update)
    if rank == 0 and args.export:
        export_weights(args.export, builder, generator, steps)
        print(f"Exported inference weights to {args.export}", flush=True)


def main():
    args = arguments()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires an NVIDIA GPU with BF16 support")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(2)
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl")
    try:
        run(args, dist.get_rank() if world > 1 else 0, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
