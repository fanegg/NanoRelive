"""Measure geometry, raw Gaussian rendering or compiled video replay on the timing split."""

import argparse
import csv
from fractions import Fraction
import gc
import json
import logging
import os
from pathlib import Path
from statistics import median
import time

import torch

from .benchmark import counts, read_cases, read_observations
from .codec import VideoCodec
from .evaluate import generate, rgb8, start_request
from .replay import prepare
from .scene import builder_rgb, load_builder, scene_fields
from .training import load_models
from .weights import model_directory


def selection(splits):
    cases = read_cases(splits / "benchmark.jsonl")
    weights = {}
    with (splits / "timing.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            family = row["family"]
            case = cases[family]
            index = int(row["target_index"])
            if not 0 <= index < len(case["targets"]) or (case["mode"] == "sequential" and index):
                raise ValueError(f"Invalid target for {family}")
            case["target_index"] = index
            for n in counts(case):
                weights[family, n] = Fraction(row["weight_per_group"])
    if len(weights) != 105 or sum(weights.values()) != 1:
        raise ValueError("Invalid benchmark timing weights")
    return cases, weights


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def counters():
    stats = torch._dynamo.utils.counters
    return (stats["stats"]["unique_graphs"], stats["inductor"]["cudagraph_recorded_non_static_inputs"],
            stats["inductor"]["cudagraph_skips"])


class CompileGuard(logging.Handler):
    def emit(self, record):
        if any(s in record.getMessage() for s in ("cache_size_limit", "WON'T CONVERT")):
            raise RuntimeError("Compiler fallback detected. Discard these measurements.")


@torch.no_grad()
def measure(inputs, case, stage, builder, generator, codec):
    if codec is not None:
        codec.reset()
    gc.collect()
    start_request(case["seed"] if stage == "refined" else case["source_seed"], generator)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    graphs, captures, skips = counters()
    ready, chunks, deliveries = [], [], []

    def source_ready():
        ready.append(clock())

    start = time.monotonic()
    if stage == "refined":
        for pixels in generate(inputs, case, builder, generator, codec, on_ready=source_ready):
            chunks.append(pixels)
            deliveries.append(time.monotonic() - start)
        video = torch.cat(chunks)
        end = clock()
        outputs = len(video)
    else:
        images = builder_rgb(inputs.rgb.float() / 255).cuda()
        prediction = builder.forward_inference(images[None], return_features=True)
        if stage == "geometry":
            end = clock()
            outputs = len(images)
        else:
            clip, _ = inputs.prepare(images=images)
            scene = scene_fields(builder, images, prediction)
            video = rgb8(prepare(scene, clip.to(images.device), []).render)
            deliveries.append(time.monotonic() - start)
            end = clock()
            outputs = len(video)

    g, c, s = counters()
    result = dict(total=end-start, outputs=outputs, peak_bytes=torch.cuda.max_memory_allocated(),
                  reserved_bytes=torch.cuda.max_memory_reserved(), graphs=g-graphs, captures=c-captures,
                  graph_skips=s-skips, deliveries=deliveries)
    if deliveries:
        result.update(first_target=deliveries[0])
    if stage == "refined":
        if len(ready) != 1 or outputs != (9 if case["mode"] == "independent" else 21):
            raise RuntimeError("Incomplete replay")
        result.update(preparation=ready[0]-start, rendering=end-ready[0], blocks=[len(v) for v in chunks])
        if len(chunks) > 1:
            result["steady_fps"] = (outputs - len(chunks[0])) / (deliveries[-1] - deliveries[0])
    return result


def repeat(run, warm, compiled):
    """Exclude compilation and CUDA Graph capture even after a shape has warmed up."""
    samples, warmup, discarded = [], [], []
    stable = 0
    if warm:
        for _ in range(32):
            row = run()
            warmup.append(row)
            stable = 0 if row["graphs"] or row["captures"] else stable + 1
            if not compiled or stable >= 2:
                break
        if compiled and (stable < 2 or not counters()[0]):
            raise RuntimeError("Could not obtain two stable compiled warmups")
    needed = 3
    while len(samples) < needed:
        row = run()
        if row["graphs"] or row["captures"]:
            discarded.append(row)
            if len(discarded) > 32:
                raise RuntimeError("Repeated compilation or graph recording during measurement")
            continue
        samples.append(row)
        if len(samples) == 3:
            durations = [s["total"] for s in samples]
            if max(durations) > 1.10 * min(durations):
                needed = 5
    return samples, warmup, discarded


def summarize(rows, weights):
    mass = sum(weights[key] for key in rows)

    def average(key, per_frame=False):
        result = 0.0
        for group, samples in rows.items():
            value = median(r[key] for r in samples)
            result += float(weights[group] / mass) * value / (samples[0]["outputs"] if per_frame else 1)
        return result

    result = dict(groups=len(rows), complete=rows.keys() == weights.keys(),
                  fps=1 / average("total", True),
                  peak_gib=max(s["peak_bytes"] for samples in rows.values() for s in samples) / 2**30)
    first = next(iter(rows.values()))[0]
    if "first_target" in first:
        result["first_target_seconds"] = average("first_target")
    if "rendering" in first:
        result.update(rendering_fps=1 / average("rendering", True),
                      preparation_seconds=average("preparation"))
        continuous = [group for group, values in rows.items() if "steady_fps" in values[0]]
        if continuous:
            seconds = sum(weights[g] * median(1 / v["steady_fps"] for v in rows[g]) for g in continuous)
            result["steady_fps"] = float(sum(weights[g] for g in continuous)) / seconds
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("geometry", "raw", "refined"), required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New measurement JSON file")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tae", type=Path, default=Path("weights/taew2_1.pth"))
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--family")
    select.add_argument("--all", action="store_true")
    parser.add_argument("--views", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile", action="store_true", help="Compile the refiner (default for refined)")
    mode.add_argument("--eager", action="store_true", help="Skip compilation for a quick check")
    args = parser.parse_args()
    if (args.compile or args.eager) and args.stage != "refined":
        parser.error("Execution mode applies only to --stage refined")
    cases, weights = selection(args.splits)
    groups = [(f, n) for f, n in weights if (args.all or args.family == f)
              and (args.views is None or n == args.views)]
    groups.sort(key=lambda g: (g[1], cases[g[0]]["mode"]))
    if not groups or args.output.exists():
        parser.error("Choose a valid timing group and a new output file")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0")
    directory = model_directory(args.weights)
    generator = codec = None
    compiled = args.stage == "refined" and not args.eager
    if args.stage == "refined":
        builder, generator = load_models(directory, device)
        codec = VideoCodec.load(args.tae, device).requires_grad_(False)
    else:
        builder = load_builder(directory, device)
        builder.decode_chunk_size = 21
    warmed, rows = set(), {}
    report = dict(stage=args.stage, compiled=compiled, device=torch.cuda.get_device_name(device),
                  torch=torch.__version__, measurements=[])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for family, n in groups:
        case = cases[family]
        inputs = read_observations(args.data, case, n)
        if case["mode"] == "independent":
            inputs = inputs.request(case["target_index"])
        shape = (n, len(inputs.target_k) if args.stage != "geometry" else 0)

        def run():
            return measure(inputs, case, args.stage, builder, generator, codec)

        if compiled and not warmed:
            # Initialize lazy model buffers before Dynamo traces the first request.
            report["eager_initialization"] = run()
            logging.getLogger("torch._dynamo").addHandler(CompileGuard())
            generator.compile_for_inference()
        samples, warmup, discarded = repeat(run, shape not in warmed, compiled)
        warmed.add(shape)
        rows[family, n] = samples
        # Select a single run for the time breakdown so both intervals add up to its total.
        middle = sorted(range(len(samples)), key=lambda i: samples[i]["total"])[len(samples) // 2]
        report["measurements"].append(dict(family=family, views=n, target_index=case["target_index"],
                                            median_run=middle,
                                            samples=samples, warmup=warmup, discarded=discarded))
        report["summary"] = summarize(rows, weights)
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(args.output)
        print(f"{family} ({n} views), {len(samples)} runs, {len(discarded)} excluded", flush=True)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
