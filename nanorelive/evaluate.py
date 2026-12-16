"""Separate prediction, scoring and aggregation for the NanoRelive benchmark."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .benchmark import counts, load_case, read_cases, read_observations
from .codec import VideoCodec
from .metrics import ImageMetrics, aggregate, composite, geometry_scores, image_scores
from .replay import blocks, build_scene, prepare
from .training import load_models
from .weights import model_directory


def signature(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()


def rgb8(frames):
    return (frames.float().clamp(0, 1) * 255).round().byte().cpu()


def start_request(seed, generator=None):
    """One graph iteration spans the entire request, including every continuation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if generator is not None and getattr(generator, "compiled_inference", False):
        torch.compiler.cudagraph_mark_step_begin()


def generate(observations, case, builder, generator, codec, on_ready=None):
    """Generate one independent target or one continuous, 21-frame sequence."""
    clip, _ = observations.prepare(single=True)
    clip = clip.to(next(builder.parameters()).device)
    scene, _ = build_scene(builder, clip)
    schedule = [0] * 9 if case["mode"] == "independent" else list(range(21))
    conditions = prepare(scene, clip, schedule, on_ready=on_ready)
    for _, pixels, _ in blocks(conditions, schedule, generator, codec, case["seed"]):
        yield rgb8(pixels)


@torch.no_grad()
def predict(observations, case, builder, generator, codec):
    from dvlt.common.rays import rays_to_pose

    # Geometry and raw views have their own source seed and use all target cameras together.
    start_request(case["source_seed"])
    clip, _ = observations.prepare()
    clip = clip.to(next(builder.parameters()).device)
    scene, prediction = build_scene(builder, clip)
    conditions = prepare(scene, clip, [])
    pose, k = rays_to_pose(prediction["rays"].float(), torch.ones_like(prediction["depth_conf"]),
                           *clip.images.shape[-2:], builder.patch_size)
    result = dict(raw=rgb8(conditions.render), pose=pose[0].cpu(), k=k[0].cpu(),
                  depth=scene["depth"][..., 0].cpu(), points=scene["world_points"].cpu())
    del prediction, scene, clip, conditions
    independent = case["mode"] == "independent"
    requests = range(len(observations.target_k)) if independent else [None]
    refined = []
    for i in requests:
        request = observations.request(i) if independent else observations
        codec.reset()
        start_request(case["seed"], generator)
        for pixels in generate(request, case, builder, generator, codec):
            refined.append(pixels[-1:].clone() if independent else pixels)
    codec.reset()
    return dict(result, refined=torch.cat(refined))


def groups(cases, family=None, views=None):
    if family is not None and family not in cases:
        raise ValueError(f"Unknown scene {family}")
    return [(key, n) for key, case in cases.items() if family is None or key == family
            for n in counts(case) if views is None or n == views]


def summarize(rows, cases):
    expected = set(groups(cases))
    selected = {(row["family"], row["source_count"]) for row in rows}
    if not selected or len(selected) != len(rows) or not selected <= expected:
        raise ValueError("Empty, duplicate or unrecognized score groups")
    if len({r["weights"] for r in rows}) != 1:
        raise ValueError("Cannot combine different model weights")
    for row in rows:
        if row["case"] != signature(cases[row["family"]]):
            raise ValueError("Scene definition differs from the scored case")
    stages = {stage: aggregate(rows, cases, stage) for stage in ("geometry", "raw", "refined")}
    result = dict(complete=selected == expected, groups=len(rows), targets=sum(r["targets"] for r in rows),
                  scenes=len({r["family"] for r in rows}), weights=rows[0]["weights"], **stages)
    if result["complete"] and all({"static", "dynamic"} <= set(group) for group in stages.values()):
        for stage, group in stages.items():
            group["composite"] = composite(group, stage)
    return result


def report(root, cases):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "scores").rglob("*.json"))]
    result = summarize(rows, cases)
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {}
    for key, value in result.items():
        if isinstance(value, dict):
            summary[key] = dict(value["overall"])
            if "composite" in value:
                summary[key]["composite"] = value["composite"]["overall"]
        else:
            summary[key] = value
    print(json.dumps(summary, indent=2))


def score_file(path, truth, clip, case, n, perceptual, device):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata()
        if meta["case"] != signature(case) or int(meta["views"]) != n:
            raise ValueError("Predictions do not match the selected source and target frames")
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    row = dict(family=case["family"], source_count=n, targets=len(case["targets"]),
               case=meta["case"], weights=meta["weights"])
    row["geometry"] = geometry_scores(truth, tensors, device)
    for stage in ("raw", "refined"):
        row[stage] = image_scores(tensors[stage], clip.target_rgb, perceptual, device)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score", "summarize"))
    parser.add_argument("--data", type=Path, help="Local dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Directory shared across the three commands")
    parser.add_argument("--manifest", type=Path, default=Path("splits/benchmark.jsonl"))
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--family", help="One dataset/scene from the benchmark")
    select.add_argument("--all", action="store_true", help="Process every scene in the manifest")
    parser.add_argument("--views", type=int, choices=(1, 4, 8, 16, 21), help="Restrict the source count")
    parser.add_argument("--weights", type=Path, help="Local weights for prediction, defaults to the Hub")
    parser.add_argument("--tae", type=Path, default=Path("weights/taew2_1.pth"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="CPU is supported for scoring")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile", action="store_true", help="Compile the refiner, as in the paper (default)")
    mode.add_argument("--eager", action="store_true", help="Skip compilation for a quick check")
    args = parser.parse_args()
    if (args.compile or args.eager) and args.action != "predict":
        parser.error("Execution mode applies only to prediction")
    cases = read_cases(args.manifest)
    if args.action == "summarize":
        report(args.output, cases)
        return
    if not args.data or not (args.all or args.family):
        parser.error("Provide --data and either --family or --all")
    selected = groups(cases, args.family, args.views)
    if not selected:
        parser.error("No scene matches this source count")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.action == "predict":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            parser.error("Prediction requires a CUDA device with BF16")
        directory = model_directory(args.weights)
        model_id = hashlib.sha256((directory / "weights.json").read_bytes()).hexdigest()
        builder, generator = load_models(directory, device)
        if not args.eager:
            generator.compile_for_inference()
            model_id += ":max-autotune"
        codec = VideoCodec.load(args.tae, device).requires_grad_(False)
    else:
        torch.backends.cudnn.allow_tf32 = False
        perceptual = ImageMetrics(device)
    for family, n in selected:
        case = cases[family]
        path = args.output / "predictions" / family / f"{n}.safetensors"
        dest = args.output / "scores" / family / f"{n}.json"
        print(f"{args.action} {family} ({n} views)", flush=True)
        if args.action == "predict" and path.exists():
            with safe_open(str(path), framework="pt") as f:
                if f.metadata() != dict(case=signature(case), views=str(n), weights=model_id):
                    raise ValueError("Existing prediction belongs to a different run. Choose a new output directory.")
            continue
        if args.action == "predict":
            data = predict(read_observations(args.data, case, n), case, builder, generator, codec)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            save_file({k: v.contiguous() for k, v in data.items()}, str(temp),
                      metadata=dict(case=signature(case), views=str(n), weights=model_id))
            temp.replace(path)
        else:
            clip, truth = load_case(args.data, case, n)
            row = score_file(path, truth, clip, case, n, perceptual, device)
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(dest)
            print(json.dumps({k: v for k, v in row["refined"].items() if k != "frames"}), flush=True)
    if args.action == "score":
        report(args.output, cases)


if __name__ == "__main__":
    main()
