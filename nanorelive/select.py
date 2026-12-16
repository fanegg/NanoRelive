"""Select raw checkpoints by scene-averaged development LPIPS-VGG."""

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

import torch

from .benchmark import read_selection
from .codec import VideoCodec
from .data import Scene, make_clip
from .evaluate import rgb8
from .replay import blocks, build_scene, prepare
from .training import load_models
from .weights import model_directory


def load_request(root, request):
    dataset = request["family"].split("/")[0]
    scenes = {}

    def read(frame, source):
        key, name = frame.rsplit("/", 1)
        if key not in scenes:
            scenes[key] = Scene(root, dataset, key)
        scene = scenes[key]
        return scene.frame(scene.index[name], source)

    names = request.get("alignment_sources", request["sources"])
    sources = [read(frame, True) for frame in names]
    if request["task"] == "single":
        selected = next((name for name, f in zip(names, sources) if (f.depth > 0).any()), None)
        if [selected] != request["sources"]:
            raise ValueError(f"Single-view source mismatch in {request['family']}")
    if request["sources"] == request["targets"]:
        targets = sources
    else:
        targets = [read(frame, False) for frame in request["targets"]]
    return make_clip(sources, targets, request["task"])


@torch.no_grad()
def score_request(request, clip, builder, generator, codec, lpips, device):
    truth = clip.target_rgb
    inputs = replace(clip, target_rgb=torch.empty(0)).to(device)
    scene, _ = build_scene(builder, inputs)
    conditions = prepare(scene, inputs, range(len(truth)))
    single_target = len(truth) == 1
    schedule = [0] * 9 if single_target else list(range(len(truth)))
    scores = []
    for _, output, _ in blocks(conditions, schedule, generator, codec, request["seed"]):
        pixels = rgb8(output)
        for pred in (pixels[-1:] if single_target else pixels):
            x = pred[None].to(device).float() / 255
            y = truth[len(scores)][None].to(device).float() / 255
            scores.append(float(lpips(x, y, normalize=True).mean()))
    codec.reset()
    return scores


def aggregate(requests, scores):
    """Give requests equal weight within a scene and scenes equal weight overall."""
    families = defaultdict(list)
    for request, values in zip(requests, scores, strict=True):
        if len(values) != len(request["targets"]) or not all(map(math.isfinite, values)):
            raise ValueError("Incomplete or nonfinite development scores")
        families[request["family"]].append(mean(values))
    return mean(mean(values) for values in families.values())


def evaluate(directory, requests, data, codec, lpips, device):
    builder, generator = load_models(directory, device)
    scores = []
    for i, request in enumerate(requests, 1):
        clip = load_request(data, request)
        scores.append(score_request(request, clip, builder, generator, codec, lpips, device))
        if i % 25 == 0:
            print(f"{i}/{len(requests)} requests", flush=True)
    return scores


def main():
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("splits/selection.jsonl"))
    parser.add_argument("--family", help="Limit the comparison to a single development scene")
    parser.add_argument("--weights", type=Path, nargs="+", help="Inference directories, defaults to the released model")
    parser.add_argument("--tae", type=Path, default=Path("weights/taew2_1.pth"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for scores and ranking")
    args = parser.parse_args()
    requests = read_selection(args.manifest)
    if args.family:
        requests = [r for r in requests if r["family"] == args.family]
    if not requests or args.output.exists():
        parser.error("Choose an existing scene and an unused output directory")
    candidates = {}
    for directory in args.weights or [model_directory()]:
        metadata = (directory / "weights.json").read_bytes()
        step = json.loads(metadata)["step"]
        if type(step) is not int or step < 0 or step in candidates:
            parser.error("Expected one raw checkpoint per distinct update")
        candidates[step] = directory, hashlib.sha256(metadata).hexdigest()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Checkpoint selection requires an NVIDIA GPU with BF16 support")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0")
    codec = VideoCodec.load(args.tae, device).requires_grad_(False)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).net
    lpips.to(device).eval().requires_grad_(False)
    args.output.mkdir(parents=True)
    ranking = []
    for step, (directory, digest) in sorted(candidates.items()):
        print(f"Evaluating update {step}", flush=True)
        scores = evaluate(directory, requests, args.data, codec, lpips, device)
        row = dict(step=step, weights=digest, lpips_vgg=aggregate(requests, scores))
        ranking.append(row)
        with (args.output / f"{step:06d}.jsonl").open("x", encoding="utf-8") as stream:
            for request, values in zip(requests, scores, strict=True):
                stream.write(json.dumps(dict(**request, lpips_vgg=values), allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
    ranking.sort(key=lambda row: (row["lpips_vgg"], row["step"]))
    report = dict(scenes=len({r["family"] for r in requests}), requests=len(requests),
                  targets=sum(len(r["targets"]) for r in requests),
                  best_step=ranking[0]["step"], ranking=ranking)
    (args.output / "ranking.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Lowest development LPIPS-VGG at update {ranking[0]['step']}")


if __name__ == "__main__":
    main()
