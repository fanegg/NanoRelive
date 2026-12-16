"""Deterministic scene draws and source/target schedules for replay training."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from .data import Clip, Scene, VIDEO, make_clip

WEIGHTS = {
    "arkitscenes": 5, "blendedmvs": 4, "co3d": 7, "dl3dv": 22, "dynamicreplica": 10,
    "hypersim": 7, "mapfree": 3, "mvs_synth": 2, "paralleldomain4d": 7, "scannet": 10,
    "scannetpp": 8, "spring": 1, "unrealstereo4k": 1, "vkitti": 2, "wildrgbd": 6,
}
ORDERED = {"dl3dv", "scannet", "hypersim", "arkitscenes", "mapfree", "co3d", "wildrgbd", "mvs_synth"}
TASKS = ("video", "multi", "single", "multi", "video")
REVISIT = list(range(21)) + [20] * 31 + list(range(19, -1, -1)) + [0] * 21


def seed_for(*values):
    message = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return int(sha256(message).hexdigest()[:8], 16)


def tracks(scene):
    result = defaultdict(list)
    for i, (camera, time) in enumerate(scene.identities):
        if time is not None:
            result[camera].append(i)
    if not result:
        raise ValueError("No views with a known capture order")
    return {k: sorted(ids, key=lambda i: scene.identities[i][1]) for k, ids in result.items()}


def continuous(scene, ids):
    poses = np.asarray([scene.camera(i)[1] for i in ids], dtype=np.float64)
    gaps = np.diff(np.asarray([scene.identities[i][1] for i in ids], dtype=np.float64))
    if len(poses) < 2 or not np.isfinite(gaps).all() or gaps.min() <= 0:
        return False
    rotations, centers = poses[:, :3, :3], poses[:, :3, 3]
    relative = np.einsum("nji,njk->nik", rotations[:-1], rotations[1:])
    angles = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    extent = max(float(np.linalg.norm(np.ptp(centers, axis=0))), 1e-5)
    jumps = np.linalg.norm(np.diff(centers, axis=0), axis=1) / extent
    return angles.max() <= 15 and jumps.max() <= 0.4 and gaps.max() <= 5 * np.median(gaps)


def scores(scene, graph, anchor, ids):
    if graph is not None:
        return np.minimum(graph[anchor, ids], graph[ids, anchor])
    poses = np.stack([scene.camera(i)[1] for i in ids])
    target = scene.camera(anchor)[1]
    relative = np.einsum("ji,njk->nik", target[:3, :3], poses[:, :3, :3])
    angle = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
    dist = np.linalg.norm(poses[:, :3, 3] - target[:3, 3], axis=1)
    return np.exp(-angle / 0.8 - dist / max(float(np.median(dist)), 1e-5))


def static_views(scene, rng):
    cameras = tracks(scene)
    track = cameras[str(rng.choice(sorted(cameras)))]
    graph = scene.covisibility()
    if len(track) < 7:
        raise ValueError("Need at least seven static views")
    targets = []
    if scene.dataset in ORDERED and len(track) >= 33:
        start = int(rng.integers(len(track) - 20))
        window = track[start:start + 21]
        if continuous(scene, window):
            targets = window
    if not targets:
        anchor = int(rng.choice(track))
        ids = np.array([i for i in track if i != anchor])
        nearby = ids[np.argsort(-scores(scene, graph, anchor, ids))[:16]]
        targets = [anchor] + rng.choice(nearby, 2, replace=False).tolist()
    ids = np.array([i for i in range(len(scene.names)) if i not in targets])
    threshold = rng.choice([0.25, 0.7], p=[0.7, 0.3])
    overlap = scores(scene, graph, targets[len(targets) // 2], ids)
    if graph is None:
        candidates = ids[np.argsort(-overlap)[:48]]
    else:
        if np.count_nonzero(overlap > threshold) < 4:
            threshold = 0.25
        candidates = ids[np.isfinite(overlap) & (overlap > threshold)]
    if len(candidates) < 4:
        raise ValueError("Fewer than four overlapping sources outside the target set")
    count = int(rng.choice([4], p=[1.0]))
    return scene, sorted(rng.choice(candidates, count, replace=False).tolist()), targets


def video_views(scene, rng):
    cameras = tracks(scene)
    source = str(rng.choice(sorted(cameras)))
    track = cameras[source]
    dst = scene
    if scene.dataset == "vkitti":
        other = "Camera_1" if source == "Camera_0" else "Camera_0"
        dst = Scene(scene.root, scene.dataset, (Path(scene.key).parent / other).as_posix())
        target = tracks(dst)[other]
    else:
        graph, anchor = scene.covisibility(), track[len(track) // 2]
        ranked = []
        for camera, ids in cameras.items():
            if camera == source:
                continue
            j = next((i for i in ids if scene.identities[i][1] == scene.identities[anchor][1]), None)
            if j is not None:
                overlap = min(graph[anchor, j], graph[j, anchor]) if graph is not None else 1.0
                if overlap > 0.25:
                    ranked.append((float(overlap), camera))
        top = sorted(ranked, reverse=True)[:3]
        if not top:
            raise ValueError("No overlapping synchronized camera")
        target = cameras[top[int(rng.integers(len(top)))][1]]
    src_map = {scene.identities[i][1]: i for i in track}
    dst_map = {dst.identities[i][1]: i for i in target}
    times = sorted(src_map.keys() & dst_map.keys())
    if len(times) < 21:
        raise ValueError("Need 21 synchronized frames from two cameras")
    start = int(rng.integers(len(times) - 20))
    times = times[start:start + 21]
    targets = [dst_map[t] for t in times]
    if not continuous(dst, targets):
        raise ValueError("Discontinuous target trajectory")
    return dst, [src_map[t] for t in times], targets


def read_split(path):
    groups = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            family = row["family"]
            keys = row["sequences"].split(",")
            index = int(row["fallback_index"])
            if (family in groups or family.partition("/")[0] not in WEIGHTS or not 0 <= index < len(keys)
                    or any(not k or Path(k).is_absolute() or ".." in Path(k).parts for k in keys)):
                raise ValueError(f"Invalid scene group {family}")
            groups[family] = (keys, keys[index], int(row["variant"]))
    if not groups:
        raise ValueError("Empty split")
    return groups


@dataclass
class Sample:
    family: str
    task: str
    clip: Clip
    schedule: list[int]
    seed: int


class Sampler:
    """Derive each draw from its global index so workers can resume without replaying data."""

    def __init__(self, root, split="splits/train.tsv", seed=20261031):
        self.root, self.seed = Path(root), seed
        self.groups = read_split(split)
        # One row per sample: scene draw, diffusion noise and eight window proposals.
        path = Path(__file__).parent / "assets" / "training-seeds.npy"
        self.seeds = np.load(path, mmap_mode="r") if seed == 20261031 else None
        self.by_dataset = defaultdict(list)
        for family in self.groups:
            self.by_dataset[family.partition("/")[0]].append(family)

    def draw(self, update, offset=0, batch=32, *, task=None, family=None, fixed=False):
        if update < 0 or not 0 <= offset < batch:
            raise ValueError("Invalid sample index")
        index = update * batch + offset
        task = task or TASKS[update % len(TASKS)]
        if self.seeds is not None and index < len(self.seeds):
            draw_seed, noise, *windows = map(int, self.seeds[index])
        else:
            draw_seed = seed_for(self.seed, index)
            noise = seed_for(self.seed, "noise", index)
            windows = [seed_for(self.seed, "window", index, trial) for trial in range(8)]
        rng = random.Random(draw_seed)
        options = sorted(d for d in self.by_dataset if (d in VIDEO) == (task == "video"))
        if family is None:
            if not options:
                raise ValueError(f"No {task} scenes in the supplied split")
            dataset = rng.choices(options, [WEIGHTS[d] for d in options])[0]
            family = rng.choice(self.by_dataset[dataset])
        dataset = family.partition("/")[0]
        if dataset not in options:
            raise ValueError(f"Incompatible task {task} for {family}")
        keys, base, variant = self.groups[family]
        proposals = [] if fixed else [(rng.choice(keys), window) for window in windows]
        proposals.append((base, variant))
        error = None
        for key, variant in proposals:
            try:
                scene = Scene(self.root, dataset, key)
                random_state = np.random.default_rng(seed_for(20261031, dataset, key, variant))
                select = video_views if task == "video" else static_views
                dst, sources, targets = select(scene, random_state)
                if dataset == "paralleldomain4d" and key == "scene_000601" and any(
                    scene.names[i] == "000000000000000085_camera7" for i in sources + targets
                ):
                    raise ValueError("Corrupt RGB file")
                clip = make_clip([scene.frame(i, True) for i in sources],
                                 [dst.frame(i, False) for i in targets], task)
                if len(targets) == 21:
                    revisit = task != "video" and (update // len(TASKS)) % 4 == 3
                    schedule = REVISIT.copy() if revisit else list(range(21))
                else:
                    schedule = [rng.randrange(len(targets))] * 9
                return Sample(family, task, clip, schedule, noise)
            except (ValueError, KeyError, OSError) as exc:
                error = exc
        raise RuntimeError(f"No valid sample in {family} after {len(proposals)} attempts: {error}") from error


def main():
    parser = argparse.ArgumentParser(description="Check a calibrated training sample on CPU.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="splits/train.tsv")
    parser.add_argument("--family", help="Select a dataset/scene from the split")
    parser.add_argument("--task", choices=("single", "multi", "video"))
    parser.add_argument("--update", type=int, default=0, help="Zero-based optimizer update")
    parser.add_argument("--fixed", action="store_true", help="Use the split's reference window")
    args = parser.parse_args()
    sample = Sampler(args.data, args.split).draw(args.update, task=args.task, family=args.family, fixed=args.fixed)
    print(json.dumps(dict(family=sample.family, task=sample.task, source=list(sample.clip.images.shape),
                          target=list(sample.clip.target_rgb.shape), outputs=len(sample.schedule),
                          valid_points=int(sample.clip.valid.sum()))))


if __name__ == "__main__":
    main()
