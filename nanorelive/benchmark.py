"""Read the fixed, nested NanoRelive benchmark and its calibrated observations."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .data import BUILDER_HW, NATIVE_HW, Clip, Scene, VIDEO, capture_id, crop_frame, nearest, register_sources, scale_k
from .scene import builder_rgb
from .sampling import read_split


def counts(case):
    return (21,) if case["kind"] == "dynamic" else (1, 4, 8, 16)


def validate(case):
    dataset, _, name = case["family"].partition("/")
    if not name or case["mode"] not in ("sequential", "independent") or case["domain"] not in ("ID", "OOD"):
        raise ValueError(f"Unknown benchmark group {case['family']}")
    video = dataset in VIDEO
    if case["kind"] != ("dynamic" if video else "static"):
        raise ValueError("Inconsistent scene type")
    key = case["scene"]
    target_key = case.get("target_scene", key)
    sources, targets = case["sources"], case["targets"]
    for path in [case["family"], key, target_key, *sources, *targets]:
        if not path or Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError("Expected a relative dataset ID")
    if len(set(sources)) != len(sources) or len(sources) != counts(case)[-1]:
        raise ValueError("Invalid source ordering")
    if len(set(targets)) != len(targets) or len(targets) not in (3, 21):
        raise ValueError("Invalid number of held-out cameras")
    if key == target_key and set(sources).intersection(targets):
        raise ValueError("Source and target frames overlap")
    if case["mode"] == "sequential" and len(targets) != 21:
        raise ValueError("Sequential replay requires 21 targets")
    if video:
        src = [capture_id(dataset, n, key) for n in sources]
        dst = [capture_id(dataset, n, target_key) for n in targets]
        if (case["mode"] != "sequential" or case["times"] != sorted(set(case["times"]))
                or [t for _, t in src] != case["times"] or [t for _, t in dst] != case["times"]
                or len({c for c, _ in dst}) != 1 or any(a == b for a, b in zip(src, dst, strict=True))):
            raise ValueError("Expected distinct cameras at matching, increasing capture times")


def read_cases(path="splits/benchmark.jsonl"):
    cases = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        validate(case)
        if case["family"] in cases:
            raise ValueError("Duplicate benchmark scene")
        cases[case["family"]] = case
    if not cases:
        raise ValueError("Empty benchmark")
    return cases


def image_tensor(image):
    return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255


class MipScene:
    """Project only the sparse COLMAP observations tracked in each source photo."""

    def __init__(self, path):
        import pycolmap

        self.path = path
        self.model = pycolmap.Reconstruction(str(path / "sparse" / "0"))
        self.photos = {photo.name: photo for photo in self.model.images.values()}

    def frame(self, name, source):
        import pycolmap

        photo = self.photos[Path(name).name]
        camera = self.model.cameras[photo.camera_id]
        if camera.model != pycolmap.CameraModelId.PINHOLE:
            raise ValueError("Use the undistorted Mip-NeRF 360 reconstruction")
        with Image.open(self.path / name) as image:
            k = camera.calibration_matrix().astype(np.float32)
            k[0] *= image.width / camera.width
            k[1] *= image.height / camera.height
            rgb = image_tensor(image)
        world_to_camera = photo.cam_from_world().matrix()
        pose = np.linalg.inv(np.vstack([world_to_camera, [0, 0, 0, 1]])).astype(np.float32)
        frame = crop_frame(rgb, k, pose)
        if source:
            xyz = np.asarray([self.model.points3D[p.point3D_id].xyz for p in photo.points2D
                              if p.has_point3D() and p.point3D_id in self.model.points3D]).reshape(-1, 3)
            camera_xyz = xyz @ world_to_camera[:, :3].T + world_to_camera[:, 3]
            uv = camera_xyz @ frame.k.numpy().T
            xy = np.rint(uv[:, :2] / uv[:, 2:] - 0.5).astype(int)
            x, y = xy.T
            valid = (uv[:, 2] > 0) & (x >= 0) & (x < 832) & (y >= 0) & (y < 480)
            depth = np.full((480, 832), np.inf, np.float32)
            np.minimum.at(depth, (y[valid], x[valid]), uv[valid, 2])
            depth[~np.isfinite(depth)] = 0
            frame.depth = torch.from_numpy(depth)
        return frame


def dycheck_frame(path, name, source):
    meta = json.loads((path / "camera" / f"{name}.json").read_text())
    if not np.allclose(meta["radial_distortion"], 0) or not np.allclose(meta["tangential_distortion"], 0):
        raise ValueError("Use undistorted DyCheck observations")
    fx, (cx, cy) = meta["focal_length"], meta["principal_point"]
    k = np.array([[fx, meta["skew"], cx], [0, fx * meta["pixel_aspect_ratio"], cy], [0, 0, 1]], np.float32)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.asarray(meta["orientation"]).T
    pose[:3, 3] = meta["position"]
    folder = path / "rgb" / "2x" if (path / "rgb" / "2x").exists() else path / "rgb2x"
    depth = None
    with Image.open(folder / f"{name}.png") as image:
        k[0] *= image.width / meta["image_size"][0]
        k[1] *= image.height / meta["image_size"][1]
        if source:
            folder = path / "depth"
            if (folder / "2x").exists():
                folder = folder / "2x"
            depth = np.load(folder / f"{name}.npy", allow_pickle=False).squeeze().astype(np.float32)
            if depth.shape != (image.height, image.width):
                raise ValueError("DyCheck needs matching 2x RGB and projective depth maps")
            if "A" in image.getbands():
                depth[np.asarray(image.getchannel("A")) == 0] = 0
        return crop_frame(image_tensor(image), k, pose, depth, evaluation=True)


@dataclass
class Observations:
    """Decoded benchmark observations. No resizing to the model grid or registration yet."""
    rgb: torch.Tensor
    depth: torch.Tensor
    pose: torch.Tensor
    intrinsics: torch.Tensor
    target_pose: torch.Tensor
    target_k: torch.Tensor
    target_rgb: torch.Tensor
    video: bool

    def request(self, index):
        return replace(self, target_pose=self.target_pose[index:index+1], target_k=self.target_k[index:index+1],
                       target_rgb=torch.empty(0))

    def prepare(self, *, images=None, single=False):
        if images is None:
            images = builder_rgb(self.rgb.float() / 255)
        depth = torch.from_numpy(np.stack([nearest(z, BUILDER_HW) for z in self.depth]))
        k = scale_k(self.intrinsics, NATIVE_HW, BUILDER_HW)
        poses = torch.cat((self.pose, self.target_pose))
        points, valid, poses = register_sources(depth, poses, k, minimum=16)
        n = len(self.rgb)
        clip = Clip(self.rgb, images, k, poses[:n], points, valid, self.target_k, poses[n:],
                    self.target_rgb, self.video, single_source=single and n == 1)
        return clip, dict(depth=depth, pose=self.pose, k=k)


def read_observations(root, case, count, *, with_targets=False):
    if count not in counts(case):
        raise ValueError("Unsupported input count")
    dataset = case["family"].partition("/")[0]
    key = case["scene"]
    path = Path(root) / dataset / key
    if dataset == "mipnerf360":
        read = MipScene(path).frame
    elif dataset == "dycheck":
        def read(name, source):
            return dycheck_frame(path, name, source)
    else:
        src = Scene(root, dataset, key)
        dst = Scene(root, dataset, case["target_scene"]) if "target_scene" in case else src

        def read(name, source):
            scene = src if source else dst
            return scene.frame(scene.index[name], source, evaluation=True)

    sources = [read(name, True) for name in case["sources"][:count]]
    targets = [read(name, False) for name in case["targets"]]
    def rgb8(frames):
        return (torch.stack([f.rgb for f in frames]) * 255).round().byte()

    return Observations(rgb8(sources), torch.stack([x.depth for x in sources]),
                        torch.stack([x.pose for x in sources]), torch.stack([x.k for x in sources]),
                        torch.stack([x.pose for x in targets]), torch.stack([x.k for x in targets]),
                        rgb8(targets) if with_targets else torch.empty(0), case["kind"] == "dynamic")


def load_case(root, case, count):
    """Return a replay clip and the original source geometry for independent scoring."""
    return read_observations(root, case, count, with_targets=True).prepare()


def read_selection(path):
    """Validate the request IDs before opening any dataset files."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    seen = set()
    for row in rows:
        key = row["family"], row["task"]
        sources, targets = row["sources"], row["targets"]
        count = {"single": 1, "multi": 4, "video": 21}.get(row["task"])
        if key in seen or count != len(sources) or len(targets) not in ((21,) if count == 21 else (1, 21)):
            raise ValueError(f"Duplicate or malformed development request {key}")
        for value in [row["family"], *sources, *targets]:
            if "/" not in value or ":" in value or "\\" in value or set(value.split("/")) & {"", ".", ".."}:
                raise ValueError(f"Invalid frame or family ID in {key}")
        observed = row["family"].split("/")[0] in {"sailvos3d", "omniworld"}
        if (observed and (count != 21 or sources != targets)) or (not observed and set(sources) & set(targets)):
            raise ValueError(f"Unexpected source/target overlap in {key}")
        if type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32:
            raise ValueError(f"Invalid noise seed in {key}")
        seen.add(key)
    if not rows:
        raise ValueError("Empty development manifest")
    # The single-view task uses the same calibrated scene as its multi-view pair.
    groups = {r["family"]: r["sources"] for r in rows if r["task"] == "multi"}
    for row in rows:
        if row["task"] == "single" and row["family"] in groups:
            row["alignment_sources"] = groups[row["family"]]
    return rows


def main():
    parser = argparse.ArgumentParser(description="Check split disjointness and optionally load a benchmark scene.")
    parser.add_argument("--splits", type=Path, default=Path("splits"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--family")
    parser.add_argument("--views", type=int)
    args = parser.parse_args()
    train, dev = (read_split(args.splits / f"{s}.tsv") for s in ("train", "dev"))
    cases = read_cases(args.splits / "benchmark.jsonl")
    selection = read_selection(args.splits / "selection.jsonl")
    families = {row["family"] for row in selection}
    if not dev.keys() <= families or len(families) != 538 or len(selection) != 1043:
        raise ValueError("Incomplete checkpoint selection manifest")
    if train.keys() & families or (train.keys() | families) & cases.keys():
        raise ValueError("Overlapping train, development or test scenes")
    modes = Counter((c["kind"], c["mode"], len(c["targets"])) for c in cases.values())
    if modes != {("static", "independent", 3): 25, ("static", "independent", 21): 10,
                 ("static", "sequential", 21): 36, ("dynamic", "sequential", 21): 28}:
        raise ValueError("Unexpected benchmark composition")
    print(json.dumps(dict(train=len(train), dev=len(families), dev_subset=len(dev), test=len(cases),
                          inputs=sum(len(counts(c)) for c in cases.values()),
                          targets=sum(len(c["targets"]) * len(counts(c)) for c in cases.values()))))
    if args.family:
        if not args.data:
            parser.error("--family requires --data")
        case = cases[args.family]
        clip, _ = load_case(args.data, case, args.views or counts(case)[0])
        print(json.dumps(dict(source=list(clip.images.shape), targets=list(clip.target_rgb.shape),
                              valid_points=int(clip.valid.sum()))))


if __name__ == "__main__":
    main()
