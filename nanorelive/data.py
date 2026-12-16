"""Calibrated RGB-D observations and held-out cameras for NanoRelive."""

from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .scene import BUILDER_HW, NATIVE_HW, builder_rgb

NATIVE = {
    "arkitscenes": ("Stream3RARKitScenes", "arkitscenes_processed"),
    "co3d": ("Stream3RCo3D", "co3d_processed"),
    "hypersim": ("Stream3RHyperSim", "hypersim_processed"),
    "mapfree": ("Stream3RMapFree", "processed_mapfree"),
    "omniworld": ("Stream3ROmniWorldGame", "OmniWorld/extracted"),
    "scannet": ("Stream3RScanNet", "processed_scannet"),
    "vkitti": ("Stream3RVKITTI2", "processed_vkitti"),
    "wildrgbd": ("Stream3RWildRGBD", "wildrgbd_processed"),
}
VIDEO = {"dynamicreplica", "paralleldomain4d", "spring", "vkitti", "dycheck"}


def capture_id(dataset, name, key):
    """Return camera ID and capture time, preserving the dataset's time units."""
    if dataset == "vkitti":
        return Path(key).name, int(name.split("_")[0])
    if dataset == "dynamicreplica":
        match = re.search(r"_(left|right)-(\d+)$", name)
    elif dataset == "spring":
        match = re.fullmatch(r"frame_(left|right)_(\d+)", name)
    elif dataset == "dycheck":
        match = re.fullmatch(r"(\d+)_(\d+)", name)
    elif dataset in ("paralleldomain4d", "unrealstereo4k"):
        pattern = r"(\d+)_(camera\d+|yaw-(?:neg-)?\d+)" if dataset == "paralleldomain4d" else r"(\d+)_cam(\d+)"
        match = re.fullmatch(pattern, name)
        if match:
            return match[2], int(match[1])
    else:
        numbers = re.findall(r"\d+(?:\.\d+)?", name)
        return "0", float(numbers[-1]) if numbers else None
    if not match:
        raise ValueError(f"Unknown capture ID {dataset}/{name}")
    return match[1], int(match[2])


@lru_cache(maxsize=7)
def native_reader(root, dataset, split="train"):
    from dvlt.data.sources.datasets import stream3r_cut3r

    name, folder = NATIVE[dataset]
    reader = getattr(stream3r_cut3r, name)(str(root / folder), split=split, validate_counts=False)
    lookup = {s.key: i for i, s in enumerate(reader.sequences)}
    if len(lookup) != len(reader.sequences):
        raise ValueError(f"Duplicate sequence IDs in {dataset}")
    return reader, lookup


def nearest(depth, hw):
    return cv2.resize(np.asarray(depth, np.float32), hw[::-1], interpolation=cv2.INTER_NEAREST)


def wai_frame(folder, meta, name, dataset, source):
    from mapanything.utils.wai.core import load_frame

    depth_key = {"dl3dv": "pred_depth/mvsanywhere", "scannetpp": "rendered_depth"}.get(dataset, "depth")
    extra = {
        "dl3dv": ["depth_confidence/mvsanywhere", "pred_mask/moge2"],
        "spring": ["pred_mask/moge2", "skymask"],
        "blendedmvs": ["pred_mask/moge2"],
    }
    channels = ["image", depth_key, *extra.get(dataset, [])] if source else ["image"]
    frame = load_frame(folder, name, modalities=channels, scene_meta=meta)
    rgb = frame["image"].float()[:3]
    if not source:
        return rgb, None
    depth = np.asarray(frame[depth_key].squeeze(), dtype=np.float32)
    if dataset == "dl3dv":
        depth = nearest(depth, rgb.shape[-2:])
        conf = nearest(frame["depth_confidence/mvsanywhere"].squeeze(), depth.shape)
        depth = np.where(conf > 0.25, depth, 0)
    if dataset in {"dl3dv", "spring", "blendedmvs"}:
        mask = nearest(frame["pred_mask/moge2"].squeeze(), depth.shape) > 0
        if dataset == "spring":
            mask &= ~np.asarray(frame["skymask"].squeeze(), dtype=bool)
        depth = np.where(mask, depth, 0)
    if dataset in {"paralleldomain4d", "unrealstereo4k", "mvs_synth", "sailvos3d"}:
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth > np.percentile(depth, 95)] = 0
    return rgb, depth


def check_camera(k, pose):
    if (k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.isfinite(pose).all()):
        raise ValueError("Invalid pinhole camera")
    rotation = pose[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3)
            or not np.isclose(np.linalg.det(rotation), 1, atol=2e-3)
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)):
        raise ValueError("Expected a rigid camera-to-world transform")


class Scene:
    """Read a single LoopViM sequence by public key, independently of catalog order."""

    def __init__(self, root, dataset, key):
        self.root, self.dataset, self.key = Path(root), dataset, key
        self.reader = None
        self.cameras = {}
        if dataset in NATIVE:
            self.reader, lookup = native_reader(self.root, dataset)
            # LoopViM indexes the last Virtual KITTI scene separately.
            if dataset == "vkitti" and key not in lookup:
                self.reader, lookup = native_reader(self.root, dataset, "test")
            self.frames = self.reader._sequence_frames(lookup[key])
            self.names = [f.rgb_path.stem for f in self.frames]
        else:
            from mapanything.utils.wai.core import load_data

            self.folder = self.root / ("scannetppv2" if dataset == "scannetpp" else dataset) / key
            self.meta = load_data(str(self.folder / "scene_meta.json"), "scene_meta")
            if self.meta["camera_convention"] != "opencv" or self.meta["camera_model"] != "PINHOLE":
                raise ValueError("WAI scenes must use OpenCV pinhole cameras")
            self.frames = self.meta["frames"]
            self.names = [f["frame_name"] for f in self.frames]
        self.index = {name: i for i, name in enumerate(self.names)}
        if not self.names or len(self.index) != len(self.names):
            raise ValueError(f"Empty or duplicate frames in {dataset}/{key}")
        self.identities = [capture_id(dataset, name, key) for name in self.names]

    def camera(self, i):
        if i not in self.cameras:
            f = self.frames[i]
            if self.reader is not None:
                k, pose = self.reader._load_camera(f)
            else:
                fx, fy, cx, cy = (f.get(key, self.meta.get(key)) for key in ("fl_x", "fl_y", "cx", "cy"))
                k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
                pose = np.asarray(f["transform_matrix"], dtype=np.float32)
            check_camera(k, pose)
            self.cameras[i] = k, pose
        return self.cameras[i]

    def frame(self, i, source, *, evaluation=False):
        if self.reader is None:
            rgb, depth = wai_frame(self.folder, self.meta, self.names[i], self.dataset, source)
        else:
            rgb = self.reader._load_rgb_frame(self.frames[i])
            depth = self.reader._load_depth(self.frames[i]) if source else None
        return crop_frame(rgb, *self.camera(i), depth, evaluation=evaluation)

    def covisibility(self):
        if self.reader is None:
            paths = sorted((self.folder / "covisibility").glob("*/pairwise_covisibility*.npy"))
            if paths:
                graph = np.load(paths[0], mmap_mode="r", allow_pickle=False)
                if graph.ndim != 2 or min(graph.shape) < len(self.frames):
                    raise ValueError("Incomplete covisibility graph")
                return graph
        return None


@dataclass
class Frame:
    rgb: torch.Tensor
    k: torch.Tensor
    pose: torch.Tensor
    depth: torch.Tensor | None


def scale_k(k, hw, new_hw):
    out = k.clone()
    out[..., 0, :] *= new_hw[1] / hw[1]
    out[..., 1, :] *= new_hw[0] / hw[0]
    return out


def crop_frame(rgb, k, pose, depth=None, *, evaluation=False):
    """Transform intrinsics and depth with the same in-bounds crop as RGB."""
    check_camera(k, pose)
    h, w = rgb.shape[-2:]
    ch, cw = min(h, round(w * 480 / 832)), min(w, round(h * 832 / 480))
    if min(ch, cw) < 1 or rgb.shape[0] != 3 or not torch.isfinite(rgb).all():
        raise ValueError("Invalid input image")
    y, x = (h - ch) // 2, (w - cw) // 2
    rgb = F.interpolate(rgb[None, :, y:y + ch, x:x + cw].float(), NATIVE_HW,
                        mode="bicubic", align_corners=False, antialias=True)[0].clamp(0, 1)
    k = torch.as_tensor(k, dtype=torch.float32).clone()
    k[0, 2] -= x
    k[1, 2] -= y
    if depth is not None:
        z = nearest(depth, (h, w))[y:y + ch, x:x + cw]
        z = np.where(np.isfinite(z) & (z > 0), z, 0)
        depth = torch.from_numpy(nearest(z, NATIVE_HW if evaluation else BUILDER_HW))
    return Frame(rgb, scale_k(k, (ch, cw), NATIVE_HW), torch.as_tensor(pose, dtype=torch.float32), depth)


@dataclass
class Clip:
    """Target RGB is supervision only. All scale estimates use source points."""

    source_rgb: torch.Tensor
    images: torch.Tensor
    source_k: torch.Tensor
    source_pose: torch.Tensor
    points: torch.Tensor
    valid: torch.Tensor
    target_k: torch.Tensor
    target_pose: torch.Tensor
    target_rgb: torch.Tensor
    video: bool
    single_source: bool = False

    def to(self, device):
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        clip = Clip(**{key: v.to(device) if torch.is_tensor(v) else v for key, v in values.items()})
        if clip.single_source:
            # Remove the other views' scale from single-view supervision on the model device.
            scale = clip.points[clip.valid].norm(dim=-1).mean().clamp_min(1e-6)
            clip.points = clip.points / scale
            clip.source_pose, clip.target_pose = clip.source_pose.clone(), clip.target_pose.clone()
            clip.source_pose[:, :3, 3] /= scale
            clip.target_pose[:, :3, 3] /= scale
            clip.single_source = False
        return clip


def register_sources(depth, pose, k, *, minimum=1):
    """Estimate the coordinate system from source views only."""
    from dvlt.common.geometry import depth_to_world_coords_points
    from dvlt.data.datasets.util import compute_normalization_transform

    n = len(depth)
    points, _, valid = depth_to_world_coords_points(depth, pose[:n], k)
    valid &= torch.isfinite(points).all(-1)
    if int(valid.sum()) < minimum:
        raise ValueError("Insufficient valid source depth for camera normalization")
    transform, scale = compute_normalization_transform(pose[:n], points, valid)
    pose = transform @ pose
    pose[:, :3, 3] /= scale
    points = (torch.einsum("shwi,ij->shwj", points, transform[:3, :3].T) + transform[:3, 3]) / scale
    if not torch.isfinite(points).all() or not torch.isfinite(pose).all():
        raise ValueError("Nonfinite source-normalized geometry")
    return points, valid, pose


def make_clip(sources, targets, task):
    if not sources or not targets or any(s.depth is None for s in sources):
        raise ValueError("Expected source RGB-D and held-out target cameras")
    if task == "video" and len(sources) != len(targets):
        raise ValueError("Video replay needs a synchronized target for each source")
    n = len(sources)
    rgb = torch.stack([f.rgb for f in sources])
    rgb8 = (rgb * 255).round().byte()
    images = builder_rgb(rgb)
    pose = torch.stack([f.pose for f in sources + targets])
    k = scale_k(torch.stack([f.k for f in sources]), NATIVE_HW, BUILDER_HW)
    # Match DataLoader worker reductions when sampling in the main process.
    threads = torch.get_num_threads()
    try:
        if threads != 1:
            torch.set_num_threads(1)
        points, valid, pose = register_sources(torch.stack([s.depth for s in sources]), pose, k)
    finally:
        if threads != 1:
            torch.set_num_threads(threads)
    source_pose, target_pose = pose[:n], pose[n:]
    single = task == "single"
    if single:
        i = int(valid.flatten(1).any(1).nonzero()[0, 0])
        rgb8, images, k, source_pose, points, valid = (
            tensor[i:i + 1] for tensor in (rgb8, images, k, source_pose, points, valid)
        )
        if i:
            origin = torch.linalg.inv(source_pose[0])
            points = torch.einsum("shwi,ji->shwj", points, origin[:3, :3]) + origin[:3, 3]
            source_pose, target_pose = origin @ source_pose, origin @ target_pose
    return Clip(rgb8, images, k, source_pose, points, valid, torch.stack([f.k for f in targets]), target_pose,
                (torch.stack([f.rgb for f in targets]) * 255).round().byte(), task == "video", single)
