"""Full-frame RGB metrics and source-view geometry metrics."""

from collections import defaultdict
import inspect
from pathlib import Path
import math
from statistics import mean

import torch

IMAGE = ("psnr", "ssim", "lpips_vgg", "dists")
GEOMETRY = ("pointmaps_abs_rel", "pointmaps_inlier_thres_103", "z_depth_abs_rel",
            "z_depth_inlier_thres_103", "pose_ate_rmse", "pose_auc_5")


class ImageMetrics:
    """LPIPS-VGG and the authors' DISTS implementation, both on complete RGB frames."""
    def __init__(self, device):
        from DISTS_pytorch import DISTS
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).net
        self.dists = DISTS(load_weights=False)
        path = Path(inspect.getfile(DISTS)).with_name("weights.pt")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            self.dists.alpha.copy_(weights["alpha"])
            self.dists.beta.copy_(weights["beta"])
        for net in (self.lpips, self.dists):
            net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def image_scores(prediction, target, perceptual, device):
    from torchmetrics.functional.image import structural_similarity_index_measure

    if prediction.shape != target.shape or prediction.dtype != torch.uint8 or target.dtype != torch.uint8:
        raise ValueError("Expected matched RGB8 predictions and targets")
    # Keep the RGB layout of decoded targets for the perceptual networks.
    target = target.contiguous(memory_format=torch.channels_last)
    frames = []
    for pred, truth in zip(prediction, target, strict=True):
        x, y = pred[None].to(device).float() / 255, truth[None].to(device).float() / 255
        mse = (x - y).square().mean(1).mean().clamp_min(1e-12)
        ssim = structural_similarity_index_measure(x, y, data_range=1.0, gaussian_kernel=True,
                                                    sigma=1.5, kernel_size=11)
        frames.append(dict(psnr=float(-10 * mse.log10()), ssim=float(ssim),
                           lpips_vgg=float(perceptual.lpips(x, y, normalize=True).mean()),
                           dists=float(perceptual.dists(x, y).mean())))
    return {**{k: mean(f[k] for f in frames) for k in IMAGE}, "frames": frames}


def geometry_fields(depth, k, pose, points=None):
    from mapanything.utils.geometry import (
        convert_z_depth_to_depth_along_ray, depthmap_to_camera_frame, get_rays_in_camera_frame,
        rotation_matrix_to_quaternion,
    )

    local, valid = depthmap_to_camera_frame(depth, k)
    _, rays = get_rays_in_camera_frame(k, *depth.shape[-2:], normalize_to_unit_sphere=True)
    quats = rotation_matrix_to_quaternion(pose[:, :3, :3])
    if points is None:
        world = torch.einsum("bhwi,bji->bhwj", local, pose[:, :3, :3]) + pose[:, None, None, :3, 3]
        return dict(img=depth.new_zeros(len(depth), 3, *depth.shape[-2:]), camera_pose=pose, pts3d=world,
                    pts3d_cam=local, ray_directions_cam=rays, camera_pose_quats=quats,
                    camera_pose_trans=pose[:, :3, 3], valid_mask=valid & torch.isfinite(local).all(-1),
                    is_metric_scale=torch.zeros(len(depth), device=depth.device, dtype=torch.bool))
    return dict(pts3d=points, pts3d_cam=local, ray_directions=rays, cam_trans=pose[:, :3, 3], cam_quats=quats,
                depth_along_ray=convert_z_depth_to_depth_along_ray(depth, k).unsqueeze(-1))


@torch.no_grad()
def geometry_scores(source, prediction, device):
    from dvlt.evaluation.accuracy import batch_metrics, validate_predictions
    from dvlt.evaluation.metrics import get_all_info_for_metric_computation, m_rel_ae, thresh_inliers

    batch, predicted = [], []
    if prediction["depth"].shape != source["depth"].shape:
        raise ValueError("Source depth grids differ")
    for i in range(len(source["depth"])):
        for tensors, rows, keys in [(source, batch, ("depth", "k", "pose")),
                                    (prediction, predicted, ("depth", "k", "pose", "points"))]:
            rows.append(geometry_fields(*(tensors[k][i:i + 1].to(device).float() for k in keys)))
        if not batch[-1]["valid_mask"].any():
            raise ValueError("No reference points for a source view")
    validate_predictions(predicted, len(batch))
    if len(batch) > 1:
        return batch_metrics(batch, predicted)[0]
    gt, pred, masks = get_all_info_for_metric_computation(batch, predicted)
    mask = masks[0][0].numpy()
    result = {"pose_ate_rmse": None, "pose_auc_5": None}
    for name, key in (("pointmaps", "pts3d"), ("z_depth", "z_depths")):
        x, y = gt[key][0][0].numpy(), pred[key][0][0].numpy()
        result[name + "_abs_rel"] = float(m_rel_ae(x, y, mask=mask))
        result[name + "_inlier_thres_103"] = float(thresh_inliers(x, y, thresh=1.03, mask=mask))
    return result


def aggregate(rows, cases, stage):
    """Average scene means by dataset, view count, domain and scene type."""
    metrics = GEOMETRY if stage == "geometry" else IMAGE
    seen = set()
    for row in rows:
        case = cases[row["family"]]
        group = row["family"], row["source_count"]
        if group in seen or row["targets"] != len(case["targets"]):
            raise ValueError("Duplicate or incomplete scene group")
        seen.add(group)
        for key in metrics:
            x = row[stage][key]
            if key.startswith("pose_") and row["source_count"] == 1:
                if x is not None:
                    raise ValueError("Single-image poses are undefined")
            elif x is None or not math.isfinite(x):
                raise ValueError(f"Invalid {stage} score for {key}")
    result = {}
    for key in metrics:
        buckets = defaultdict(list)
        for row in rows:
            case = cases[row["family"]]
            value = row[stage][key]
            if value is not None:
                dataset = case["family"].split("/")[0]
                buckets[case["kind"], case["domain"], row["source_count"], dataset].append(value)
        for _ in range(5):
            reduced = defaultdict(list)
            for identity, values in buckets.items():
                average = mean(values)
                label = "/".join(map(str, identity)) or "overall"
                result.setdefault(label, {})[key] = average
                if identity:
                    reduced[identity[:-1]].append(average)
            buckets = reduced
    return result


def composite(groups, stage):
    """Compute each scene type's index on its aggregated metrics before averaging."""
    def score(row):
        if stage == "geometry":
            errors = ["pointmaps_abs_rel", "z_depth_abs_rel", "pose_ate_rmse"]
            accuracy = [100 * row[k] for k in ("pointmaps_inlier_thres_103", "z_depth_inlier_thres_103")]
            return mean([*accuracy, row["pose_auc_5"], *(100 / (1 + row[k]) for k in errors)])
        error = 10 ** (-row["psnr"] / 10) * math.sqrt(1 - row["ssim"]) * row["lpips_vgg"] * row["dists"]
        return 100 / (1 + error ** .25)

    result = {kind: score(groups[kind]) for kind in ("static", "dynamic")}
    return dict(result, overall=mean(result.values()))
