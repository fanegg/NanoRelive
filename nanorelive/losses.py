"""Image supervision on generated frames and native LoopViM source losses."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

SYNTHETIC = {"hypersim", "mvs_synth", "unrealstereo4k", "dynamicreplica", "paralleldomain4d", "spring", "vkitti"}


class Perceptual:
    def __init__(self, device):
        from torchmetrics.functional.image.dists import DISTSNetwork
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).net
        self.dists = DISTSNetwork()
        for model in (self.lpips, self.dists):
            model.to(device).eval().requires_grad_(False)

    def loss(self, prediction, target):
        """One frame per perceptual forward, equal weight for every displayed frame."""
        losses = []
        for image, truth in zip(prediction, target, strict=True):
            x, y = image[None].float(), truth[None].float() / 255
            perceptual = checkpoint(self.lpips, x, y, normalize=True, use_reentrant=False).mean()
            structure = checkpoint(self.dists, x, y, require_grad=True, use_reentrant=False).mean()
            coarse = F.l1_loss(F.avg_pool2d(x, 16), F.avg_pool2d(y, 16))
            losses.append(perceptual + structure + 0.05 * F.l1_loss(x, y) + 0.5 * coarse)
        return torch.stack(losses).mean()


class GeometryLoss:
    def __init__(self):
        from dvlt.model_components.loss import CameraLoss, DepthLoss, MultiTaskLoss, PointLoss, RayLoss

        self.loss = MultiTaskLoss({
            "pmap": dict(loss_class=PointLoss, weight=1.0, kwargs={"grad_loss": None}),
            "depth": dict(loss_class=DepthLoss, weight=1.0, kwargs={"grad_loss": "edge"}),
            "ray": dict(loss_class=RayLoss, weight=1.0),
            "cam": dict(loss_class=CameraLoss, weight=1.0),
        }, normalize=True, skip_missing=False)

    def __call__(self, prediction, clip, dataset):
        from dvlt.common.constants import DataField as D
        from dvlt.common.rays import compute_world_rays

        c2w, k = clip.source_pose[None], clip.source_k[None]
        delta = clip.points - clip.source_pose[:, None, None, :3, 3]
        depth = (delta * clip.source_pose[:, None, None, :3, 2]).sum(-1)
        batch = {
            D.IMAGES: clip.images[None], D.INTRINSICS: k, D.EXTRINSICS_C2W: c2w,
            D.WORLD_POINTS: clip.points[None], D.POINT_MASKS: clip.valid[None],
            D.DEPTHS: depth[None], D.WORLD_RAYS: compute_world_rays(c2w, k, *depth.shape[-2:]),
            D.IS_SYNTHETIC: torch.full(c2w.shape[:2], dataset in SYNTHETIC, device=c2w.device),
        }
        total, _, _ = self.loss({name: t.float() for name, t in prediction.items()}, batch)
        return total
