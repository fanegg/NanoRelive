# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-FileCopyrightText: Copyright (C) 2025 Apple Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analytic Gaussian construction adapted from MapAnything and SHARP for video replay."""

import math

import numpy as np
import torch
from torch.nn import functional as F
from dvlt.common.rotation import mat_to_quat

from .scene import BUILDER_HW, NATIVE_HW


def camera_path(poses, intrinsics, depth):
    """Sweep around the scene at the median subject depth in each source camera's local frame."""
    distance = depth[depth > 0.01].median()
    if not torch.isfinite(distance):
        raise ValueError("No valid depth for camera placement")
    phase = torch.linspace(0, 2 * math.pi, len(poses), device=poses.device)
    angle = math.radians(12) * phase.sin()
    c, s = angle.cos(), angle.sin()
    offset = torch.eye(4, device=poses.device).repeat(len(poses), 1, 1)
    offset[:, 0, 0] = offset[:, 2, 2] = c
    offset[:, 0, 2], offset[:, 2, 0] = s, -s
    offset[:, 0, 3], offset[:, 2, 3] = -distance * s, distance * (1 - c)
    target_k = intrinsics.clone()
    target_k[:, 0] *= NATIVE_HW[1] / BUILDER_HW[1]
    target_k[:, 1] *= NATIVE_HW[0] / BUILDER_HW[0]
    return poses @ offset, target_k


@torch.no_grad()
def _keep_pixels(depth, pose, k):
    """Keep the edge mask discrete. Gaussian positions and scales still differentiate through depth."""
    h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), -1).float()
    rays = torch.einsum("sij,hwj->shwi", torch.linalg.inv(k[None]), pixels)
    points = torch.einsum("sij,shwj->shwi", pose[None, :3, :3], rays * depth[..., None])[0] + pose[:3, 3]
    valid = (depth > 0.01) & torch.isfinite(points).all(-1)

    padded = F.pad(points.permute(2, 0, 1), (1, 1, 1, 1)).permute(1, 2, 0)
    mask = F.pad(valid, (1, 1, 1, 1))
    offsets = [(0, 1), (1, 0), (2, 1), (1, 2)]
    normal = torch.zeros_like(points)
    has_normal = torch.zeros_like(valid)
    for (i, j), (a, b) in zip(offsets, offsets[1:] + offsets[:1]):
        first = padded[i:i+h, j:j+w] - points
        second = padded[a:a+h, b:b+w] - points
        triangle = torch.linalg.cross(first, second)
        triangle /= torch.linalg.vector_norm(triangle, dim=-1, keepdim=True) + 1e-12
        keep = valid & mask[i:i+h, j:j+w] & mask[a:a+h, b:b+w]
        normal += torch.where(keep[..., None], triangle, 0.0)
        has_normal |= keep
    normal /= torch.linalg.vector_norm(normal, dim=-1, keepdim=True) + 1e-12

    padded = F.pad(normal.permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")[0].permute(1, 2, 0)
    mask = F.pad(has_normal.float()[None, None], (1, 1, 1, 1), mode="replicate")[0, 0].bool()
    angle = torch.zeros_like(depth)
    for i in range(3):
        for j in range(3):
            dot = (normal * padded[i:i+h, j:j+w]).sum(-1)
            angle = torch.maximum(angle, torch.where(mask[i:i+h, j:j+w], dot.clamp(-1, 1).acos(), 0.0))

    def local_max(values):
        return F.max_pool2d(values[None, None], 3, 1, 1)[0, 0]

    high = local_max(torch.where(valid, depth, -torch.inf))
    low = -local_max(torch.where(valid, -depth, -torch.inf))
    edge = ((high - low) / depth > 0.03) & (local_max(angle) > math.radians(5))
    return valid & ~edge


def gaussian_layer(image, depth, pose, k, *, edit_mask=None, dynamic_mask=None):
    """Build one layer in world coordinates with unit stride and opacity 0.5."""
    h, w = depth.shape
    y, x = torch.meshgrid(
        torch.arange(0.5, h, device=depth.device), torch.arange(0.5, w, device=depth.device), indexing="ij",
    )
    grid = torch.stack((2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1), -1)

    def sample(field):
        return F.grid_sample(field[None, None].float(), grid[None], align_corners=True)[0, 0]

    z = sample(depth)
    valid = (sample(_keep_pixels(depth, pose, k)) > 0.99) & (z > 0.01)
    fx, fy = k[0, 0], k[1, 1]
    xyz = torch.stack(((x - k[0, 2]) * z / fx, (y - k[1, 2]) * z / fy, z), -1)
    world = xyz.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    means = world[valid.flatten()]
    sx, sy = z[valid] / fx, z[valid] / fy
    scales = torch.stack((sx, sy, (sx * sy).sqrt()), -1)
    rotation = mat_to_quat(pose[:3, :3])[[3, 0, 1, 2]]
    colors = image.permute(1, 2, 0)[valid]
    linear = torch.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055).pow(2.4))
    layer = dict(means=means, scales=scales, quats=rotation.expand(len(means), -1).contiguous(),
                 opacities=z.new_full((len(means),), 0.5), colors=linear.clamp(0, 1))
    # A splat belongs to a mask if either its depth footprint or its RGB sample intersects it.
    for name, mask in (("selected", edit_mask), ("dynamic", dynamic_mask)):
        if mask is not None:
            layer[name] = ((sample(mask) > 0) | mask)[valid]
    return layer


def rasterize(layer, pose, k, *, view=None, hw=NATIVE_HW):
    """Return sRGB and opacity. Keep derivatives finite for uncovered pixels."""
    from gsplat import rasterization

    h, w = hw
    if len(layer["means"]) == 0:
        return k.new_zeros(3, h, w), k.new_zeros(h, w)
    if view is None:
        view = torch.linalg.inv(pose)
    colors, alpha, _ = rasterization(
        **layer, viewmats=view[None], Ks=k[None],
        width=w, height=h, render_mode="RGB", rasterize_mode="classic", packed=False, eps2d=0.0,
    )
    rgb = colors[0].permute(2, 0, 1).float().clamp_min(0)
    nonlinear = 1.055 * rgb.clamp_min(0.0031308).pow(1 / 2.4) - 0.055
    srgb = torch.where(rgb <= 0.0031308, rgb * 12.92, nonlinear)
    return srgb.clamp(0, 1), alpha[0, ..., 0].float()


def scene_scale(points):
    """Use the same FP32 sum and count as the camera solver, including for long clips."""
    norms = points.float().norm(dim=-1).reshape(1, -1)
    count = torch.ones_like(norms).sum(dim=1)
    return float((norms.sum(dim=1) / count.clamp_min(1)).clamp(1e-3, 1e3))


def moved_view(camera, offset, scale):
    x, y, z, yaw, pitch = offset
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    pose = camera.copy()
    if any(offset):
        delta = np.array([[cy, sy*sp, sy*cp], [0, cp, -sp], [-sy, cy*sp, cy*cp]], np.float32)
        pose[:3, 3] += pose[:3, :3] @ np.asarray((x, y, z), np.float32)
        pose[:3, :3] = pose[:3, :3] @ delta
    pose[:3, 3] /= scale
    view = np.linalg.inv(pose).astype(np.float32)
    # Restore the world-space camera center before the batched rigid inverse.
    # Retain the matrix layout here because subpixel rounding can change splat order.
    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, :3] = view[:3, :3].T
    camera_to_world[:3, 3] = -view[:3, :3].T @ view[:3, 3]
    camera_to_world[:3, 3] *= scale
    rotation = camera_to_world[None, :3, :3].swapaxes(-2, -1)
    view[:3, 3:] = (-rotation @ camera_to_world[None, :3, 3:])[0]
    return view


def transform(layer, count, translation, rotation):
    """Selected points occupy the tail of the layer. Rotate around their median."""
    if not count or (not np.any(translation) and rotation is None):
        return layer
    out = dict(layer, means=layer["means"].clone())
    points = out["means"][-count:]
    if rotation is not None:
        norm = math.hypot(*rotation)
        if abs(norm - 1) > .001:
            raise ValueError("Expected a unit quaternion in wxyz order")
        q = points.new_tensor([v * (-1 if rotation[0] < 0 else 1) / norm for v in rotation])
        pivot = points.median(0).values
        offset = points - pivot
        axis = q[1:].expand_as(offset)
        twice = 2 * torch.linalg.cross(axis, offset)
        points.copy_(pivot + offset + q[0] * twice + torch.linalg.cross(axis, twice))
        quats = out["quats"] = layer["quats"].clone()
        w, xyz = quats[-count:, :1], quats[-count:, 1:]
        quats[-count:] = torch.cat((q[0] * w - (xyz * axis).sum(-1, keepdim=True),
                                    q[0] * xyz + w * axis + torch.linalg.cross(axis, xyz)), dim=-1)
    if np.any(translation):
        points.add_(points.new_tensor(translation))
    return out


def directed_video(scene, device, plan):
    """Share the static background. Insert only the moving points visible at this time."""
    points = scene["world_points"].to(device)
    scale = scene_scale(points)
    n = len(points)
    poses, intrinsics = plan["pose"], plan["k"]
    if poses.shape != (n, 4, 4) or intrinsics.shape != (n, 3, 3):
        raise ValueError("Expected one camera pose and intrinsic matrix per source frame")
    masks = torch.as_tensor(plan["dynamic"], device=device) if "dynamic" in plan else None
    edits = torch.as_tensor(plan["edit"], device=device) if "edit" in plan else None
    offsets = plan.get("offset", np.zeros((n, 3)))
    background, moving = [], []
    for i, image in enumerate(scene["rgb"]):
        layer = gaussian_layer(image.to(device), scene["depth"][i, ..., 0].to(device),
                               scene["camera_to_world"][i].to(device), scene["intrinsics"][i].to(device),
                               dynamic_mask=None if masks is None else masks[i],
                               edit_mask=None if edits is None else edits[i])
        if masks is not None:
            active = layer.pop("dynamic")
            background.append({k: v[~active] for k, v in layer.items()})
            layer = {k: v[active] for k, v in layer.items()}
        moving.append(layer)
    static = {k: torch.cat([part[k] for part in background]) for k in background[0]} if background else {}
    images, alphas = [], []
    for i, part in enumerate(moving):
        layer = {k: torch.cat([static[k], v]) for k, v in part.items()} if static else part
        selected = layer.pop("selected", None)
        if selected is not None and np.any(offsets[i]):
            means = layer["means"].clone()
            means[selected] += means.new_tensor(offsets[i])
            layer["means"] = means
        view = moved_view(poses[i], [0] * 5, scale)
        k = torch.as_tensor(intrinsics[i], device=device)
        rgb, alpha = rasterize(layer, None, k, view=torch.as_tensor(view, device=device))
        images.append(rgb.cpu())
        alphas.append(alpha.cpu())
    return torch.stack(images), torch.stack(alphas)


def render_video(scene, device, plan=None):
    """Render the layer at time t from the corresponding target camera."""
    if plan is not None:
        return directed_video(scene, device, plan)
    poses = scene["camera_to_world"].to(device)
    k = scene["intrinsics"].to(device)
    depth = scene["depth"].to(device).squeeze(-1)
    if (k[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Invalid estimated focal length")
    targets, target_k = camera_path(poses, k, depth)
    images, masks = [], []
    for i, image in enumerate(scene["rgb"].to(device)):
        layer = gaussian_layer(image, depth[i], poses[i], k[i])
        rgb, alpha = rasterize(layer, targets[i], target_k[i])
        images.append(rgb)
        masks.append(alpha)
    images, masks = torch.stack(images), torch.stack(masks)
    if not torch.isfinite(images).all() or not torch.isfinite(masks).all() or not masks.any():
        raise ValueError("Empty or invalid Gaussian rendering")
    return images, masks
