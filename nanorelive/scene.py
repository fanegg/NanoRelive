"""Offline NanoRelive scene reconstruction from one or more video frames."""

import argparse
from pathlib import Path

import cv2
import torch
from safetensors.torch import save
from torch.nn import functional as F

from .weights import load_component

NATIVE_HW = (480, 832)
BUILDER_HW = (280, 490)


def frame_numbers(value):
    try:
        frames = [int(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated frame numbers, e.g. 0,12,24") from exc
    if frames[0] < 0 or sorted(set(frames)) != frames:
        raise argparse.ArgumentTypeError("Frame numbers must be nonnegative and strictly increasing")
    return frames


def read_frames(path, frames):
    """Decode in presentation order. Never silently duplicate an absent frame."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Unable to decode {path.name}")
        images = []
        for index in range(frames[-1] + 1):
            if not cap.grab():
                raise ValueError(f"Video ended before requested frame {frames[len(images)]}")
            if index != frames[len(images)]:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Failed to decode frame {index}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(torch.from_numpy(rgb).permute(2, 0, 1))
        return torch.stack(images)
    finally:
        cap.release()


def native_rgb(images):
    """Center crop and resize RGB frames to the generator's resolution."""
    if images.ndim != 4 or images.shape[1] != 3 or images.dtype != torch.uint8 or not images.shape[0]:
        raise ValueError("Expected uint8 RGB frames of shape [N, 3, H, W]")
    h, w = images.shape[-2:]
    ch = min(h, round(w * NATIVE_HW[0] / NATIVE_HW[1]))
    cw = min(w, round(h * NATIVE_HW[1] / NATIVE_HW[0]))
    if min(ch, cw) < 1:
        raise ValueError("Invalid image dimensions")
    y, x = (h - ch) // 2, (w - cw) // 2
    rgb = images[:, :, y:y + ch, x:x + cw].float() / 255
    if rgb.shape[-2:] != NATIVE_HW:
        rgb = F.interpolate(rgb, size=NATIVE_HW, mode="bicubic", align_corners=False, antialias=True)
    return rgb.clamp(0, 1).contiguous()


def builder_rgb(native):
    return F.interpolate(
        native, size=BUILDER_HW, mode="bicubic", align_corners=False, antialias=True,
    ).clamp(0, 1).contiguous()


def prepare_rgb(images):
    return builder_rgb(native_rgb(images))


def load_builder(weights, device):
    from dvlt.evaluation.models import construct_network

    network = construct_network(dict(family="loopvim", depth=24, capacity=64, seed=0))
    return load_component(network, weights, "scene_builder").eval().to(device)


def scene_fields(network, rgb, prediction):
    """Keep the geometry and memory graph, with fixed camera estimates."""
    from dvlt.common.rays import rays_to_pose

    device = next(network.parameters()).device
    count, _, height, width = rgb.shape
    memory = prediction["final_scene_memory"].reshape(count, -1, 768)
    tokens = memory[:, network.patch_start_idx:]
    if tokens.shape != (count, 64, 768):
        raise ValueError(f"Unexpected scene token shape {tuple(tokens.shape)}")
    with torch.no_grad(), torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.default_generators[device.index].manual_seed(42)
        poses, intrinsics = rays_to_pose(
            prediction["rays"].float(), torch.ones_like(prediction["depth_conf"]),
            height, width, network.patch_size,
        )
    fields = {k: prediction[k][0] for k in ("depth", "depth_conf", "world_points", "rays")}
    fields.update(rgb=rgb, scene_tokens=tokens, camera_to_world=poses[0], intrinsics=intrinsics[0])
    return fields


@torch.inference_mode()
def encode_scene(network, rgb):
    """Predict in a single scene coordinate system, without target camera inputs."""
    device = next(network.parameters()).device
    # Only the image encoder is independent per frame. Solve the whole clip jointly.
    encoder = network.patch_embed_encoder
    forward = encoder.forward

    def chunks(images, **kwargs):
        features = [forward(part, **kwargs) for part in images.split(8)]
        return {key: torch.cat([item[key] for item in features]) if torch.is_tensor(value) else value
                for key, value in features[0].items()}

    if len(rgb) > 8:
        encoder.forward = chunks
    try:
        prediction = network.forward_inference(rgb.to(device)[None], return_features=True)
    finally:
        if len(rgb) > 8:
            encoder.forward = forward
    fields = scene_fields(network, rgb, prediction)
    result = {k: t.float().cpu().contiguous() for k, t in fields.items()}
    for key, tensor in result.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite values in {key}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frames", type=frame_numbers, default=[0])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".safetensors":
        parser.error("Choose a new .safetensors output file")
    rgb = prepare_rgb(read_frames(args.video, args.frames))
    network = load_builder(args.weights, args.device)
    scene = encode_scene(network, rgb)
    scene["frame_indices"] = torch.tensor(args.frames, dtype=torch.int64)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as stream:
        stream.write(save(scene, metadata={"format": "pt", "schema": "nanorelive.scene.v1"}))
    print(f"Saved {len(args.frames)} views and {scene['scene_tokens'].shape[0] * 64} scene tokens to {args.output}")


if __name__ == "__main__":
    main()
