"""Write tiny calibrated WAI sequences to exercise the loaders without downloading a dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def write_scene(root, dataset, key, length, stereo):
    folder = root / dataset / key
    folder.mkdir(parents=True)
    y, x = np.indices((96, 168))
    frames = []
    for t in range(length):
        for camera in range(2 if stereo else 1):
            side = ("left", "right")[camera]
            name = f"toy_{side}-{t:04d}" if stereo else f"{t:04d}"
            shift = t + camera * 5
            pose = np.eye(4)
            pose[0, 3] = shift * 3 / 150
            grid = ((x + shift) // 12 + y // 12) % 2
            rgb = np.stack((60 + 110 * grid, 40 + 2 * y, 80 + (x + shift) % 160), -1).astype(np.uint8)
            center = 55 + (2 * t if stereo else 0) - shift
            rgb[(x - center) ** 2 + (y - 48) ** 2 < 15 ** 2] = [255, 195, 40]
            Image.fromarray(rgb).save(folder / f"{name}.png")
            frames.append(dict(frame_name=name, image_path=f"{name}.png", depth_path="plane.npy",
                               transform_matrix=pose.tolist()))
    np.save(folder / "plane.npy", np.full((96, 168), 3.0, np.float32))
    meta = dict(dataset_name=dataset, scene_name=key, camera_model="PINHOLE", camera_convention="opencv",
                w=168, h=96, fl_x=150, fl_y=150, cx=84, cy=48, frames=frames,
                frame_modalities={"image": {"format": "image", "path": "image_path"},
                                  "depth": {"format": "numpy", "path": "depth_path"}})
    (folder / "scene_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the toy data")
    root = parser.parse_args().output
    root.mkdir(parents=True)
    write_scene(root, "mvs_synth", "short", 9, False)
    write_scene(root, "mvs_synth", "path", 36, False)
    write_scene(root, "dynamicreplica", "pair", 21, True)
    (root / "toy.tsv").write_text(
        "family\tsequences\tfallback_index\tvariant\n"
        "mvs_synth/short\tshort\t0\t0\nmvs_synth/path\tpath\t0\t0\ndynamicreplica/pair\tpair\t0\t0\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
