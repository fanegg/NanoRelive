from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

from nanorelive.benchmark import read_cases, read_selection, validate
from nanorelive.select import aggregate, load_request
from nanorelive.data import Scene, crop_frame, make_clip
from nanorelive.evaluate import groups
from nanorelive.sampling import REVISIT, Sampler, read_split, video_views

ROOT = Path(__file__).resolve().parents[1]


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "toy"
        subprocess.run([sys.executable, str(ROOT / "examples/prepare_toy.py"), str(cls.root)], check=True)
        cls.sampler = Sampler(cls.root, cls.root / "toy.tsv")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_splits(self):
        train, dev = (read_split(ROOT / "splits" / f"{s}.tsv") for s in ("train", "dev"))
        cases = read_cases(ROOT / "splits/benchmark.jsonl")
        self.assertEqual((len(train), len(dev), len(cases)), (20604, 530, 99))
        self.assertFalse(train.keys() & dev.keys())
        self.assertFalse((train.keys() | dev.keys()) & cases.keys())
        path = ROOT / "splits/selection.jsonl"
        requests = read_selection(path)
        families = {row["family"] for row in requests}
        self.assertEqual(len(families), 538)
        self.assertEqual(len(requests), 1043)
        self.assertEqual(len({(v["family"], v["task"]) for v in requests}), len(requests))
        self.assertTrue(dev.keys() < families)
        self.assertFalse((train.keys() | cases.keys()) & families)
        self.assertEqual(sum(len(row["targets"]) for row in requests), 19103)
        for row in requests:
            self.assertEqual(row["family"] not in dev, row["sources"] == row["targets"])
        self.assertEqual(len(groups(cases)), 312)
        self.assertEqual(sum(len(cases[f]["targets"]) for f, n in groups(cases)), 4752)
        video = next(c for c in cases.values() if c["kind"] == "dynamic")
        with self.assertRaises(ValueError):
            validate(dict(video, times=video["times"][::-1]))
        static = next(c for c in cases.values() if c["kind"] == "static")
        with self.assertRaises(ValueError):
            validate(dict(static, targets=[static["sources"][0], *static["targets"][1:]]))

    def test_development_scores(self):
        requests = [
            dict(family="a/one", targets=[1]), dict(family="a/one", targets=[1, 2]),
            dict(family="b/two", targets=[1]),
        ]
        self.assertAlmostEqual(aggregate(requests, [[0.1], [0.2, 0.4], [0.8]]), 0.5)
        with self.assertRaises(ValueError):
            aggregate(requests, [[0.1], [0.2], [0.8]])
        with self.assertRaises(ValueError):
            aggregate(requests, [[0.1], [0.2, 0.4], [float("nan")]])

    def test_development_request(self):
        row = dict(family="mvs_synth/short", sources=["short/0001"], targets=["short/0005"],
                   task="single", seed=5)
        clip = load_request(self.root, row)
        self.assertEqual(len(clip.target_rgb), 1)
        self.assertFalse(torch.equal(clip.source_rgb, clip.target_rgb))
        path = self.root / "invalid.jsonl"
        for rows in ([row, row], [dict(row, targets=row["sources"])], [dict(row, sources=["../x"])]):
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_selection(path)

    def test_static_and_single(self):
        long = self.sampler.draw(16, family="mvs_synth/path", fixed=True)
        self.assertEqual(long.schedule, REVISIT)
        self.assertEqual(len(long.schedule), 93)
        self.assertEqual(tuple(long.clip.images.shape), (4, 3, 280, 490))
        self.assertEqual(len(long.clip.target_rgb), 21)
        short = self.sampler.draw(2, family="mvs_synth/short")
        self.assertEqual(tuple(short.clip.images.shape), (1, 3, 280, 490))
        self.assertEqual(len(short.schedule), 9)
        self.assertEqual(len(set(short.schedule)), 1)
        torch.testing.assert_close(short.clip.source_pose[0], torch.eye(4))
        repeat = self.sampler.draw(2, family="mvs_synth/short")
        self.assertEqual(short.seed, repeat.seed)
        torch.testing.assert_close(short.clip.target_pose, repeat.clip.target_pose)

    def test_video(self):
        clip = self.sampler.draw(0, fixed=True).clip
        self.assertTrue(clip.video)
        self.assertEqual(len(clip.target_rgb), len(clip.images))
        self.assertEqual(len(clip.images), 21)
        baseline = (clip.source_pose[:, 0, 3] - clip.target_pose[:, 0, 3]).abs()
        self.assertGreater(float(baseline.min()), 0)
        torch.testing.assert_close(baseline, baseline[0].expand(21))

    def test_native_stereo(self):
        base = self.root / "processed_vkitti"
        (base / "Scene02").mkdir(parents=True)
        for camera in range(2):
            folder = base / "Scene01" / "clone" / f"Camera_{camera}"
            folder.mkdir(parents=True)
            for i in range(21):
                pose = np.eye(4)
                pose[0, 3] = i / 100 + camera / 10
                k = np.array([[50, 0, 32], [0, 50, 16], [0, 0, 1]])
                np.savez(folder / f"{i:05d}_cam.npz", camera_intrinsics=k, camera_pose=pose)
                cv2.imwrite(str(folder / f"{i:05d}_depth.png"), np.full((32, 64), 250, np.uint16))
                cv2.imwrite(str(folder / f"{i:05d}_rgb.jpg"), np.full((32, 64, 3), 80, np.uint8))
        scene = Scene(self.root, "vkitti", "Scene01/clone/Camera_0")
        target, src, dst = video_views(scene, np.random.default_rng(42))
        self.assertEqual(target.key, "Scene01/clone/Camera_1")
        self.assertEqual(src, dst)
        self.assertAlmostEqual(float(scene.frame(src[0], True).depth.mean()), 2.5)

    def test_crop_and_source_only_scale(self):
        image = torch.zeros(3, 100, 200)
        k = np.array([[100, 0, 100], [0, 120, 50], [0, 0, 1]], np.float32)
        pose = np.eye(4, dtype=np.float32)
        depth = np.full((100, 200), 2, np.float32)
        frame = crop_frame(image, k, pose, depth)
        expected = torch.tensor([(100 - 13) * 832 / 173, 240])
        torch.testing.assert_close(frame.k[:2, 2], expected)
        target = crop_frame(image, k, pose)
        first = make_clip([frame], [target], "single")
        target.rgb.fill_(1)
        target.pose = target.pose.clone()
        target.pose[0, 3] = 100
        second = make_clip([frame], [target], "single")
        torch.testing.assert_close(first.points, second.points)
        torch.testing.assert_close(first.source_pose, second.source_pose)
        self.assertFalse(torch.equal(first.target_rgb, second.target_rgb))
        invalid = crop_frame(image, k, pose, depth * 0)
        with self.assertRaises(ValueError):
            make_clip([invalid], [target], "single")
        selected = make_clip([invalid, frame], [target], "single")
        torch.testing.assert_close(first.points, selected.points)


if __name__ == "__main__":
    unittest.main()
