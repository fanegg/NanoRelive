import argparse
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from nanorelive.scene import frame_numbers, prepare_rgb, read_frames
from nanorelive.weights import load_component, verify_component


class SourceTests(unittest.TestCase):
    def test_explicit_sampling(self):
        self.assertEqual(frame_numbers("0,12,24"), [0, 12, 24])
        for bad in ["", "-1", "3,3", "3,2", "0,", "a"]:
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                frame_numbers(bad)

    def test_black_borders_are_cropped(self):
        images = torch.zeros(2, 3, 480, 900, dtype=torch.uint8)
        images[:, 0, :, 34:-34] = 255
        rgb = prepare_rgb(images)
        self.assertEqual(rgb.shape, (2, 3, 280, 490))
        self.assertTrue(torch.allclose(rgb[:, 0], torch.ones_like(rgb[:, 0])))
        self.assertEqual(rgb[:, 1:].count_nonzero().item(), 0)

    def test_decode_selected_rgb_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.avi"
            out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 32))
            self.assertTrue(out.isOpened())
            for bgr in ((0, 0, 255), (0, 255, 0), (255, 0, 0)):
                out.write(np.full((32, 64, 3), bgr, dtype=np.uint8))
            out.release()
            frames = read_frames(video, [0, 2])
            self.assertEqual(frames.shape, (2, 3, 32, 64))
            self.assertEqual(frames.float().mean((2, 3)).argmax(1).tolist(), [0, 2])
            with self.assertRaisesRegex(ValueError, "frame 3"):
                read_frames(video, [0, 3])

    def test_reject_invalid_image_layout(self):
        with self.assertRaises(ValueError):
            prepare_rgb(torch.zeros(3, 4, 4))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "scene_builder.safetensors"
        self.model = torch.nn.Linear(2, 3)
        save_file(self.model.state_dict(), str(self.path))
        self.original = self.path.read_bytes()
        record = {"bytes": len(self.original), "sha256": hashlib.sha256(self.original).hexdigest()}
        (self.root / "weights.json").write_text(json.dumps({"files": {self.path.name: record}}))

    def test_strict_checkpoint_loading(self):
        for device in ["cpu", "meta"]:
            loaded = load_component(torch.nn.Linear(2, 3, device=device), self.root, "scene_builder")
            self.assertTrue(torch.equal(loaded.weight, self.model.weight))
        with self.assertRaises(RuntimeError):
            load_component(torch.nn.Linear(1, 3), self.root, "scene_builder")

    def test_loading_does_not_rescan_weights(self):
        with patch("nanorelive.weights.hashlib.sha256", side_effect=AssertionError):
            load_component(torch.nn.Linear(2, 3), self.root, "scene_builder")

    def test_reject_corrupt_download(self):
        with self.assertRaises(ValueError):
            verify_component(self.root, "unknown")
        self.path.write_bytes(self.original[:-1])
        with self.assertRaisesRegex(ValueError, "size"):
            verify_component(self.root, "scene_builder")
        self.path.write_bytes(self.original[:-1] + bytes([self.original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_component(self.root, "scene_builder")
