import unittest
import weakref
from importlib.util import find_spec
from pathlib import Path
import tempfile

import torch

from nanorelive.demo import block_indices
from nanorelive.generator import fixed_prompt
from nanorelive.render import camera_path


class ReplayTests(unittest.TestCase):
    def test_partial_blocks_preserve_real_frames(self):
        for count in (1, 8, 9, 10, 21, 93, 96):
            kept = []
            for block, (indices, used) in enumerate(block_indices(count)):
                self.assertEqual(len(indices), 9 if block == 0 else 12)
                self.assertTrue(all(i == count - 1 for i in indices[used:]))
                kept.extend(indices[:used])
            self.assertEqual(kept, list(range(count)))

    def test_gaussian_depth_gradients_release_the_input(self):
        from nanorelive.render import gaussian_layer

        depth = torch.ones(12, 14, requires_grad=True)
        ref = weakref.ref(depth)
        layer = gaussian_layer(torch.zeros(3, 12, 14), depth, torch.eye(4), torch.eye(3))
        layer["means"][:, 2].sum().backward()
        self.assertTrue(torch.isfinite(depth.grad).all())
        self.assertGreater(depth.grad.abs().sum().item(), 0)
        del layer, depth
        self.assertIsNone(ref())

    def test_camera_sweep_keeps_pivot_in_view(self):
        poses = torch.eye(4).repeat(5, 1, 1)
        poses[:, 0, 3] = torch.arange(5)
        k = torch.eye(3).repeat(5, 1, 1)
        k[:, 0, 2], k[:, 1, 2] = 245, 140
        moved, scaled = camera_path(poses, k, torch.full((5, 2, 2), 3.0))
        self.assertGreater(float((moved[:, 0, 3] - poses[:, 0, 3]).abs().max()), 0.5)
        torch.testing.assert_close(moved[:, :3, 3] + 3 * moved[:, :3, 2], poses[:, :3, 3] + 3 * poses[:, :3, 2])
        torch.testing.assert_close(scaled[:, :2, 2], torch.tensor([[416.0, 240.0]]).expand(5, -1))

    def test_object_motion_preserves_original_scene(self):
        from nanorelive.render import transform

        original = {"means": torch.tensor([[2., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0]]),
                    "quats": torch.tensor([[1., 0, 0, 0]]).repeat(4, 1)}
        moved = transform(original, 3, [0, 1, 0], [0, 0, 0, 1])
        self.assertEqual(moved["means"].tolist(), [[2, 0, 0], [3, 1, 0], [2, 1, 0], [1, 1, 0]])
        self.assertEqual(original["means"][1].tolist(), [1, 0, 0])
        self.assertEqual(original["quats"][1].tolist(), [1, 0, 0, 0])

    @unittest.skipUnless(find_spec("av"), "Install the demo dependencies for video I/O")
    def test_export_preserves_display_times(self):
        from fractions import Fraction
        from nanorelive.video import VideoClock, read_video, save_video

        source = torch.zeros(4, 3, 48, 84, dtype=torch.uint8)
        clock = VideoClock(Fraction(24), Fraction(1, 12000), [0, 400, 900, 1500], 2000)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "take.mp4"
            save_video(source, clock, path)
            _, actual = read_video(path)
        self.assertEqual([t * clock.base for t in clock.ticks + [clock.end]],
                         [t * actual.base for t in actual.ticks + [actual.end]])

    def test_fixed_text_condition(self):
        text = fixed_prompt("cpu")
        self.assertEqual(text.shape, (1, 512, 4096))
        self.assertEqual(text.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(text).all())
        self.assertTrue(text[:, :11].abs().sum(dim=-1).gt(0).all())
        self.assertFalse(text[:, 11:].any())
