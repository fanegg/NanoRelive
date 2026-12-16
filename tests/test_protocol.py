import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from nanorelive.metrics import IMAGE, aggregate, geometry_scores
from nanorelive.replay import reference_views
from nanorelive.timing import selection, summarize
from nanorelive.training import learning_rate_factor
from nanorelive.weights import export_weights, load_component

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTest(unittest.TestCase):
    def test_generator_optimizer_order(self):
        from nanorelive.generator import TransformerBlock

        with torch.device("meta"):
            block = TransformerBlock()
        names = [key for key, _ in block.named_parameters()]
        self.assertEqual(names[10:13], ["self_attn.norm_k.weight", "norm3.weight", "norm3.bias"])

    def test_reference_slots(self):
        coverage = {i: [0, 0, 0, 0] for i in range(9)}
        for i, view in enumerate([2] + [1] * 4 + [3] * 4):
            coverage[i][view] = 100
        self.assertEqual(reference_views(coverage, list(range(9)), True), [2] + [1] * 4 + [3] * 4)
        tied = {0: [1] * 16}
        self.assertEqual(reference_views(tied, [0] * 12, False), [0] * 4 + [1] * 4 + [2] * 4)

    def test_lr_and_export(self):
        recipe = json.loads((ROOT / "training-recipe.json").read_text())
        self.assertAlmostEqual(learning_rate_factor(1, recipe), 1 / 600)
        self.assertAlmostEqual(learning_rate_factor(600, recipe), 1)
        self.assertAlmostEqual(learning_rate_factor(12000, recipe), 0.1)
        layer = torch.nn.Linear(8, 4)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "weights"
            export_weights(out, layer, layer, 3)
            other = load_component(torch.nn.Linear(8, 4), out, "generator")
            torch.testing.assert_close(layer.weight, other.weight)
            with self.assertRaises(FileExistsError):
                export_weights(out, layer, layer, 4)

    def test_hierarchical_means(self):
        rows, cases = [], {}
        for family, kind, domain, n, v in [
            ("a/0", "static", "ID", 1, 0), ("a/1", "static", "ID", 1, 2),
            ("b/0", "static", "ID", 1, 5), ("a/0", "static", "ID", 4, 9),
            ("c/0", "static", "OOD", 1, 10), ("d/0", "dynamic", "OOD", 21, 20),
        ]:
            cases[family] = dict(family=family, kind=kind, domain=domain, targets=list(range(21)))
            rows.append(dict(family=family, source_count=n, targets=21, refined=dict.fromkeys(IMAGE, v)))
        values = aggregate(rows, cases, "refined")
        self.assertEqual(values["static/ID/1"]["psnr"], 3)
        self.assertEqual(values["static/ID"]["psnr"], 6)
        self.assertEqual(values["overall"]["psnr"], 14)
        with self.assertRaises(ValueError):
            aggregate(rows + [rows[0]], cases, "refined")

    def test_timing_weights(self):
        cases, weights = selection(ROOT / "splits")
        self.assertEqual(cases["mipnerf360/stump"]["target_index"], 14)
        self.assertEqual(sum(cases[f]["target_index"] > 0 for f, n in weights), 44)
        self.assertEqual(len(weights), 105)
        self.assertEqual(sum(weights.values()), 1)
        a, b = list(weights)[:2]
        rows = {a: [dict(total=2, outputs=4, peak_bytes=2**30)],
                b: [dict(total=6, outputs=4, peak_bytes=2**31)]}
        result = summarize(rows, weights)
        self.assertAlmostEqual(result["fps"], 1.0)
        self.assertEqual(result["peak_gib"], 2)
        self.assertFalse(result["complete"])

    def test_exclude_compilation_and_extend_variable_timings(self):
        from nanorelive.timing import repeat

        def step(total=1.0, graphs=0, captures=0):
            return dict(total=total, graphs=graphs, captures=captures)

        trials = iter([step(graphs=1), step(), step(captures=1), step(), step(),
                       step(captures=1), step(), step(1.2), step(), step(), step()])
        with patch("nanorelive.timing.counters", return_value=(1, 2, 0)):
            samples, warm, excluded = repeat(trials.__next__, True, True)
        self.assertEqual((len(warm), len(samples), len(excluded)), (5, 5, 1))
        self.assertFalse(any(s["graphs"] or s["captures"] for s in samples))

    def test_geometry_scale_invariance(self):
        from mapanything.utils.geometry import depthmap_to_camera_frame

        pose = torch.eye(4).repeat(3, 1, 1)
        pose[:, :2, 3] = torch.tensor([[0, 0], [0.2, 0.07], [0.4, 0.28]])
        k = torch.tensor([[25.0, 0, 12], [0, 25, 8], [0, 0, 1]]).repeat(3, 1, 1)
        depth = torch.full((3, 16, 24), 2.0)
        local, _ = depthmap_to_camera_frame(depth, k)
        points = local + pose[:, None, None, :3, 3]
        source = dict(depth=depth, k=k, pose=pose)
        pred = dict(depth=depth * 3, k=k, pose=pose.clone(), points=points * 3)
        pred["pose"][:, :3, 3] *= 3
        scores = geometry_scores(source, pred, "cpu")
        self.assertLess(scores["pointmaps_abs_rel"], 1e-5)
        self.assertLess(scores["z_depth_abs_rel"], 1e-5)
        self.assertGreater(scores["pose_auc_5"], 99.9)
        self.assertLess(scores["pose_ate_rmse"], 1e-5)
        single = geometry_scores({k: v[:1] for k, v in source.items()}, {k: v[:1] for k, v in pred.items()}, "cpu")
        self.assertIsNone(single["pose_auc_5"])


if __name__ == "__main__":
    unittest.main()
