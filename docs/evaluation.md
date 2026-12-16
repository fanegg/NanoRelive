# Evaluating NanoRelive

Start by [scoring one scene](#predict-score-and-summarize) to check your setup. For the paper’s quality results, run all 99 scenes. For throughput and memory, use the [33-scene timing subset](#timing).

The [benchmark](../splits/benchmark.jsonl) fixes source order, held-out targets, camera paths, generation mode and seeds for 99 scenes from 17 datasets. For each static scene the 1-, 4- and 8-view inputs use the first 1, 4 and 8 views of the same 16-view list.

| Scenes | Source views | Targets per input group | History | Scored targets |
|---|---|---|---|---:|
| 25 static | 1, 4, 8, 16 | 3 | Independent | 300 |
| 10 static | 1, 4, 8, 16 | 21 | Independent | 840 |
| 36 static | 1, 4, 8, 16 | 21 | Sequential | 3,024 |
| 28 dynamic | 21 | 21 | Sequential | 588 |

- **Independent.** Hold each target camera fixed for nine frames and score frame nine. Reset generation history, codec state and noise for each new target. The ten scenes with 21 independent targets are the nine Mip-NeRF 360 scenes and the CO3D wineglass sequence.
- **Sequential.** Score all 21 frames. The first block produces nine frames and the next produces twelve with the previous block’s history. Dynamic inputs and targets come from different cameras at matching capture times.

## Prepare the inputs

Install `python -m pip install '.[eval]'` in the [CUDA environment](../README.md#install). Use the same model and tiny autoencoder as [offline replay](../README.md#get-weights). Follow the [data guide](data.md) for the 15 in-domain datasets. Place the two additional datasets under the same `--data` root.

- **[Mip-NeRF 360](https://jonbarron.info/mipnerf360/)** uses `mipnerf360/<scene>/sparse/0/{cameras,images,points3D}.bin` and the undistorted images in `images_2` or `images_4` as named in the manifest. Include the two extra scenes. Project the sparse COLMAP observations tracked in each source photo, retaining the nearest positive Z at each occupied pixel.
- **[DyCheck](https://github.com/KAIR-BAIR/dycheck)** uses the processed iPhone sequences under `dycheck/<scene>`. Keep `camera/<frame>.json`, `rgb/2x/<frame>.png` and `depth/2x/<frame>.npy`. The loader also accepts `rgb2x` and flat `depth` directories. Use undistorted RGBA, matching projective LiDAR depth and the original camera positions. Only source frames need depth. Zero alpha and invalid depths are excluded.

The image loader center-crops and resizes to 832 × 480. Benchmark inputs pass through RGB8 before the scene builder's 490 × 280 resize. Reference depth is sampled by nearest neighbor at each resolution. The scene builder sees RGB alone. Source geometry establishes the reference coordinate frame, and the ratio of predicted to reference mean source point norms sets translation scale. Target RGB is reserved for scoring.

## Predict, score and summarize

Check the split files on CPU. To check a specific local dataset, add `--data data --family mipnerf360/room --views 4`.

```bash
python -m nanorelive.benchmark
```

Start with four views of the Mip-NeRF 360 room. The first command saves geometry, raw Gaussian renders and refined frames. The second scores the saved predictions against the dataset references. The third combines the scores in `summary.json`. Only prediction requires the NanoRelive weights.

Prediction uses the [compiled generator](#compiled-inference) by default. To try a single scene without waiting for compilation, add `--eager` to `predict`.

```bash
python -m nanorelive.evaluate predict --data data --family mipnerf360/room --views 4 --weights weights --output outputs/bench
python -m nanorelive.evaluate score --data data --family mipnerf360/room --views 4 --output outputs/bench
python -m nanorelive.evaluate summarize --output outputs/bench
```

- **One video.** Replace `--family mipnerf360/room --views 4` with `--family dycheck/apple --views 21` in `predict` and `score`.
- **Full benchmark.** Replace the family and view arguments with `--all` in `predict` and `score`. Then run `summarize` on the same output directory.
- **Scoring on CPU.** Add `--device cpu` to `score`. LPIPS-VGG and DISTS use the torchvision VGG16 weights on the first run.

Prediction reuses files with matching case and model identifiers. Use a fresh output directory if you change the dataset conversion, weights or compiler settings.

Predictions are stored in `predictions/<family>/<views>.safetensors` and scores in `scores/<family>/<views>.json`. You can copy just the scores directory to another machine and run `summarize` with the same manifest. A subset produces `"complete": false`. Check for **312 groups, 99 scenes and 4,752 targets** before comparing a complete run with the paper.

## Metrics

- **Geometry.** Use the LoopViM and MapAnything geometry metrics at the source prediction grid. Normalize each reconstruction and reference independently in its first camera frame. Report pointmap and depth AbsRel, inlier fractions at 1.03, normalized camera trajectory error and pose AUC at 5 degrees. A single image has no relative pose measurement and contributes to the first four metrics only. Multiply AbsRel by 100 and trajectory error by 1,000 for the paper's display units.
- **Raw and refined RGB.** Score the entire target frame in FP32 with TF32 disabled. PSNR uses a unit data range and a mean squared error floor of `1e-12`. SSIM uses an 11 × 11 Gaussian window with sigma 1.5. LPIPS uses VGG. DISTS uses the authors’ implementation. Each score file includes the four metrics for every target frame.
- **Aggregation.** Average targets within each scene and source count, scenes within each dataset, then datasets within each domain. Give equal weight to static source counts, the two domains and the two scene types at their respective levels. `summary.json` includes the intermediate means and overall scores. A complete run also includes the paper’s composite scores. Partial runs average the available groups.

To reproduce the operation counts on CPU, run `python -m nanorelive.compute`. This uses the paper’s input shapes and counts model operations on meta tensors. The per-frame estimates cover the scene builder for raw renders and additionally the refiner and video codec for generated views. They exclude the Gaussian rasterizer.

## Timing

[Figure 6](https://fanegg.github.io/nanorelive-page/NanoRelive.pdf#page=6) uses [33 scenes](../splits/timing.tsv) and 105 input configurations on one H100. The paper gives static and dynamic tasks equal weight.

| Rate | Where timing starts | Where timing ends | FPS |
|---|---|---|---:|
| Rendering | After scene preparation | Decoded RGB frames reach the CPU | 43.29 |
| End to end | Before scene preparation | Decoded RGB frames reach the CPU | 15.43 |

Try one independent request in eager mode. This example uses the 15th camera in the target list (index 14).

```bash
python -m nanorelive.timing --stage refined --eager --data data --family mipnerf360/stump --views 1 --weights weights --output outputs/timing.json
```

To measure the paper’s rendering workload, [set up compilation](#compiled-inference) and run the complete timing subset.

```bash
python -m nanorelive.timing --stage refined --compile --all --data data \
  --weights weights --output outputs/timing-full.json
```

Use `--stage geometry` or `--stage raw` to time earlier stages. These stages run in eager mode. Keep the required modules resident and measure each stage separately.

The timer warms each input shape, then rebuilds the scene for three valid measurements. It records and excludes runs that compile new graphs or record CUDA graphs. If the longest run exceeds the shortest by more than 10%, it takes two more measurements. It reports the median duration, peak allocation across runs and time to the first RGB result on the CPU for image outputs.

Throughput is the reciprocal of weighted seconds per output. Geometry counts source views, raw rendering counts requested cameras and refined replay counts all nine or 21 generated frames. For an independent target, all nine frames count toward throughput and only the ninth counts toward image quality.

End-to-end timing starts with decoded inputs. It includes the source resize, depth and camera transforms, reconstruction, registration and Gaussian construction. Rendering starts after registration and layer construction. Both include the first block and end after decoded RGB frames reach the CPU and the blocks have been concatenated. For sequences, `steady_fps` measures delivery after the first block. The JSON file retains warmups, discarded samples, individual block delivery times and the run with median total time.

For the time breakdown in the appendix, use the four-view request for ARKitScenes scene 47670318. This prints the preparation, rendering and total times from the same run in seconds.

```python
import json
from pathlib import Path

report = json.loads(Path("outputs/timing-full.json").read_text())
case = next(r for r in report["measurements"]
            if r["family"] == "arkitscenes/Training/47670318" and r["views"] == 4)
run = case["samples"][case["median_run"]]
print(run["preparation"], run["rendering"], run["total"])
```

These rates exclude model loading, dataset I/O, MP4 export and scoring. The offline demo loads the model and reads and writes video on each invocation.

## Compiled inference

Prediction and refined timing use the paper’s compiler settings by default. The examples below specify `--compile` explicitly. This compiles the DiT with PyTorch Inductor, `mode="max-autotune"`, `dynamic=False` and `fullgraph=False`. Scene reconstruction, Gaussian rendering and the video codec remain outside the compiled model.

Use the Linux CUDA environment from [installation](../README.md#install). Check that `python -c "import triton"` succeeds. For PyTorch 2.5.1 on Linux x86-64, install `python -m pip install triton==3.1.0` if the CUDA package did not include it. The first compilation can take tens of minutes and uses additional GPU memory. The timing command waits for two consecutive warmups without compilation or CUDA graph recording for each shape.

```bash
python -m nanorelive.timing --stage refined --compile --data data \
  --family mipnerf360/stump --views 1 --weights weights --output outputs/compiled-time.json
python -m nanorelive.evaluate predict --compile --data data \
  --family mipnerf360/stump --views 1 --weights weights --output outputs/compiled
python -m nanorelive.evaluate score --data data \
  --family mipnerf360/stump --views 1 --output outputs/compiled
```

Keep eager and compiled predictions in separate directories. Score and summarize both with the same commands.
