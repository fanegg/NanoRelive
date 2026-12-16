# Preparing training data

To [replay a video](../README.md#replay-a-video), skip dataset preparation. To test the training sampler on CPU, try the [small example](../README.md#train-and-evaluate).

For training, follow [LoopViM][loopvim] to download and convert the datasets. NanoRelive uses those scene layouts and adds its own splits, camera transforms and rules for pairing source views with targets. If you already have converted scenes, [check the directory layout](#check-the-prepared-scenes).

| Goal | Data | Split file |
|---|---|---|
| Train the model | 20,604 training scenes from 15 datasets | [train.tsv](../splits/train.tsv) |
| [Select a checkpoint](training.md#select-a-checkpoint) | 538 validation scenes (505 static scenes and 33 videos) | [selection.jsonl](../splits/selection.jsonl) |
| [Evaluate the model](evaluation.md) | 99 held-out scenes from 17 datasets, including Mip-NeRF 360 and DyCheck | [benchmark.jsonl](../splits/benchmark.jsonl) |

## Prepare the datasets

Use [LoopViM's WAI guide][wai] or [CUT3R/STream3R guide][cut3r] for the datasets below. The links point to the LoopViM revision pinned in [pyproject.toml](../pyproject.toml). Follow the original dataset providers' access and usage terms. Keep the raw data available if the converted scenes refer to it through symbolic links.

In the LoopViM environment, inspect a conversion plan before downloading or converting data. For example, these commands show one dataset from each route.

```bash
python -m dvlt.scripts.prepare_dataset plan --dataset dl3dv_wai
python -m dvlt.scripts.prepare_dataset plan --dataset co3d_stream3r
```

The last column gives **relative sampling weights within a task**. Both static tasks use the same distribution over the 11 static datasets. The video task samples from the four dynamic datasets. Normalize each group separately.

| Dataset | LoopViM dataset ID | Task | Weight |
|---|---|---|---:|
| BlendedMVS | `blendedmvs_wai` | Static | 4 |
| DL3DV-10K | `dl3dv_wai` | Static | 22 |
| MVS-Synth | `mvs_synth_wai` | Static | 2 |
| ScanNet++ v2 | `scannetpp_wai` | Static | 8 |
| UnrealStereo4K | `unrealstereo4k_wai` | Static | 1 |
| ARKitScenes | `arkitscenes_stream3r` | Static | 5 |
| CO3Dv2 | `co3d_stream3r` | Static | 7 |
| Hypersim | `hypersim_stream3r` | Static | 7 |
| MapFree | `mapfree_stream3r` | Static | 3 |
| ScanNet v2 | `scannet_stream3r` | Static | 10 |
| WildRGB-D | `wildrgbd_stream3r` | Static | 6 |
| Dynamic Replica | `dynamicreplica_wai` | Video | 10 |
| Parallel Domain 4D | `paralleldomain4d_wai` | Video | 7 |
| Spring | `spring_wai` | Video | 1 |
| Virtual KITTI 2 | `vkitti_stream3r` | Video | 2 |

## Check the prepared scenes

Pass one dataset root to `--data`. The following directories sit directly under it. A directory can be a symbolic link to an existing conversion.

| Reader | Subdirectories |
|---|---|
| WAI | `blendedmvs`, `dl3dv`, `mvs_synth`, `scannetppv2`, `unrealstereo4k`, `dynamicreplica`, `paralleldomain4d`, `spring` |
| CUT3R/STream3R | `arkitscenes_processed`, `co3d_processed`, `hypersim_processed`, `processed_mapfree`, `processed_scannet`, `wildrgbd_processed`, `processed_vkitti` |

For example, the WAI loader opens `dl3dv/<sequence>/scene_meta.json`. The native Virtual KITTI 2 reader opens paired camera directories under `processed_vkitti/<scene>/<condition>`. Preserve the full native directory structure because some upstream readers discover sequences by split and sorted directory order.

Each row in [train.tsv](../splits/train.tsv) and [dev.tsv](../splits/dev.tsv) contains a physical scene ID, ordered sequence keys, a zero-based fallback sequence index and a sampling variant. The native reader looks up both sets in its training catalog. NanoRelive assigns each scene to a split using these files.

### Checkpoint selection

We use the validation set (called the development set in the paper) to choose which checkpoint to release. [selection.jsonl](../splits/selection.jsonl) lists all 1,043 validation examples across 538 scenes. [dev.tsv](../splits/dev.tsv) lists the 530 scenes that use the training dataset readers. The other eight are observed-view reconstruction cases with matching source and target frames, seven from SAIL-VOS 3D and one from OmniWorld. We use these eight only for checkpoint selection.

Each line in `selection.jsonl` specifies the scene ID (`family`), task, noise seed and ordered source and target frame IDs. We evaluate each of the 505 static scenes twice, once with one input view and once with four. We evaluate each of the 33 videos once.

1. For a single target, hold its camera fixed for nine frames and score the last frame. For a sequence, score all 21 frames.
2. Average LPIPS-VGG over the target frames in each example. For each static scene, average the one-view and four-view scores. Then average the 538 scene scores so every scene has equal weight.
3. Pick the checkpoint with the lowest mean. We evaluated every 1,000 updates and selected update 12,000.

For the eight additional scenes, follow the [WAI instructions][wai] for SAIL-VOS 3D and the [native conversion guide][cut3r] for OmniWorld-Game. Use `data/sailvos3d/<scene>/scene_meta.json` and `data/OmniWorld/extracted/<UID>/` with `split_info.json`, `camera/`, `color/` and `depth/`. The SAIL-VOS 3D reader filters depth above the 95th percentile before resizing. OmniWorld uses the native split IDs and camera files. You only need these two datasets for full [checkpoint selection](training.md#select-a-checkpoint).

The training, validation and [benchmark](../splits/benchmark.jsonl) splits have disjoint scene IDs. This check covers NanoRelive’s splits. Upstream pretraining data may overlap.

### Sample a training scene

Verify the split IDs without reading any images. Then test one sample of each task on your converted data.

```bash
python -m nanorelive.benchmark
python -m nanorelive.sampling --data data --update 0
python -m nanorelive.sampling --data data --update 1
python -m nanorelive.sampling --data data --update 2
```

For a subset, pass `--split` with the same TSV header and only the rows you have converted. Select a task and optionally a specific scene with `--task` and `--family`. Use `--fixed` for the reference window in that row. A random draw tries up to eight windows from the same scene before using its fallback. A missing or unreadable scene produces an error.

Keep scene and frame IDs stable across conversion. Preserve camera IDs and capture times for synchronized sequences. Assign all views of a physical scene to the same split.

For WAI, keep each scene's `scene_meta.json`, OpenCV pinhole calibration, camera-to-world poses and referenced image files. Camera axes point right, down and forward. Use projective Z depth in the same units as camera translation. Preserve pairwise covisibility data where available. For CUT3R/STream3R, keep the dataset-specific directory structure expected by the LoopViM readers.

The following depth and mask fields matter when loading source views. Keep them during conversion. Apply the filters once, before the final crop and resize.

| Source | Depth handling |
|---|---|
| DL3DV-10K | Use MVSAnywhere depth with confidence above 0.25 and a positive MoGe2 mask. |
| ScanNet++ v2 | Use `rendered_depth` under the `scannetppv2` layout. |
| BlendedMVS and Spring | Apply the MoGe2 mask. Also exclude sky pixels for Spring. |
| MVS-Synth, UnrealStereo4K and Parallel Domain 4D | Replace nonfinite depth with zero, then discard values above the per-frame 95th percentile. |

Across all sources, keep only finite positive depths. A training sample needs valid source geometry for normalization.

## Build NanoRelive training samples

The [training recipe](../training-recipe.json) cycles through **video → four views → single image → four views → video**, one task per global update. Within the selected task, sample a dataset using the table above, then sample a training scene from that dataset. The default 12,000-update schedule uses the bundled seed table to reproduce the training draws. Changing `--seed` starts a different sequence.

### Pair the observations and targets

- **Four views.** Choose target views in a static scene and hold them out. Sample four distinct source views from the remaining frames. Use bidirectional covisibility when available and camera-pose proximity otherwise.
- **Single image.** Start from the same static selection. Keep the first source with valid geometry supervision, express the cameras in its coordinate system and pass one RGB image to the model.
- **Video.** Choose two cameras that observe the scene at matching capture times. Intersect their timestamps and take 21 consecutive entries from the ordered intersection. Use one camera for the source video and the other for the synchronized targets.

### Transform images and cameras together

1. Center-crop RGB to the output aspect ratio and resize to 832 × 480 pixels (width × height) with antialiased bicubic interpolation. Subtract the crop offset from the principal point, then scale the first two rows of the intrinsic matrix by the horizontal and vertical resize factors.
2. Resize source RGB to 490 × 280 for the scene builder and rescale its intrinsics again. Crop source depth with the same window and resize it to 490 × 280 with nearest-neighbor sampling. Keep target RGB at 832 × 480.
3. Compute the scene transform and scale from source cameras and valid source geometry. Apply that transform to both camera sets. Keep target RGB separate from model inputs for supervision.

### Schedule target frames

A continuous sample uses 21 captured targets. For static scenes without a suitable continuous trajectory, choose one held-out target and repeat it for the nine-frame opening block.

For eligible continuous static samples, every fourth five-update cycle uses a 93-frame revisit. The following zero-based indices refer to the original 21 captured targets.

```python
schedule = list(range(21)) + [20] * 31 + list(range(19, -1, -1)) + [0] * 21
```

The path moves forward, holds, returns and holds again. It reuses the captured frames and their camera poses. Keep the same source views throughout. Process the first nine outputs as the opening block and the remaining outputs in blocks of twelve.

[loopvim]: https://github.com/Inception3D/LoopViM/blob/fba4b482e07d1664b9be6bc9a0feb88259947fc4/docs/data.md
[wai]: https://github.com/Inception3D/LoopViM/blob/fba4b482e07d1664b9be6bc9a0feb88259947fc4/docs/data/wai.md
[cut3r]: https://github.com/Inception3D/LoopViM/blob/fba4b482e07d1664b9be6bc9a0feb88259947fc4/docs/data/cut3r.md
