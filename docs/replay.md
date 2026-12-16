# Replay and scene reconstruction

[Run the two-cat demo](../README.md#replay-a-video) to render a video on a GPU, or [reconstruct a scene on CPU](#cpu-reconstruction) to inspect depth, cameras and scene tokens.

## Replay settings

- **Camera path.** The virtual camera sweeps 12° to either side of the estimated source camera and aims at the median scene depth.
- **Output.** The demo takes a center crop and writes silent 832 × 480 H.264 video. It keeps each decoded frame and its presentation timestamp relative to the start of the clip. Choose a new output path for each run.
- **Memory.** The demo processes the whole clip as one scene. Start with a short clip to limit GPU memory use.
- **Generation.** The first block produces nine frames. Each later block uses the previous generated latents to produce twelve more. The demo pads the last block by repeating the final input frame and discards the extra outputs. The default `--seed` is 42.

The demo uses eager PyTorch and PyAV. The package includes a fixed text embedding. For a custom camera path use `--trajectory path.npz`. Store one camera-to-world matrix (`pose`, N × 4 × 4) and one intrinsic matrix (`k`, N × 3 × 3, 832 × 480 pixels) per input frame, both in the reconstructed scene coordinates. The optional `window` gives the start and end times in seconds, excluding the end.

For a moving foreground, include a boolean `dynamic` mask of shape N × 280 × 490. The renderer combines the static points from all frames with the current frame’s moving points. To translate an object, include a boolean `edit` mask of the same shape and per-frame world translations (`offset`, N × 3). Without masks the renderer uses the current source frame.

## Interactive viewer

Install the [demo dependencies](../README.md#install), [get the weights](../README.md#get-weights) and run `python -m nanorelive.viewer --weights weights` from the repository root. Open the printed address in a browser with WebGPU enabled. The viewer keeps the model on the GPU and serves one scene at a time on the local machine.

1. Choose **Two cats** for a video or **Cup** to edit a segmented object. For your own photo or video, choose **Open file**, adjust the crop and click **Build scene**. For video you can also set a start time and choose 9 or 21 frames at 12 FPS.
2. Drag to look around. Move with W, A, S and D, change height with Q and E, or turn with the arrow keys. Press Space to pause and scrub the timeline. **Hold camera** lets the scene advance with a fixed base viewpoint.
3. In **Cup**, Shift-drag the object or use the position and rotation sliders. **Reset** clears your changes.
4. Use **Record** to capture your controls. **Refine** generates frames from the recorded motion or the current view. With **Refine after moving** enabled, the model runs when you stop moving. Choose **Save MP4** to export the result.

Once a refined frame appears, hold **G** or press and hold **Hold GS** to see the Gaussian preview. Release to return to your previous view. **Compare** splits the moving view. **Same frame** freezes both full images at the same time and camera pose. Press Esc or click **Close** to return.

WebGPU draws the Gaussian preview locally. The model generates the refined frames in blocks. Browser refresh rate, playback rate and model throughput measure different things.

## Check the downloaded weights

To verify a download once on CPU, run the command below. It checks the two model files against `weights.json` and the tiny autoencoder against its published SHA-256. Omit `--tae` to check just the two model files.

```bash
python -m nanorelive.weights weights --tae weights/taew2_1.pth
```

To load NanoRelive through the Hugging Face cache, omit `--weights` from the demo command. Download the [tiny autoencoder](../README.md#get-weights) separately and keep it at `weights/taew2_1.pth` or specify its path with `--tae`.

## CPU reconstruction

If you only need geometry, clone the repository and run `python -m pip install .` from its root in a Python 3.11 environment. If you already installed the demo, you can use the same environment.

The scene builder and manifest total 468 MB. Skip the download if you already have both files.

```bash
hf download faneggg/NanoRelive scene_builder.safetensors weights.json --revision f2aee87e6356ab42a7d8a8385f88243c5e6408af --local-dir weights
nanorelive-scene examples/two-cats.mp4 --frames 0,24 --weights weights --output scene.safetensors
```

Frame indices start at zero, so `0,24` selects the first and 25th frames. List indices in increasing order. For a single image from the clip, use `--frames 0`.

The encoder takes a centered 832 × 480 crop, resizes it to 490 × 280 and processes all selected frames jointly with 24 recurrent steps. The default is FP32 on CPU.

### Output fields

| Output | Meaning |
|---|---|
| `frame_indices`, `rgb` | Selected source indices and normalized RGB in [N, 3, 280, 490] |
| `depth`, `depth_conf` | Predicted depth in scene units and confidence |
| `camera_to_world`, `intrinsics` | Camera poses and pixel intrinsics at 490 × 280 |
| `world_points`, `rays` | Points derived from predicted rays and depth, plus ray directions and origins |
| `scene_tokens` | Compact scene tokens shared across all N inputs, stored as `[N, 64, 768]` |

Inspect the saved frame indices and token shape in Python.

```python
from safetensors.torch import load_file

scene = load_file("scene.safetensors")
print(scene["frame_indices"], scene["scene_tokens"].shape)
```

The output contains the selected RGB frames. Apply the same sharing permissions as for the original footage.
