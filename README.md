<h1 align="center"><img src="docs/media/flower.svg" height="40" width="40" align="absmiddle" alt="">&nbsp;<a href="https://fanegg.github.io/nanorelive-page/">NanoRelive: Interactive Video Replay in Real Time</a></h1>

<p align="center">
  <a href="https://fanegg.github.io/nanorelive-page/"><img src="docs/media/project.svg" height="20" alt="Project page"></a>&nbsp;
  <a href="https://fanegg.github.io/nanorelive-page/NanoRelive.pdf"><img src="docs/media/paper.svg" height="20" alt="Paper PDF"></a>&nbsp;
  <a href="https://huggingface.co/faneggg/NanoRelive"><img src="docs/media/model-weights.svg" height="20" alt="Model weights on Hugging Face"></a>&nbsp;
  <a href="https://fanegg.github.io/nanorelive-page/play"><img src="docs/media/live-demo.svg" height="20" alt="Live demo"></a>&nbsp;
  <a href="#replay-a-video"><img src="docs/media/demo.svg" height="20" alt="Offline demo"></a>&nbsp;
  <a href="#license"><img src="docs/media/license.svg" height="20" alt="Code license: Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://fanegg.github.io/">Yue&nbsp;Chen</a>,
  <a href="https://rover-xingyu.github.io/">Xingyu&nbsp;Chen</a>,
  <a href="https://www.yukaicheng.cn/">Kaicheng&nbsp;Yu</a>,
  <a href="https://virtualhumans.mpi-inf.mpg.de/">Gerard&nbsp;Pons-Moll</a>,
  <a href="https://xiuyuliang.cn/">Yuliang&nbsp;Xiu</a>
</p>

<p align="center">
  <a href="https://x.com/faneggchen"><img src="docs/media/x.svg" height="20" alt="Yue Chen on X"></a>&nbsp;
  <a href="https://bsky.app/profile/fanegg.bsky.social"><img src="docs/media/bluesky.svg" height="20" alt="Yue Chen on Bluesky"></a>
</p>

**Move the camera after filming.** Replay a video from a new viewpoint, freeze the action while the camera moves, or edit objects in 3D. [Try it in your browser](https://fanegg.github.io/nanorelive-page/play).

<p align="center">
  <a href="examples/two-cats-replay.mp4?raw=true"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/two-cats.jpg"><img src="docs/media/two-cats.webp" width="100%" alt="Two cats in the grass, with the original recording on the left and a generated camera sweep on the right"></picture></a>
  <br>
  <a href="examples/two-cats.mp4?raw=true">Original (left)</a> &nbsp;·&nbsp; <a href="examples/two-cats-replay.mp4?raw=true">Replay (right)</a> &nbsp;·&nbsp; <a href="#replay-a-video">Run locally</a>
</p>

## Guide

[Examples](#examples) · [How it works](#how-it-works) · [Installation](#install) · [Quick start](#quick-start) · [Training](#train-and-evaluate) · [Evaluation](#performance-and-limitations) · [Citation](#citation)

## Examples

| Camera control | Camera and time | Object editing |
| :---: | :---: | :---: |
| <a href="docs/media/camera.mp4?raw=true"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/camera.jpg"><img src="docs/media/camera.webp" width="360" alt="The camera circles two dancers on stage"></picture></a> | <a href="docs/media/time.mp4?raw=true"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/time.jpg"><img src="docs/media/time.webp" width="360" alt="A cat freezes mid-jump as the camera moves around it"></picture></a> | <a href="docs/media/edit.mp4?raw=true"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/edit.jpg"><img src="docs/media/edit.webp" width="360" alt="The two halves of a newspaper move apart"></picture></a> |
| [Circle the dancers](docs/media/camera.mp4?raw=true) | [Freeze the jump](docs/media/time.mp4?raw=true) | [Split the newspaper](docs/media/edit.mp4?raw=true) |

## How it works

NanoRelive processes a video once to build an editable 4D Gaussian scene and a set of compact scene tokens. You can then change the viewpoint and playback time independently.

**Camera control**

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center">Original camera path</th>
      <th width="50%" align="center">New camera path</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2" align="center"><a href="docs/media/skater.mp4?raw=true"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/skater.jpg"><img src="docs/media/skater.webp" width="100%" alt="The skater seen from the original and new camera paths"></picture></a></td>
    </tr>
  </tbody>
</table>

**View refinement**

<table width="100%">
  <thead>
    <tr>
      <th width="33.333%" align="center">Input video</th>
      <th width="33.333%" align="center">Gaussian render</th>
      <th width="33.333%" align="center">Refined view</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="3" align="center"><a href="docs/media/ginkgo.mp4?raw=true"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/ginkgo.jpg"><img src="docs/media/ginkgo.webp" width="100%" alt="The same street corner in the input video, Gaussian render and refined view"></picture></a></td>
    </tr>
  </tbody>
</table>

## Install

Video replay requires an NVIDIA GPU with BF16 support. The commands below use Linux, Python 3.11 and CUDA 12.4. Install Git, `curl`, a C++ compiler and the CUDA toolkit with `nvcc`.

```bash
git clone https://github.com/fanegg/NanoRelive.git
cd NanoRelive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install '.[demo]'
```

The first run may take a few minutes to compile the gsplat CUDA extension. For geometry alone, see [CPU reconstruction](docs/replay.md#cpu-reconstruction).

## Quick start

### Get weights

Download the [scene builder and full video refiner](https://huggingface.co/faneggg/NanoRelive) (7.01 GB) and the [Wan 2.1 tiny autoencoder](https://github.com/madebyollin/taehv) (23 MB).

```bash
hf download faneggg/NanoRelive scene_builder.safetensors generator.safetensors weights.json --revision f2aee87e6356ab42a7d8a8385f88243c5e6408af --local-dir weights
curl -fL https://raw.githubusercontent.com/madebyollin/taehv/1a88a7dcafa06f46866661c0d687654aafa5521b/taew2_1.pth -o weights/taew2_1.pth
```

### Replay a video

Try the four-second clip included in this repository. The virtual camera sweeps around the two cats.

```bash
python -m nanorelive.demo examples/two-cats.mp4 --weights weights --output replay.mp4
```

Open `replay.mp4` to watch the result.

### Use your own video

```bash
python -m nanorelive.demo your_video.mp4 --weights weights --output your_replay.mp4
```

Start with a short SDR clip and choose a new output filename. The demo writes a silent 832 × 480 video with the source frame timestamps. Longer clips use more GPU memory.

### Interactive viewer

```bash
python -m nanorelive.viewer --weights weights
```

Open the printed address in a WebGPU browser. Choose **Two cats**, **Cup** or **Open file**. Drag to look around and press Space to pause. Once the refined view appears, hold **G** for the Gaussian preview or click **Same frame** to compare both views side by side. See the [viewer guide](docs/replay.md#interactive-viewer) for recording, object edits and MP4 export.

### Reconstruct a scene

You can also reconstruct a scene on the CPU using only the [scene builder](docs/replay.md#cpu-reconstruction). This command estimates depth, 3D points and camera poses from frames 0 and 24 of the two-cat clip and saves them in `scene.safetensors`.

```bash
nanorelive-scene examples/two-cats.mp4 --frames 0,24 --weights weights --output scene.safetensors
```

See the [replay guide](docs/replay.md) for the camera path, output fields, Hugging Face cache and weight checks.

## Train and evaluate

We jointly fine-tuned the scene builder and refiner on **16 NVIDIA H100 GPUs** for 12,000 updates with a global batch of 32 scenes.

Install the extra dependencies with `python -m pip install '.[demo,train,eval]'`.

- **[Prepare data](docs/data.md).** Follow [LoopViM](https://github.com/Inception3D/LoopViM/blob/fba4b482e07d1664b9be6bc9a0feb88259947fc4/docs/data.md) for dataset conversion, then apply NanoRelive’s splits, camera transforms and sampling rules.
- **[Train](docs/training.md).** Test [one GPU update](docs/training.md#check-one-update) before [joint training](docs/training.md#joint-training). [Select a checkpoint](docs/training.md#select-a-checkpoint) using the validation set.
- **[Evaluate](docs/evaluation.md).** Measure geometry, Gaussian renders and refined views on 99 scenes. Use [compiled inference](docs/evaluation.md#compiled-inference) to reproduce the paper’s timing setup.

<details>
<summary>Check the splits and sample a toy scene on CPU</summary>

```bash
python -m nanorelive.benchmark
python examples/prepare_toy.py outputs/toy
python -m nanorelive.sampling --data outputs/toy --split outputs/toy/toy.tsv --task single --family mvs_synth/short
```

Run `python -m unittest discover -s tests -v` for the CPU tests.

</details>

### Fine-tune NanoRelive

In the [joint training command](docs/training.md#joint-training), replace `--loopvim <path> --inspatio <path>` with `--weights weights` to start from the released checkpoint. This starts a new optimizer and learning rate schedule.

## Performance and limitations

We measured throughput on a single NVIDIA H100 across 33 scenes, weighting static and dynamic tasks equally ([Figure 6](https://fanegg.github.io/nanorelive-page/NanoRelive.pdf#page=6)).

| Measurement | What the timer includes | FPS |
|---|---|---:|
| Rendering | New views from a prepared scene, including decoding and transfer to the CPU | **43.29** |
| End to end | Scene preparation plus rendering | **15.43** |

Time to first view averaged **0.91 s**. Peak allocated GPU memory was **15.6 GiB**. [Timing](docs/evaluation.md#timing) excludes model loading and video I/O.

### View quality

On [99 scenes from 17 datasets](docs/evaluation.md), NanoRelive achieved the following scores for novel-view synthesis.

| PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ |
|---:|---:|---:|---:|
| 17.85 dB | 0.489 | 0.436 | 0.139 |

Large camera moves can reveal unseen surfaces. The refiner may fill these regions incorrectly or bring back parts of a removed object. [See examples in Figure 29](https://fanegg.github.io/nanorelive-page/NanoRelive.pdf#page=22).

## Citation

```bibtex
@article{chen2026nanorelive,
  title={{NanoRelive}: Interactive Video Replay in Real Time},
  author={Chen, Yue and Chen, Xingyu and Yu, Kaicheng and
          Pons-Moll, Gerard and Xiu, Yuliang},
  journal={arXiv preprint},
  url={https://fanegg.github.io/nanorelive-page/NanoRelive.pdf},
  year={2026}
}
```

## License

The original NanoRelive code is available under [Apache 2.0](LICENSE). See the [model licenses](https://huggingface.co/faneggg/NanoRelive/blob/main/LICENSE) and [third-party notices](THIRD_PARTY_LICENSES.md) for weights, dependencies, datasets and example media. The code license excludes the paper and website.

## Acknowledgments

NanoRelive builds on [LoopViM](https://github.com/Inception3D/LoopViM), [MapAnything](https://github.com/facebookresearch/map-anything), [SHARP](https://github.com/apple-aiml-research/ml-sharp), [gsplat](https://github.com/nerfstudio-project/gsplat), [InSpatio-World 1.5](https://github.com/inspatio/inspatio-world-v1.5), [Wan](https://github.com/Wan-Video/Wan2.1) and [TAEHV](https://github.com/madebyollin/taehv) ([MIT](LICENSES/TAEHV.txt)).
