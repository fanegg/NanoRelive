# Training NanoRelive

Start with [one update](#check-one-update) to check your setup. For the paper’s training recipe, go to [joint training](#joint-training). To rank saved models, see [checkpoint selection](#select-a-checkpoint).

Run the commands from the repository root in the [CUDA environment](../README.md#install). Install `python -m pip install '.[demo,train]'` and download the [tiny autoencoder](../README.md#get-weights). Each microbatch contains one calibrated scene.

## Check one update

Download both [NanoRelive weight files and the manifest](../README.md#get-weights). This check uses a synthetic scene. If you already created `outputs/toy` in the README, skip the first command.

```bash
python examples/prepare_toy.py outputs/toy
python -m nanorelive.train --smoke --task single --family mvs_synth/short \
  --data outputs/toy --split outputs/toy/toy.tsv --weights weights \
  --output outputs/smoke
```

The check renders nine frames and computes the image and geometry losses. It updates **only the refiner’s output head**. A successful run saves `outputs/smoke/last.pt`.

LPIPS and DISTS download the torchvision VGG16 ImageNet weights on first use. To cache them before an offline run, use

```bash
python -c "from nanorelive.losses import Perceptual; Perceptual('cpu')"
```

Full joint training also needs memory for gradients, optimizer states and activations across the scene builder and refiner.

## Resume and export

`--steps` counts completed updates, including those restored from a checkpoint. Resume the one-update check, run one more update and export the weights. Then render the two-cat clip with the exported model.

```bash
python -m nanorelive.train --smoke --task single --family mvs_synth/short \
  --data outputs/toy --split outputs/toy/toy.tsv --weights weights \
  --output outputs/smoke --resume outputs/smoke/last.pt --steps 2 \
  --export outputs/export
python -m nanorelive.weights outputs/export
python -m nanorelive.demo examples/two-cats.mp4 --weights outputs/export --tae weights/taew2_1.pth --output outputs/replay.mp4
```

Training saves `last.pt` at the final update and every 1,000 steps by default. Change the interval with `--save-every`. A snapshot holds trainable parameters, Adam states, per-rank PyTorch, NumPy and Python random states and the completed step. To resume, use the same initialization files, data, recipe, split, seed, batch size, process count and task settings. For `--smoke`, the snapshot stores the updated head, so keep the original weights for the frozen layers.

The exporter writes two FP32 safetensors files and a SHA-256 manifest into a new directory. You can export an existing checkpoint by resuming at its completed step with `--export`. The tiny autoencoder stays separate.

## Joint training

[Prepare the training datasets](data.md). For joint training from the two upstream checkpoints, initialize the scene builder from [LoopViM Stage 4 Conv](https://huggingface.co/Inception3D/LoopViM/tree/main/loopvim-stage4-conv-final) and the refiner from [InSpatio-World 1.5](https://huggingface.co/inspatio/world-1.5). Keep the original weight filenames.

```bash
hf download Inception3D/LoopViM loopvim-stage4-conv-final/model.safetensors --local-dir weights
hf download inspatio/world-1.5 --include '*InSpatio-World-1.5-1.3B.safetensors' --local-dir weights
```

Set `INSPATIO` to the downloaded InSpatio safetensors file. For example, on a single node with eight high-memory GPUs, run

```bash
INSPATIO=$(find weights -name InSpatio-World-1.5-1.3B.safetensors -print -quit)
torchrun --standalone --nproc-per-node=8 -m nanorelive.train \
  --loopvim weights/loopvim-stage4-conv-final/model.safetensors --inspatio "$INSPATIO" \
  --data data --split splits/train.tsv --output outputs/joint --steps 12000 \
  --export outputs/joint-weights
```

We trained on 16 NVIDIA H100 GPUs. The [training recipe](../training-recipe.json) uses a global batch of 32 scenes. Each GPU runs one process and holds the full model and optimizer.

| Setup | GPUs | Microbatches per GPU per update | Global batch |
|---|---:|---:|---:|
| Example above | 8 | 4 | 32 |
| Paper | 16 | 2 | 32 |

For two eight-GPU nodes, use your distributed launcher’s rendezvous settings and a shared output directory. Reserve space for two checkpoints while the trainer replaces `last.pt`.

To fine-tune the NanoRelive checkpoint, replace both upstream arguments with `--weights weights`. Omitting all three loads the pinned NanoRelive revision through Hugging Face. Fine-tuning starts a new optimizer and schedule. For a smaller run, set `--steps`, `--batch`, `--task` or `--family`. A selected family requires a task, and the global batch must be divisible by the number of processes.

## Training details

- **Model.** Train the scene builder (including its image encoder) and the full refiner with all 30 scene token attention branches. Keep the scene builder at 24 iterations, the video autoencoder frozen and the text embedding fixed.
- **Initialization.** Load the InSpatio weights through BF16 before converting them to FP32. The package includes the random generator state used to initialize the scene token projection. Each branch shares the pretrained query projection, copies the key, value and key normalization parameters into its own tensors, and starts with a zero output projection.
- **Sampling.** The default seed (`20261031`) selects the paper’s sequence of scene, window and diffusion seeds. Each sample has a global index, so a resumed run picks up the same sequence. Use a different seed for a new draw order.
- **Optimizer.** The paper uses Adam with zero weight decay. Both the training run and this implementation use PyTorch `AdamW` with `weight_decay=0`, which gives the same update rule. Use FP32 parameters, BF16 autocast for the refiner and FP16 for the video autoencoder. Average gradients across ranks and clip the joint norm to 1.
- **Learning rates.** Warm up linearly for 600 updates. The peak rate is `1e-7` for the image encoder and `1e-6` for the rest of the scene builder and the full refiner. Cosine decay reaches 10% of each peak at update 12,000.
- **Losses.** The image objective is LPIPS-VGG + DISTS + 0.05 × RGB L1 + 0.5 × L1 after 16 × 16 average pooling. Each displayed frame has equal weight within a sample. Add the normalized LoopViM pointmap, depth, ray and camera losses once per sample. The renderer passes depth gradients to the scene builder. Camera fits and reference assignments are fixed during backpropagation.
- **History.** Each continuation uses the preceding generated latents. Detach generated and codec histories at block boundaries. The published checkpoint contains the raw parameters at update 12,000, selected for the lowest [LPIPS-VGG score on the validation set](data.md#checkpoint-selection).

## Select a checkpoint

Joint runs of at least 250 updates from the upstream models export the initialization and every 250th update under `outputs/joint/candidates`. We scored the initialization and every 1,000th update. The pattern below selects those 13 candidates from a 12,000-update run. To keep only those snapshots, set `--export-every 1000` when training. Allow about 91 GB for 13 candidates or 344 GB for all 49. Use the rolling `last.pt` to resume training.

With the [validation data](data.md#checkpoint-selection) prepared, run the following command on a BF16-capable NVIDIA GPU. Each candidate must have a distinct update number in its `weights.json`.

```bash
python -m nanorelive.select --data data --weights outputs/joint/candidates/*000 \
  --tae weights/taew2_1.pth --output outputs/selection
```

The scorer reads each candidate in turn. It writes one JSONL file of per-frame scores per update and a `ranking.json` ordered by increasing LPIPS-VGG. The full run covers 538 scenes, 1,043 requests and 19,103 scored frames per candidate. For each scene, average the request means, then average the 538 scene scores. An exact tie favors the earlier update.

For a quick check with the NanoRelive weights and one prepared scene, run

```bash
python -m nanorelive.select --data data --weights weights \
  --family arkitscenes/Training/41048068 --output outputs/selection-check
```

Use `outputs/selection-check/ranking.json` to check that scoring ran successfully. To compare updates, export your own candidates and run them on the full validation set.
