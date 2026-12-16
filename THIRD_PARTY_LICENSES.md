# Third-party notices and scope

## Source code

- [LoopViM](https://github.com/Inception3D/LoopViM/tree/fba4b482e07d1664b9be6bc9a0feb88259947fc4) supplies the scene backbone, geometry utilities and dataset readers. The package pins the revision in [pyproject.toml](pyproject.toml). See the upstream [license](https://github.com/Inception3D/LoopViM/blob/fba4b482e07d1664b9be6bc9a0feb88259947fc4/LICENSE) and [third-party notices](https://github.com/Inception3D/LoopViM/blob/fba4b482e07d1664b9be6bc9a0feb88259947fc4/THIRD_PARTY_LICENSES.md) for component-specific terms.
- [render.py](nanorelive/render.py) adapts the metric Gaussian initializer and geometry filtering from [MapAnything](https://github.com/facebookresearch/map-anything), including its [SHARP](https://github.com/apple-aiml-research/ml-sharp)-derived utilities, for a per-frame video renderer. Copyright © 2026 NVIDIA CORPORATION & AFFILIATES, Meta Platforms, Inc. and affiliates, and © 2025 Apple Inc. The adapted source retains its [Apache 2.0](LICENSE) notices. Rasterization uses the separately installed [gsplat](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3).
- [generator.py](nanorelive/generator.py) adapts the causal transformer in [InSpatio-World 1.5](https://github.com/inspatio/inspatio-world-v1.5#license) and [Wan](https://github.com/Wan-Video/Wan2.1). Copyright 2024–2025 The Alibaba Wan Team Authors. The adaptation adds an independent scene-attention branch and a one-step replay interface. See [Apache 2.0](LICENSE).
- [codec.py](nanorelive/codec.py) adapts [TAEHV](https://github.com/madebyollin/taehv/tree/1a88a7dcafa06f46866661c0d687654aafa5521b) to maintain separate streaming histories. Copyright © 2025 Ollin Boer Bohan. See the [MIT license](LICENSES/TAEHV.txt).

## Weights, data and media

- **Scene builder.** We fine-tuned [LoopViM Stage 4 Conv](https://huggingface.co/Inception3D/LoopViM#license) from Inception3D for joint scene reconstruction and replay. The upstream checkpoint is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain attribution, indicate changes and observe the non-commercial restriction.
- **Refiner.** The full refiner builds on [InSpatio-World 1.5](https://huggingface.co/inspatio/world-1.5). Our contributions use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [NanoRelive model license](https://huggingface.co/faneggg/NanoRelive/blob/main/LICENSE) for attribution and scope.
- **Autoencoder.** [Download the tiny autoencoder](README.md#get-weights) separately from [TAEHV](https://github.com/madebyollin/taehv). The demo checks the local file before loading it.

The NanoRelive code license applies to source code. For model weights, datasets and example media, follow the terms for each component. Obtain training and evaluation datasets from their original providers.
