"""Resolve the released checkpoint and load each component strictly."""
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file


def model_directory(directory=None):
    """An explicit local directory always bypasses the Hub."""
    if directory is not None:
        return Path(directory)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id="faneggg/NanoRelive",
        revision="f2aee87e6356ab42a7d8a8385f88243c5e6408af",
        allow_patterns=["weights.json", "scene_builder.safetensors", "generator.safetensors"],
    ))


def verify_component(directory, component):
    """Check one downloaded file against the release's weights.json."""
    if component not in ("scene_builder", "generator"):
        raise ValueError(f"Unknown component {component!r}")
    root = Path(directory)
    path = root / f"{component}.safetensors"
    manifest = json.loads((root / "weights.json").read_text(encoding="utf-8"))
    record = manifest["files"][path.name]
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Incomplete or incorrect file size for {path.name}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def load_component(module, directory, component):
    """Load a single component strictly. Materialize meta modules on CPU."""
    path = Path(directory) / f"{component}.safetensors"
    tensors = load_file(str(path), device="cpu")
    meta = {tensor.is_meta for tensor in module.state_dict().values()}
    if len(meta) > 1:
        raise ValueError("Mixed meta and materialized parameters are unsupported")
    module.load_state_dict(tensors, strict=True, assign=meta == {True})
    return module


def export_weights(directory, builder, generator, step):
    """Write only raw inference tensors to a new directory, without optimizer or dataset state."""
    from safetensors.torch import save_file

    root = Path(directory)
    root.mkdir(exist_ok=False, parents=True)
    manifest = dict(step=step, variant="raw", dtype="float32", files={})
    for name, module in (("scene_builder", builder), ("generator", generator)):
        path = root / f"{name}.safetensors"
        tensors = {key: value.float().cpu().contiguous() for key, value in module.state_dict().items()}
        save_file(tensors, str(path))
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest["files"][path.name] = dict(tensors=len(tensors), elements=sum(v.numel() for v in tensors.values()),
                                            bytes=path.stat().st_size, sha256=digest)
        del tensors
    (root / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check NanoRelive download integrity.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tae", type=Path, help="Also verify the tiny autoencoder")
    args = parser.parse_args()
    for name in ("scene_builder", "generator"):
        print(f"Verified {verify_component(args.directory, name).name}")

    if args.tae:
        with args.tae.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e":
                raise ValueError("Check the taew2_1.pth download")
        print(f"Verified {args.tae.name}")
