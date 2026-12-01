"""Load and save portable WAM model bundles."""

import json
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from motubrain2.model import ModelConfig, WorldActionModel


def split_config(values):
    """Separate optional per-embodiment data from the architecture parameters."""
    architecture = dict(values)
    profiles = architecture.pop("embodiments", {})
    if not isinstance(profiles, dict) or any(
        not isinstance(name, str) or not name.strip() or not isinstance(profile, dict)
        for name, profile in profiles.items()
    ):
        raise ValueError("embodiments must map nonempty names to profile objects")
    return architecture, profiles


def _copy_normalization(directory, source, profiles):
    """Keep bundle-local normalization files usable after export."""
    def copy_asset(name):
        relative = Path(name)
        if relative.is_absolute():
            return relative
        if ".." in relative.parts or relative in (
            Path("config.json"), Path("sampling.json"), Path("model.safetensors")
        ):
            raise ValueError(f"invalid bundle asset path: {name!r}")
        original = source / relative
        if original.is_file():
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                copyfile(original, target)
        return original

    for profile in profiles.values():
        settings = profile.get("action", {}).get("normalization")
        if isinstance(settings, str):
            descriptor = copy_asset(settings)
            settings = json.loads(descriptor.read_text()) if descriptor.is_file() else None
        if isinstance(settings, dict) and "file" in settings:
            copy_asset(settings["file"])


def write_config(directory, config, embodiments=None, *, asset_source=None):
    values = asdict(config)
    if embodiments is not None:
        values["embodiments"] = embodiments
        split_config(values)
        if asset_source is not None:
            _copy_normalization(directory, Path(asset_source), embodiments)
    (directory / "config.json").write_text(json.dumps(values, indent=2) + "\n")


def load_model(directory):
    directory = Path(directory)
    if directory.is_file() and directory.suffix == ".safetensors":
        from motubrain2.checkpoints.convert import load_checkpoint

        return load_checkpoint(directory)
    architecture, _ = split_config(json.loads((directory / "config.json").read_text()))
    config = ModelConfig(**architecture)
    with torch.device("meta"):
        model = WorldActionModel(config)
    model.load_state_dict(
        load_file(directory / "model.safetensors"), strict=True, assign=True
    )
    return model.eval()


def save_bundle(
    config, weights, directory, *, sampling=None, embodiments=None, asset_source=None
):
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staged = Path(temp) / "model"
        staged.mkdir()
        write_config(staged, config, embodiments, asset_source=asset_source)
        if sampling is not None:
            (staged / "sampling.json").write_text(json.dumps(sampling, indent=2) + "\n")
        save_file(weights, staged / "model.safetensors")
        staged.rename(directory)
