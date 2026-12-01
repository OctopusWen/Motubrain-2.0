"""Create a self-contained inference example with random model and encoder weights."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import AutoencoderKLWan
from PIL import Image, ImageDraw
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, T5GemmaConfig, T5GemmaEncoderModel

from motubrain2.checkpoints.io import save_bundle
from motubrain2.model import ModelConfig, WorldActionModel


SIZE = 32
STEPS = 4


def save_encoders(directory, config):
    width = config.video_dim
    wan = AutoencoderKLWan(
        base_dim=8,
        z_dim=width,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.0] * width,
        latents_std=[1.0] * width,
        is_residual=True,
        patch_size=2,
        in_channels=12,
        out_channels=12,
        scale_factor_temporal=4,
        scale_factor_spatial=16,
    )
    wan.save_pretrained(directory / "wan")

    vocabulary = ["<pad>", "</s>", "<s>", "<unk>", "move", "the", "red", "block", "right"]
    tokens = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(vocabulary)}, unk_token="<unk>")
    )
    tokens.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokens,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tokenizer.save_pretrained(directory / "text")
    text_config = T5GemmaConfig(
        is_encoder_decoder=False,
        vocab_size=len(tokenizer),
        encoder={
            "vocab_size": len(tokenizer),
            "hidden_size": config.text_dim,
            "intermediate_size": 48,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 12,
            "max_position_embeddings": 32,
        },
    )
    T5GemmaEncoderModel(text_config).save_pretrained(directory / "text")


def save_observation(directory, config):
    image = Image.new("RGB", (SIZE, SIZE), "#202530")
    ImageDraw.Draw(image).rectangle((8, 6, 13, 11), fill="red")
    image.save(directory / "observation.png")
    observation = {
        "instruction": "move the red block right",
        "cameras": {"front": ["observation.png"]},
    }
    profile = {
        "views": [{"name": "front", "size": [SIZE, SIZE]}],
        "latent_frames": 2,
        "observed_frames": 1,
        "action_steps": STEPS,
        "max_text_tokens": 8,
        "action": {
            "fields": [
                {
                    "name": "controls",
                    "kind": "linear",
                    "width": config.action_dim,
                    "model_offset": 0,
                }
            ]
        },
    }
    for name, item in [("observation", observation), ("profile", profile)]:
        (directory / f"{name}.json").write_text(
            json.dumps(item, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory")
    directory = parser.parse_args().directory.resolve()
    if directory.exists():
        parser.error(f"output directory already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    config = ModelConfig(**json.loads(Path(__file__).with_name("tiny.json").read_text()))
    torch.manual_seed(42)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        bundle = Path(temporary) / "example"
        bundle.mkdir()
        save_bundle(config, WorldActionModel(config).state_dict(), bundle / "model")
        save_encoders(bundle, config)
        save_observation(bundle, config)
        bundle.rename(directory)
    print(f"Created a random tiny policy, encoders and an inference observation in {directory}")


if __name__ == "__main__":
    main()
