import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from motubrain2.inference.policy import RawPolicy
from motubrain2.data.raw import add_raw_options, read_observation


def add_policy_options(parser):
    parser.add_argument(
        "--model", required=True, type=Path, help="Motubrain model bundle directory"
    )
    add_raw_options(parser)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--steps", type=int, help="Override the model bundle sampling step count"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the denoiser for repeated sampling steps",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use bfloat16 denoiser weights and activations",
    )
    parser.add_argument(
        "--mxfp8",
        action="store_true",
        help="Load model-mxfp8.safetensors from the Motubrain model bundle",
    )
    parser.add_argument(
        "--multistream",
        choices=("off", "ffn", "all"),
        default="off",
        help="Overlap independent modality stages on a second CUDA stream",
    )
    parser.add_argument(
        "--async-io", action="store_true", help="Stage CUDA transfers in pinned memory"
    )
    parser.add_argument("--sampler", choices=("euler", "consistency"))
    parser.add_argument(
        "--video-shift",
        type=float,
        help="Override the video time shift from the model bundle",
    )
    parser.add_argument(
        "--action-shift",
        type=float,
        help="Override the action time shift from the model bundle",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Predict a robot action chunk from camera frames and a text instruction"
    )
    add_policy_options(parser)
    parser.add_argument(
        "--input", required=True, type=Path, help="raw observation JSON file"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="prediction safetensors file"
    )
    args = parser.parse_args()
    record = json.loads(args.input.read_text())
    policy = RawPolicy.from_options(args)
    observation = read_observation(
        record, args.input.parent, policy.processor.sparse_history
    )
    outputs = policy.predict(observation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in outputs.items()}, args.output)


if __name__ == "__main__":
    main()
