"""CLI entrypoint for distilled Entangle human-video in-context inference."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from motubrain2.entangle.policy import EntanglePolicy, read_entangle_observation


def add_entangle_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model", required=True, type=Path, help="Entangle model bundle directory or .safetensors"
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--profile", type=Path, help="JSON camera, action, and Entangle layout profile"
    )
    selection.add_argument(
        "--embodiment", help="Use this named profile embedded in the model bundle"
    )
    parser.add_argument(
        "--wan", required=True, help="Wan VAE directory, original .pth file, or Hub ID"
    )
    parser.add_argument("--wan-subfolder", help="VAE subfolder inside a Diffusers repository")
    parser.add_argument(
        "--wan-config", help="Diffusers VAE config directory for an original .pth file"
    )
    parser.add_argument(
        "--caption-tensor",
        type=Path,
        help="Optional precomputed pad caption tensor (.safetensors or .pt; auto-loaded from profile if set)",
    )
    parser.add_argument(
        "--text-encoder",
        help="Optional T5Gemma model directory or Hub ID (only needed for explicit text prompts)",
    )
    parser.add_argument("--da3", help="Depth Anything 3 directory, weight file, or Hub ID")
    parser.add_argument("--da3-config", help="JSON config for a local DA3 weight file")
    parser.add_argument("--action-stats", help="JSON normalization override for the action profile")
    parser.add_argument(
        "--encoder-device", help="Device for frozen encoders (defaults to --device)"
    )
    parser.add_argument(
        "--encoder-offload",
        action="store_true",
        help="Run frozen encoders on CUDA and keep idle weights in pinned CPU memory",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 denoiser weights")
    parser.add_argument("--mxfp8", action="store_true", help="Load model-mxfp8.safetensors")
    parser.add_argument("--compile", action="store_true", help="Compile the denoiser")
    parser.add_argument("--multistream", choices=("off", "ffn", "all"), default="off")
    parser.add_argument("--async-io", action="store_true")

    sampling = parser.add_argument_group("Sampling (4-step Consistency Model)")
    sampling.add_argument("--steps", type=int, help="Override denoising steps (default: 4)")
    sampling.add_argument("--video-shift", type=float, help="Override video time shift (default: 5.0)")
    sampling.add_argument("--action-shift", type=float, help="Override action time shift (default: 1.0)")

    ah = parser.add_argument_group("Adaptive Horizon (AH)")
    ah.add_argument(
        "--adaptive-horizon",
        action="store_true",
        help="Enable V->A reference-attention execution horizon truncation (6-24 steps)",
    )
    ah.add_argument("--ah-mass-threshold", type=float, default=0.10)
    ah.add_argument("--ah-entropy-threshold", type=float, default=0.86)
    ah.add_argument("--ah-consecutive-steps", type=int, default=3)
    ah.add_argument("--ah-min-horizon", type=int, default=6)
    ah.add_argument("--ah-max-horizon", type=int, default=24)
    ah.add_argument(
        "--ah-step",
        type=int,
        help="Zero-based denoising step used to inspect V->A attention (defaults to steps // 2)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict robot actions conditioned on a human demonstration video (Entangle)"
    )
    add_entangle_options(parser)
    parser.add_argument("--input", required=True, type=Path, help="Raw Entangle observation JSON")
    parser.add_argument(
        "--reference-video",
        type=Path,
        help="Optional human demonstration video overriding observation.reference_video",
    )
    parser.add_argument(
        "--reference-start",
        type=float,
        default=0.0,
        help="Reference window start timestamp in seconds (default 0.0)",
    )
    parser.add_argument(
        "--reference-frames",
        type=int,
        help="Number of reference frames to sample (default from profile, e.g. 13)",
    )
    parser.add_argument(
        "--reference-hz",
        type=float,
        help="Reference window sampling rate in Hz (default from profile, e.g. 5.0)",
    )
    parser.add_argument("--output", required=True, type=Path, help="Prediction safetensors path")
    args = parser.parse_args()

    record = json.loads(args.input.read_text())
    policy = EntanglePolicy.from_options(args)
    observation = read_entangle_observation(
        record,
        args.input.parent,
        reference_override=args.reference_video,
        start_sec=args.reference_start,
        num_frames=args.reference_frames or policy.processor.reference_frames,
        sample_hz=args.reference_hz or policy.processor.reference_hz,
    )
    outputs = policy.predict(observation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in outputs.items()}, args.output)


if __name__ == "__main__":
    main()
