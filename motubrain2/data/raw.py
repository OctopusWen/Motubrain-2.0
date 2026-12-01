"""Build WAM inputs from physical camera frames, instructions and robot coordinates."""

import argparse
import json
import os
from pathlib import Path

import torch

from motubrain2.data.history import SparseHistory


def _camera_frames(value, directory):
    """Read an ordered image window or sample explicitly indexed frames from a video."""
    import numpy as np

    if isinstance(value, dict):
        indices = value.get("indices")
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(i) is not int or i < 0 for i in indices)
            or indices != sorted(indices)
        ):
            raise ValueError(
                "indices must be an ordered list of nonnegative frame numbers"
            )
        if "images" in value:
            paths = value["images"]
            if (
                "video" in value
                or not isinstance(paths, list)
                or indices[-1] >= len(paths)
            ):
                raise ValueError(
                    "indexed camera window extends beyond the episode image list"
                )
            value = [paths[i] for i in indices]
    if isinstance(value, list) and value and all(isinstance(p, str) for p in value):
        from PIL import Image

        frames = []
        for filename in value:
            with Image.open(directory / filename) as image:
                frames.append(torch.from_numpy(np.array(image.convert("RGB"))))
    elif isinstance(value, dict) and "video" in value:
        import av

        wanted = set(indices)
        found = {}
        with av.open(str(directory / value["video"])) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i in wanted:
                    found[i] = torch.from_numpy(frame.to_ndarray(format="rgb24"))
                if i == indices[-1]:
                    break
        if wanted.difference(found):
            raise ValueError(f"video window extends beyond {value['video']}")
        frames = [found[i] for i in indices]
    else:
        raise ValueError(
            "each camera needs a list of image paths or a video and frame indices"
        )
    return torch.stack(frames)


def read_observation(record, directory, sparse_history=None):
    if not isinstance(record, dict) or not isinstance(record.get("cameras"), dict):
        raise ValueError("observation needs a cameras object")
    cameras, past = {}, {}
    reference_indices = None
    for name, window in record["cameras"].items():
        if sparse_history is None:
            cameras[name] = _camera_frames(window, directory)
            continue
        if (
            not isinstance(window, dict)
            or not isinstance(window.get("indices"), list)
            or not window["indices"]
        ):
            raise ValueError(
                "sparse history requires an indexed episode video or image list for every camera"
            )
        indices = window["indices"]
        if reference_indices is not None and reference_indices != indices:
            raise ValueError("sparse camera streams must share an episode frame grid")
        reference_indices = indices
        selected = sparse_history.indices(indices[0])
        # Decode each requested episode video once, including the observation window.
        combined = _camera_frames({**window, "indices": selected + indices}, directory)
        past[name] = combined[: len(selected)]
        cameras[name] = combined[len(selected) :]
    result = {**record, "cameras": cameras}
    if sparse_history is not None:
        result["history_cameras"] = past
    return result


def add_raw_options(parser):
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--profile",
        type=Path,
        help="JSON camera, action and temporal profile",
    )
    selection.add_argument(
        "--embodiment", help="Use this named profile embedded in the model bundle"
    )
    parser.add_argument(
        "--wan", required=True, help="Wan VAE directory, original weight file or Hub ID"
    )
    parser.add_argument(
        "--wan-subfolder", help="VAE subfolder inside a Diffusers repository"
    )
    parser.add_argument(
        "--wan-config", help="Diffusers VAE config directory for an original .pth file"
    )
    parser.add_argument(
        "--text-encoder", required=True, help="T5Gemma model directory or Hub ID"
    )
    parser.add_argument("--da3", help="Depth Anything 3 directory, weight file or Hub ID")
    parser.add_argument("--da3-config", help="JSON config for a local DA3 weight file")
    parser.add_argument("--action-stats", help="JSON normalization override for the action profile")
    parser.add_argument(
        "--encoder-device", help="device for frozen encoders (defaults to --device)"
    )
    parser.add_argument(
        "--encoder-offload", action="store_true",
        help="Run frozen encoders on CUDA and keep idle weights in pinned CPU memory",
    )

    cache = parser.add_argument_group("DiT velocity cache")
    cache.add_argument("--dit-cache", dest="dit_cache_enabled", action=argparse.BooleanOptionalAction,
                       help="Override the checkpoint default (on for Base, off for Distill)")
    cache.add_argument("--dit-cache-threshold", type=float, help="Enable caching above this cosine similarity")
    cache.add_argument("--dit-cache-threshold-2", type=float, help="Secondary cosine threshold")
    cache.add_argument("--dit-cache-skip-steps", type=int, default=4, help="Primary refresh interval")
    cache.add_argument("--dit-cache-skip-steps-2", type=int, default=2, help="Secondary refresh interval")
    cache.add_argument("--dit-cache-damping", type=float, default=0.25, help="Velocity extrapolation damping")


def resolve_profile(args):
    """Return the selected profile and the directory for its relative assets."""
    from motubrain2.checkpoints.io import split_config

    external = getattr(args, "profile", None)
    name = getattr(args, "embodiment", None)
    if (external is None) == (name is None):
        raise ValueError("select exactly one of --profile and --embodiment")
    if external is not None:
        path = Path(external)
        return json.loads(path.read_text()), path.parent
    bundle = Path(args.model)
    directory = bundle.parent if bundle.is_file() else bundle
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise ValueError("--embodiment requires a model bundle with config.json")
    _, profiles = split_config(json.loads(config_path.read_text()))
    if name not in profiles:
        available = ", ".join(sorted(profiles)) or "(none)"
        raise ValueError(
            f"unknown embodiment {name!r}; available: {available}. "
            "Use --profile for an external profile."
        )
    return profiles[name], directory


def _validate_example(sample, config, *, path="observation"):
    """Check encoder outputs before sampling."""
    video, text = sample["video"], sample["text"]
    valid, observed = sample["action_valid"], sample["observed"]
    if video.ndim != 2 or video.shape[1] != config.video_dim or video.shape[0] == 0:
        raise ValueError(f"{path}: invalid video patch shape")
    if text.ndim != 2 or text.shape[1] != config.text_dim:
        raise ValueError(f"{path}: invalid text feature shape")
    if valid.ndim != 2 or valid.shape[1] != config.action_dim or valid.shape[0] == 0:
        raise ValueError(f"{path}: invalid action mask shape")
    if (
        sample["video_positions"].shape != (video.shape[0], 3)
        or observed.shape != video.shape[:1]
    ):
        raise ValueError(
            f"{path}: each video token needs a position and observation mask"
        )
    if sample["text_valid"].shape != text.shape[:1]:
        raise ValueError(f"{path}: invalid text mask shape")
    if any(
        mask.dtype != torch.bool for mask in (valid, observed, sample["text_valid"])
    ):
        raise ValueError(f"{path}: masks must be boolean")
    result = {
        key: sample[key]
        for key in (
            "video",
            "video_positions",
            "observed",
            "text",
            "text_valid",
            "action_valid",
        )
    }
    if config.view_count or "view_ids" in sample:
        ids = sample["view_ids"]
        if (
            ids.shape != observed.shape
            or ids.dtype != torch.int64
            or (ids < 0).any()
            or (config.view_count > 0 and (ids >= config.view_count).any())
        ):
            raise ValueError(f"{path}: invalid per-patch view IDs")
        result["view_ids"] = ids
    if config.feature_layers:
        features, mask = sample["features"], sample["features_valid"]
        if (
            features.ndim != 3
            or features.shape[0] != len(config.feature_layers)
            or features.shape[2] != config.feature_dim
            or mask.shape != (features.shape[1],)
            or mask.dtype != torch.bool
        ):
            raise ValueError(f"{path}: invalid auxiliary features or mask")
        result.update(features=features, features_valid=mask)
    result["video"], result["text"] = video.float(), text.float()
    return result


class RawProcessor:
    """Keep one set of frozen encoders alive across policy requests."""

    def __init__(self, config, profile, actions, video, text, geometry):
        self.config = config
        self.profile = profile
        self.actions = actions
        self.video = video
        self.text = text
        self.geometry = geometry
        self.views = profile["views"]
        self.latent_frames = profile["latent_frames"]
        self.observed_frames = profile.get("observed_frames", 1)
        self.action_steps = profile["action_steps"]
        history = profile.get("sparse_history")
        self.sparse_history = SparseHistory(**history) if history is not None else None
        if self.sparse_history is not None and (
            self.observed_frames != 1 or video.temporal_stride != 4
        ):
            raise ValueError(
                "sparse Wan history requires one current latent and a temporal stride of four"
            )
        if (
            not self.views
            or any(
                type(x) is not int or x < 1
                for x in (self.latent_frames, self.observed_frames, self.action_steps)
            )
            or self.observed_frames > self.latent_frames
        ):
            raise ValueError(
                "invalid view list, observation window or prediction horizon in profile"
            )
        self.view_ids = [v.get("view_id", i) for i, v in enumerate(self.views)]
        if any(
            type(i) is not int
            or i < 0
            or (config.view_count and i >= config.view_count)
            for i in self.view_ids
        ):
            raise ValueError(
                "profile view_id is outside the checkpoint view embeddings"
            )

    @classmethod
    def from_options(cls, config, args, *, selected_profile=None):
        from motubrain2.model.encoders import T5GemmaTextEncoder, WanVideoEncoder
        from motubrain2.data.robot import RobotActionProfile

        if not args.wan or not args.text_encoder:
            raise ValueError("raw input requires --wan and --text-encoder")
        if selected_profile is None:
            selected_profile = resolve_profile(args)
        profile, directory = selected_profile
        if bool(config.feature_layers) != bool(args.da3):
            raise ValueError(
                "supply --da3 exactly when the checkpoint uses geometry features"
            )
        device = torch.device(args.encoder_device or args.device)
        # Older serving adapters construct their own namespace without the CLI field.
        offload = getattr(
            args, "encoder_offload", os.environ.get("MOTUBRAIN_ENCODER_OFFLOAD") == "1"
        )
        if offload and device.type != "cuda":
            raise ValueError("--encoder-offload requires a CUDA encoder device")
        weight_device = torch.device("cpu") if offload else device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        action_spec = dict(profile["action"])
        action_stats = getattr(args, "action_stats", None)
        if action_stats:
            action_spec["normalization"] = str(Path(action_stats).expanduser().resolve())
        actions = RobotActionProfile(
            action_spec, config.action_dim, base_dir=directory
        )
        geometry = None
        if args.da3:
            from motubrain2.model.geometry import DA3Encoder

            layers = profile.get("geometry_layers")
            if not isinstance(layers, list) or len(layers) != len(
                config.feature_layers
            ):
                raise ValueError(
                    "profile needs one geometry encoder layer per WAM feature layer"
                )
            geometry = DA3Encoder.from_pretrained(
                args.da3,
                layers,
                device=weight_device,
                dtype=dtype,
                image_size=tuple(profile.get("geometry_size", (280, 504))),
                config_path=getattr(args, "da3_config", None),
            )
        video = WanVideoEncoder.from_pretrained(
            args.wan,
            device=device,
            dtype=dtype,
            subfolder=args.wan_subfolder,
            config_source=args.wan_config,
            offload=offload,
        )
        text = T5GemmaTextEncoder.from_pretrained(
            args.text_encoder,
            device=weight_device,
            dtype=dtype,
            max_length=profile.get("max_text_tokens", config.null_text_length or 4096),
        )
        if offload:
            from motubrain2.model.offload import with_cpu_weights

            if geometry is not None:
                geometry.encode = with_cpu_weights(geometry.encode, device, geometry.backbone)
            text.device = device
            encoder = text.model.encoder
            for module in (encoder.embed_tokens, encoder.rotary_emb, *encoder.layers, encoder.norm):
                module.forward = with_cpu_weights(module.forward, device, module)
        return cls(config, profile, actions, video, text, geometry)

    @staticmethod
    def pose(observation):
        return {
            key: torch.as_tensor(observation[key], dtype=torch.float32)
            for key in ("state", "camera_extrinsic")
            if observation.get(key) is not None
        }

    @torch.inference_mode()
    def encode(self, observation):
        from motubrain2.data.robot import prepare_views

        prompt = observation.get("instruction")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("observation needs a nonempty instruction")
        clips, geometry_clips = prepare_views(observation["cameras"], self.views)
        # Wan2.2 is causal. Its first latent represents a single RGB frame.
        stride = self.video.temporal_stride
        count = 1 + stride * (self.observed_frames - 1)
        if any(len(clip) != count for clip in clips):
            raise ValueError(
                f"expected exactly {count} RGB frames per camera for this window"
            )
        history_inputs = {}
        if self.sparse_history is not None:
            past = observation.get("history_cameras")
            if not isinstance(past, dict) or set(past) != set(observation["cameras"]):
                raise ValueError(
                    "sparse history requires the matching history_cameras for each current view"
                )
            history_clips, _ = prepare_views(past, self.views)
            if any(
                len(clip) != self.sparse_history.rgb_frames for clip in history_clips
            ):
                raise ValueError(
                    "sparse history frame count differs from profile encoding"
                )
            history_inputs["history_clips"] = history_clips
        result = self.video.encode_views(
            clips,
            latent_frames=self.latent_frames,
            observed_frames=self.observed_frames,
            view_ids=self.view_ids,
            patch_size=self.profile.get("patch_size", 1),
            rope_mode=self.profile.get("rope_mode", "per_view"),
            **history_inputs,
        )
        result.update(self.text.encode(prompt))
        if self.geometry is not None:
            latest = stride * (self.observed_frames - 1)
            result.update(
                self.geometry.encode([clip[latest] for clip in geometry_clips])
            )
        result["action_valid"] = self.actions.valid_mask(self.action_steps)
        return _validate_example(result, self.config)
