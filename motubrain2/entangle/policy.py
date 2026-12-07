"""Processor and closed-loop policy for distilled Entangle human-video ICL inference."""

import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from motubrain2.checkpoints.io import load_model
from motubrain2.data.raw import RawProcessor, _validate_example, read_observation, resolve_profile
from motubrain2.data.robot import RobotActionProfile
from motubrain2.entangle.horizon import AdaptiveHorizonConfig, ReferenceClock
from motubrain2.entangle.sampling import entangle_sampling_options, sample_entangle
from motubrain2.entangle.video import (
    STITCHED_NATIVE_HW,
    STITCHED_RESOLUTION,
    encode_entangle_videos,
    read_reference_window,
    split_stitched_frame,
    stitch_target_frame,
    top_letterbox_reference,
)
from motubrain2.inference.rtc import TrainRTC
from motubrain2.inference.streams import InferenceStreams
from motubrain2.inference.transfers import download, upload
from motubrain2.model.noise import video_noise


def _load_caption_tensor(path: Path, expected_dim: int) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        payload = load_file(str(path), device="cpu")
        if "text" in payload:
            tensor = payload["text"]
        elif len(payload) == 1:
            tensor = next(iter(payload.values()))
        else:
            raise ValueError(f"{path} must contain a 'text' tensor or a single tensor")
    else:
        payload = torch.load(path, weights_only=True, map_location="cpu")
        tensor = payload["value"] if isinstance(payload, dict) and "value" in payload else payload
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{path} does not contain a caption tensor")
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 2 or tensor.shape[1] != expected_dim:
        raise ValueError(
            f"caption tensor shape {tuple(tensor.shape)} does not match [L, {expected_dim}]"
        )
    return {
        "text": tensor.float().contiguous(),
        "text_valid": torch.ones(tensor.shape[0], dtype=torch.bool),
    }


def _null_text_features(text_dim: int) -> dict[str, torch.Tensor]:
    return {
        "text": torch.zeros((0, text_dim), dtype=torch.float32),
        "text_valid": torch.zeros((0,), dtype=torch.bool),
    }


class EntangleProcessor:
    """Encode a human reference window and stitched robot observations for Entangle."""

    def __init__(
        self,
        config,
        profile,
        actions,
        video,
        text=None,
        geometry=None,
        *,
        caption_features: dict[str, torch.Tensor] | None = None,
    ):
        self.config = config
        self.profile = profile
        self.actions = actions
        self.video = video
        self.text = text
        self.geometry = geometry
        self.caption_features = caption_features
        self.views = profile["views"]
        self.latent_frames = profile["latent_frames"]
        self.observed_frames = profile.get("observed_frames", 1)
        self.action_steps = profile["action_steps"]
        self.stitched_resolution = tuple(
            profile.get("stitched_resolution", STITCHED_RESOLUTION)
        )
        self.stitched_native_hw = tuple(
            profile.get("stitched_native_hw", STITCHED_NATIVE_HW)
        )
        self.reference_frames = int(profile.get("reference_frames", 13))
        self.reference_hz = float(profile.get("reference_hz", 5.0))
        self.action_hz = float(profile.get("action_hz", 10.0))
        self.default_instruction = profile.get("default_instruction", "")
        self.patch_size = int(profile.get("patch_size", 1))
        if (
            len(self.views) != 3
            or any(
                type(x) is not int or x < 1
                for x in (self.latent_frames, self.observed_frames, self.action_steps)
            )
            or self.observed_frames > self.latent_frames
        ):
            raise ValueError(
                "invalid view list, observation window, or prediction horizon in profile"
            )

    @classmethod
    def from_options(cls, config, args, *, selected_profile=None):
        from motubrain2.model.encoders import T5GemmaTextEncoder, WanVideoEncoder

        if not args.wan:
            raise ValueError("Entangle inference requires --wan")
        if selected_profile is None:
            selected_profile = resolve_profile(args)
        profile, directory = selected_profile
        if bool(config.feature_layers) != bool(args.da3):
            raise ValueError(
                "supply --da3 exactly when the checkpoint uses geometry features"
            )
        device = torch.device(args.encoder_device or args.device)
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
            if not isinstance(layers, list) or len(layers) != len(config.feature_layers):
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

        caption_features = None
        caption_path = getattr(args, "caption_tensor", None)
        if caption_path:
            caption_features = _load_caption_tensor(Path(caption_path), config.text_dim)
        elif profile.get("default_caption"):
            candidate = Path(profile["default_caption"])
            if not candidate.is_absolute():
                candidate = directory / candidate
            if candidate.is_file():
                caption_features = _load_caption_tensor(candidate, config.text_dim)

        text = None
        if getattr(args, "text_encoder", None):
            text = T5GemmaTextEncoder.from_pretrained(
                args.text_encoder,
                device=weight_device,
                dtype=dtype,
                max_length=profile.get("max_text_tokens", config.null_text_length or 4096),
            )

        if offload:
            from motubrain2.model.offload import with_cpu_weights

            if geometry is not None:
                geometry.encode = with_cpu_weights(
                    geometry.encode, device, geometry.backbone
                )
            if text is not None:
                text.device = device
                encoder = text.model.encoder
                for module in (
                    encoder.embed_tokens,
                    encoder.rotary_emb,
                    *encoder.layers,
                    encoder.norm,
                ):
                    module.forward = with_cpu_weights(module.forward, device, module)

        return cls(
            config,
            profile,
            actions,
            video,
            text,
            geometry,
            caption_features=caption_features,
        )

    @staticmethod
    def pose(observation):
        return RawProcessor.pose(observation)

    def _encode_caption(self, observation: dict) -> dict[str, torch.Tensor]:
        if self.caption_features is not None and not observation.get("instruction"):
            return {k: v.clone() for k, v in self.caption_features.items()}
        prompt = observation.get("instruction", self.default_instruction)
        if prompt is None:
            prompt = ""
        if self.text is not None:
            return self.text.encode(str(prompt))
        if self.config.null_text_length > 0:
            return _null_text_features(self.config.text_dim)
        raise ValueError(
            "checkpoint has no built-in null_text buffer; supply --caption-tensor or --text-encoder"
        )

    def _prepare_reference_clip(self, ref_frames: torch.Tensor) -> torch.Tensor:
        if (
            ref_frames.ndim != 4
            or ref_frames.shape[-1] != 3
            or ref_frames.dtype != torch.uint8
            or min(ref_frames.shape) < 1
        ):
            raise ValueError("reference_video must be uint8 [T, H, W, 3]")
        clip = ref_frames.permute(0, 3, 1, 2).contiguous()
        align = self.video.spatial_stride * self.patch_size
        return top_letterbox_reference(
            clip,
            target_resolution=self.stitched_resolution,
            native_hw=self.stitched_native_hw,
            align=align,
        )

    @torch.inference_mode()
    def encode(self, observation: dict) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        if "reference_video" not in observation:
            raise ValueError("Entangle observation requires 'reference_video'")
        ref_clip = self._prepare_reference_clip(observation["reference_video"])

        stride = self.video.temporal_stride
        expected_obs = 1 + stride * (self.observed_frames - 1)
        cameras = observation["cameras"]

        if "stitched" in cameras:
            raw_stitched = cameras["stitched"]
            if (
                raw_stitched.ndim != 4
                or raw_stitched.shape[-1] != 3
                or raw_stitched.dtype != torch.uint8
                or len(raw_stitched) != expected_obs
            ):
                raise ValueError(
                    f"stitched camera must be uint8 [{expected_obs}, H, W, 3]"
                )
            target_clip = raw_stitched.permute(0, 3, 1, 2).contiguous()
        else:
            ordered = []
            for view in self.views:
                raw = cameras[view.get("source", view["name"])]
                if (
                    raw.ndim != 4
                    or raw.shape[-1] != 3
                    or raw.dtype != torch.uint8
                    or len(raw) != expected_obs
                ):
                    raise ValueError(
                        f"camera {view['name']!r} must be uint8 [{expected_obs}, H, W, 3]"
                    )
                ordered.append(raw.permute(0, 3, 1, 2).contiguous())
            target_clip = stitch_target_frame(
                ordered[0],
                ordered[1],
                ordered[2],
                resolution=self.stitched_resolution,
                native_hw=self.stitched_native_hw,
            )

        latest_idx = stride * (self.observed_frames - 1)
        geometry_frames = split_stitched_frame(target_clip[latest_idx])
        encoded = encode_entangle_videos(
            self.video,
            ref_clip,
            target_clip,
            target_latent_frames=self.latent_frames,
            observed_frames=self.observed_frames,
            patch_size=self.patch_size,
        )

        meta = {
            "ref_token_count": int(encoded.pop("ref_token_count")),
            "ref_latent_frames": int(encoded.pop("ref_latent_frames")),
            "ref_spatial_tokens": int(encoded.pop("ref_spatial_tokens")),
        }
        action_time_offset = encoded.pop("action_time_offset")

        encoded.update(self._encode_caption(observation))
        if self.geometry is not None:
            encoded.update(self.geometry.encode(geometry_frames))
        encoded["action_valid"] = self.actions.valid_mask(self.action_steps)
        validated = _validate_example(encoded, self.config)
        validated["action_time_offset"] = action_time_offset
        return validated, meta


class EntanglePolicy:
    """Closed-loop human-video-conditioned policy for distilled Entangle checkpoints."""

    def __init__(
        self,
        model,
        processor: EntangleProcessor,
        device,
        sampling: dict,
        *,
        seed: int = 0,
        increment_seed: bool = False,
        compile_model: bool = False,
        multistream: str = "off",
        async_io: bool = False,
        adaptive_horizon: AdaptiveHorizonConfig | None = None,
    ):
        self.device = torch.device(device)
        if compile_model and multistream != "off":
            raise ValueError("choose either compilation or multistream inference")
        if (async_io or multistream != "off") and self.device.type != "cuda":
            raise ValueError("asynchronous transfers and multiple streams require CUDA")
        self.model = torch.compile(model) if compile_model else model
        self.processor = processor
        self.sampling = dict(sampling)
        self.async_io = async_io
        self.adaptive_horizon = adaptive_horizon
        self.clock = ReferenceClock(
            window_frames=processor.reference_frames,
            sample_hz=processor.reference_hz,
            action_hz=processor.action_hz,
        )
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self._base_seed = seed
        self._increment_seed = increment_seed
        self._completed_inferences = 0
        with torch.inference_mode():
            self.streams = (
                None
                if multistream == "off"
                else InferenceStreams(model, device, multistream)
            )

    @classmethod
    def from_options(cls, args):
        options = entangle_sampling_options(
            args.model,
            steps=getattr(args, "steps", None),
            video_shift=getattr(args, "video_shift", None),
            action_shift=getattr(args, "action_shift", None),
        )
        mxfp8 = getattr(args, "mxfp8", False)
        if mxfp8 and getattr(args, "compile", False):
            raise ValueError("MXFP8 and --compile are not yet supported together")
        selected_profile = resolve_profile(args)
        if mxfp8:
            from motubrain2.inference.mxfp8_bundle import load_bundle

            model = load_bundle(args.model, device=args.device)
        else:
            model = (
                load_model(args.model)
                .eval()
                .to(
                    device=args.device,
                    dtype=torch.bfloat16 if getattr(args, "bf16", False) else None,
                )
            )
        processor = EntangleProcessor.from_options(
            model.config, args, selected_profile=selected_profile
        )
        ah_cfg = None
        if getattr(args, "adaptive_horizon", False):
            ah_cfg = AdaptiveHorizonConfig(
                enabled=True,
                mass_threshold=getattr(args, "ah_mass_threshold", 0.10),
                entropy_threshold=getattr(args, "ah_entropy_threshold", 0.86),
                consecutive_steps=getattr(args, "ah_consecutive_steps", 3),
                min_horizon=getattr(args, "ah_min_horizon", 6),
                max_horizon=getattr(args, "ah_max_horizon", processor.action_steps),
                attention_step=getattr(args, "ah_step", None),
            )
        return cls(
            model,
            processor,
            args.device,
            options,
            seed=getattr(args, "seed", 0),
            increment_seed=getattr(args, "increment_seed", False),
            compile_model=getattr(args, "compile", False),
            multistream=getattr(args, "multistream", "off"),
            async_io=getattr(args, "async_io", False),
            adaptive_horizon=ah_cfg,
        )

    def reset(self, start_sec: float = 0.0) -> None:
        """Start a new episode, resetting both RNG seed and reference-video cursor."""
        self._completed_inferences = 0
        self.generator.manual_seed(self._base_seed)
        self.clock.reset(start_sec)

    def advance(self, executed_actions: int) -> float:
        """Advance the reference-video clock by ``executed_actions / action_hz`` seconds."""
        return self.clock.advance(executed_actions)

    def _action_context(self, observation, rtc, steps):
        if rtc is None:
            return self.processor.pose(observation), None
        anchor, future = rtc.prefix(self.processor.actions.wire_dim, steps)
        pose = dict(
            state=observation.get("state") if anchor is None else anchor,
            camera_extrinsic=observation.get("camera_extrinsic"),
        )
        if not len(future):
            return pose, None
        encoded, _ = self.processor.actions.encode_constraint(future, **pose)
        return pose, encoded[None].to(device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def predict(
        self,
        observation: dict,
        *,
        rtc: TrainRTC | None = None,
        auto_advance: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Predict future robot video latents, decoded actions, and execution horizon."""
        example, meta = self.processor.encode(observation)
        steps, width = example["action_valid"].shape
        action_pose, action_prefix = self._action_context(observation, rtc, steps)
        batch = upload(example, self.device, asynchronous=self.async_io)
        if self._increment_seed:
            self.generator.manual_seed(self._base_seed + self._completed_inferences)

        video_tokens = batch["video"][0]
        view_ids = batch["view_ids"][0] if "view_ids" in batch else None
        initial_video = video_noise(video_tokens, view_ids, self.generator)
        initial_action = torch.randn(
            width, steps, device=self.device, generator=self.generator
        ).T

        video, action, horizon_result = sample_entangle(
            self.model,
            batch,
            initial_video[None],
            initial_action[None],
            generator=self.generator,
            execution=self.streams,
            action_prefix=action_prefix,
            adaptive_horizon=self.adaptive_horizon,
            ref_latent_frames=meta["ref_latent_frames"],
            ref_spatial_tokens=meta["ref_spatial_tokens"],
            **self.sampling,
        )

        ref_count = meta["ref_token_count"]
        target_video = video[:, ref_count:]
        outputs = download(
            {"video": target_video[0], "action": action[0]},
            asynchronous=self.async_io,
        )
        decoded, valid = self.processor.actions.decode(
            outputs["action"],
            example["action_valid"],
            **action_pose,
        )
        horizon = steps if horizon_result is None else horizon_result.horizon
        outputs.update(
            decoded_action=decoded,
            decoded_valid=valid,
            execute_horizon=torch.tensor(horizon, dtype=torch.int64),
        )
        if horizon_result is not None:
            outputs["ah_reference_mass"] = horizon_result.reference_mass
            outputs["ah_temporal_entropy"] = horizon_result.temporal_entropy
        if auto_advance:
            self.advance(horizon)
        if self._increment_seed:
            self._completed_inferences += 1
        return outputs


def read_entangle_observation(
    record: dict,
    directory: Path,
    *,
    reference_override=None,
    start_sec: float = 0.0,
    num_frames: int = 13,
    sample_hz: float = 5.0,
) -> dict:
    """Read an Entangle JSON observation containing robot cameras and a reference video."""
    observation = read_observation(record, directory)
    ref_source = reference_override if reference_override is not None else record.get("reference_video")
    if ref_source is None:
        raise ValueError("observation needs 'reference_video' (or pass --reference-video)")
    ref_dir = Path.cwd() if reference_override is not None else directory
    observation["reference_video"] = read_reference_window(
        ref_source,
        ref_dir,
        start_sec=start_sec,
        num_frames=num_frames,
        sample_hz=sample_hz,
    )
    return observation
