"""A persistent policy from camera observations and instructions to robot actions."""

import torch

from motubrain2.inference.dit_cache import DiTCacheConfig
from motubrain2.inference.rtc import TrainRTC
from motubrain2.inference.sampling import sample, sampling_options
from motubrain2.inference.streams import InferenceStreams
from motubrain2.inference.transfers import download, upload
from motubrain2.checkpoints.io import load_model
from motubrain2.model.noise import video_noise
from motubrain2.data.raw import RawProcessor, resolve_profile


class RawPolicy:
    def __init__(
        self,
        model,
        processor,
        device,
        sampling,
        *,
        seed=0,
        increment_seed=False,
        compile_model=False,
        multistream="off",
        async_io=False,
        dit_cache=None,
    ):
        self.device = torch.device(device)
        if compile_model and multistream != "off":
            raise ValueError("choose either compilation or multistream inference")
        if (async_io or multistream != "off") and self.device.type != "cuda":
            raise ValueError("asynchronous transfers and multiple streams require CUDA")
        self.model = torch.compile(model) if compile_model else model
        self.processor = processor
        self.sampling = sampling
        self.async_io = async_io
        self.dit_cache = DiTCacheConfig.for_recipe(None, sampling) if dit_cache is None else dit_cache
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
        dit_cache = DiTCacheConfig.for_recipe(args, sampling_options(args.model))
        mxfp8 = getattr(args, "mxfp8", False)
        # Existing SGLang and vLLM adapters pass video quantization options directly.
        video_mxfp8 = not mxfp8 and getattr(args, "video_mxfp8", False)
        overlay = None if mxfp8 else getattr(args, "video_mxfp8_overlay", None)
        if overlay is not None and not video_mxfp8:
            raise ValueError("video_mxfp8_overlay requires video_mxfp8")
        if (mxfp8 or video_mxfp8) and args.compile:
            raise ValueError("MXFP8 and --compile are not yet supported together")
        selected_profile = resolve_profile(args)
        options = sampling_options(
            args.model, args.sampler, args.steps, args.video_shift, args.action_shift
        )
        if mxfp8:
            from motubrain2.inference.mxfp8_bundle import load_bundle

            model = load_bundle(args.model, device=args.device)
        else:
            model = (
                load_model(args.model)
                .eval()
                .to(device=args.device, dtype=torch.bfloat16 if args.bf16 or video_mxfp8 else None)
            )
        if video_mxfp8:
            from motubrain2.inference.mxfp8 import quantize_video_layers

            if torch.device(args.device).type != "cuda":
                raise ValueError("video MXFP8 requires a Blackwell CUDA device")
            if overlay is None:
                quantize_video_layers(model)
            else:
                from motubrain2.inference.mxfp8_overlay import load_overlay

                load_overlay(args.model, overlay, model, args.device)
        processor = RawProcessor.from_options(
            model.config, args, selected_profile=selected_profile
        )
        return cls(
            model,
            processor,
            args.device,
            options,
            seed=args.seed,
            increment_seed=getattr(args, "increment_seed", False),
            compile_model=args.compile,
            multistream=args.multistream,
            async_io=args.async_io,
            dit_cache=dit_cache,
        )

    def reset(self):
        """Start a new inference session with the configured seed."""
        self._completed_inferences = 0
        self.generator.manual_seed(self._base_seed)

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
    def predict(self, observation, *, rtc: TrainRTC | None = None):
        example = self.processor.encode(observation)
        steps, width = example["action_valid"].shape
        action_pose, action_prefix = self._action_context(observation, rtc, steps)
        batch = upload(example, self.device, asynchronous=self.async_io)
        if self._increment_seed:
            self.generator.manual_seed(self._base_seed + self._completed_inferences)
        query = None
        video_tokens = batch["video"][0]
        views = example.get("view_ids")
        if self.processor.sparse_history is None:
            initial_video = video_noise(video_tokens, views, self.generator)
        else:
            memory = self.processor.sparse_history.latent_frames
            query_rows = (
                (example["video_positions"][:, 0] >= memory).nonzero().flatten()
            )
            query = query_rows.to(self.device)
            initial_video = torch.zeros_like(video_tokens)
            initial_video[query] = video_noise(
                video_tokens[query],
                None if views is None else views[query_rows],
                self.generator,
            )
        initial_action = torch.randn(
            width, steps, device=self.device, generator=self.generator
        ).T
        video, action = sample(
            self.model,
            batch,
            initial_video[None],
            initial_action[None],
            generator=self.generator,
            execution=self.streams,
            raw_video_query=slice(None) if query is None else query,
            action_prefix=action_prefix,
            dit_cache=self.dit_cache,
            **self.sampling,
        )
        if query is not None:
            video = video.index_select(1, query)
        outputs = download(
            {"video": video[0], "action": action[0]}, asynchronous=self.async_io
        )
        decoded, valid = self.processor.actions.decode(
            outputs["action"],
            example["action_valid"],
            **action_pose,
        )
        outputs.update(decoded_action=decoded, decoded_valid=valid)
        if self._increment_seed:
            self._completed_inferences += 1
        return outputs
