# Inference guide

Run a tiny policy offline, load a released checkpoint, or connect a policy to a robot through LeRobot.

[Installation](#installation) · [Small example](#run-the-small-example) · [Released weights](#released-policy-weights) · [Robot observations](#bring-your-own-data) · [Live control](#live-control-with-lerobot)

## Installation

Clone the repository and create a Python environment on Linux. The base package supports Python 3.10+. The commands below use Python 3.12, which also works for the LeRobot driver.

```bash
git clone --branch main https://github.com/shengshu-ai/Motubrain-2.0.git /tmp/Motubrain-2.0
python3.12 -m venv /tmp/motubrain-policy-env
source /tmp/motubrain-policy-env/bin/activate
```

For GPU inference, install CUDA-enabled PyTorch 2.9 or later in the active environment. Choose the wheel for your NVIDIA driver using the [PyTorch installer](https://pytorch.org/get-started/locally/). Then choose the install command for your workload.

| Workload | Command in the active policy environment |
| --- | --- |
| Offline inference | `python -m pip install -e /tmp/Motubrain-2.0` |
| B200 BF16 RTC inference on Linux with CUDA 13 | `python -m pip install -e '/tmp/Motubrain-2.0[fa4-b200-cu13]'` |
| L20D BF16 RTC inference on Linux with CUDA 13 | `python -m pip install -e '/tmp/Motubrain-2.0[fa4-cu13]'` |
| Policy with DA3 geometry | `python -m pip install -e '/tmp/Motubrain-2.0[geometry]'` |

Wan VAE and T5Gemma use Diffusers and Transformers from the base install. The geometry extra installs DA3 from a pinned GitHub commit and requires Git. The RTC attention path can use FlashAttention-4 on supported GPUs or fall back to PyTorch SDPA. For MXFP8, use the separate [FlashInfer environment](#mxfp8-environment).

Check the installed dependencies with `python -m pip check`. On a GPU node, run `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"` to see the PyTorch build and the number of visible GPUs.

## Run the small example

Use the base environment on a compute node. The generator creates a tiny WAM, Wan VAE, T5Gemma encoder and tokenizer, along with a robot profile and one RGB observation. The weights are random and the example runs offline.

```bash
python -m motubrain2.tools.make_tiny_data /tmp/motubrain-example
```

### Inference and acceleration

For released checkpoints, use the [release profile instructions](#released-policy-weights). For a custom bundle with an embedded Astribot profile, the native CLI also accepts `--embodiment astribot`. This embedded profile lives
under `embodiments.astribot` in the bundle's `config.json`. It defines the cameras,
controller layout, predicted slots and normalization. Relative normalization paths
start in the bundle directory. Pass `--action-stats` to supply separate calibration
statistics. The checkpoint's `sampling.json` selects its solver and step count.
Older bundles and custom robots can use an external profile as shown below.

```bash
python -m motubrain2.inference \
  --model /tmp/motubrain-example/model --input /tmp/motubrain-example/observation.json \
  --profile /tmp/motubrain-example/profile.json \
  --wan /tmp/motubrain-example/wan --text-encoder /tmp/motubrain-example/text \
  --output /tmp/motubrain-example/prediction.safetensors
```

The policy encodes the observed frames, reserves slots for future video, samples actions, and converts the chunk back to the controller's field order and units. The prediction contains `video` (latent patches), `action` (model coordinates), `decoded_action` (controller coordinates) and `decoded_valid` (boolean controller mask).

```bash
python - <<'PY'
from safetensors.torch import load_file

p = load_file("/tmp/motubrain-example/prediction.safetensors")
assert p["video"].shape == (8, 8)
assert p["action"].shape == p["decoded_action"].shape == p["decoded_valid"].shape == (4, 6)
assert all(p[key].isfinite().all() for key in ("video", "action", "decoded_action"))
assert p["decoded_valid"].all()
print("Four valid six-dimensional actions")
PY
```

A bundle without sampling metadata defaults to 16 uniform Euler steps. Converted and distilled bundles carry their sampling settings. Supply `--video-shift` and `--action-shift` to override the two time grids independently. `--bf16` selects BF16 denoiser weights. On CUDA, `--multistream ffn` overlaps feed-forward work, `--multistream all` also overlaps attention preparation and output projections, and `--async-io` stages transfers in pinned memory. `--compile` uses the serial execution mode. For repeated observations, load `RawPolicy` once and call `predict` on each new window.

### Optional DiT velocity cache

On one GPU, the released **Base** policy enables the cache by default. **Distill** runs all four model forwards by default. Use `--dit-cache` to enable caching or `--no-dit-cache` to disable it on either checkpoint. The default follows the checkpoint’s saved sampling recipe, so overriding `--steps` for a request preserves this choice. The standard cosine similarity thresholds are `0.95` and `0.93`. Set `--dit-cache-threshold` and `--dit-cache-threshold-2` to tune them. Supplying only a primary threshold enables just that threshold.

The cache starts empty for each prediction. From the third real prediction it compares video velocities by cosine similarity. Above the primary threshold, the default refresh interval of four (`--dit-cache-skip-steps 4`) skips up to three subsequent forwards. The secondary interval of two (`--dit-cache-skip-steps-2 2`) skips one. Both video and action velocities are extrapolated from the last two real predictions on the action time grid with `--dit-cache-damping 0.25`. Set damping to zero to reuse the latest velocities.

The four-step Distill policy can skip at most its fourth forward. The solver still runs all four transitions, including noise draws and RTC constraints. Compare decoded actions on a recorded observation with the same seed before choosing thresholds for a robot.

### MXFP8 environment

Use a separate Python environment on a Blackwell GPU host with a CUDA compiler toolchain. Do not inherit system site-packages: FlashInfer's CUTLASS DSL dependency can conflict with an existing FlashAttention installation.

```bash
python3 -m venv /path/to/motubrain-fp8-env
/path/to/motubrain-fp8-env/bin/python -m pip install -e '.[mxfp8]'
/path/to/motubrain-fp8-env/bin/python -m pip check
```

For a policy that uses DA3 geometry features, install `.[geometry,mxfp8]` in that environment instead and provide the matching DA3 weights.

FlashInfer 0.7.5 JIT compiles the SM120 CUTLASS kernels on first use. Use a CUDA compiler toolchain or install the matching prebuilt kernels. Run MXFP8 inference in eager mode.

### Standalone Base and Distill MXFP8 bundles

The standalone MXFP8 format quantizes exactly 255 DiT Linear weights: the four
video projections, three modulation projections, action FFN up projection,
context QKV projection, 23 context FFN up projections, and the geometry
input/KV projections in eight selected layers. All other WAM weights and
every bias retain their source dtype and bytes. DA3, WAN-VAE, and T5Gemma
remain separate assets. The offline weight exporter is maintained separately
from this inference repository.

Each bundle contains `model-mxfp8.safetensors`, `config.json`, `sampling.json`,
and `manifest.json`. The artifact stores E4M3 `qweight` and logical E8M0
`scale` bytes; the CUTLASS scale layout is generated at load time. There is
no BF16 copy of the selected weights. The manifest records the source and
artifact hashes and all tensor keys and dtypes.

Add `--mxfp8` to the normal inference command and pass the bundle directory
to `--model`. When both weight files are present, the default loads
`model.safetensors` and `--mxfp8` selects `model-mxfp8.safetensors`.
In MXFP8 mode, the policy constructs the WAM on
`meta` and loads the MXFP8 tensors directly. Activations are still quantized
for each GEMM at inference time. Base keeps its 30-step Euler recipe, while
Distill keeps its four-step consistency recipe. Use the FlashInfer environment
above for CUTLASS runtime execution. The WAM file is about 24.2 GB before
runtime buffers; on a 32 GB GPU, place the frozen encoders on CPU or a second
GPU with `--encoder-device`. Alternatively, add `--encoder-offload` to run
Wan, T5Gemma and DA3 on CUDA while keeping their idle weights in pinned host
memory (about 18.4 GiB for the release encoders). The DiT stays on its device.
The flag is off by default and requires a CUDA encoder device. With a SGLang
or vLLM-Omni Motubrain adapter that does not forward this option, set
`MOTUBRAIN_ENCODER_OFFLOAD=1` on the server and select a CUDA encoder device.

## Released policy weights

For the native inference CLI, pass the release directory to `--model` and the profile named in the `io_contract` object of its `sampling.json` to `--profile`. Keep any normalization files beside that profile and supply the final encoder text in the observation.

For the RealWorldInference policy server, pass the complete snapshot to `--model`. It selects the profile for a single-embodiment release automatically and checks the weight, action mask and normalization before listening. Send raw task text from the client. For a legacy checkpoint without a contract, pass its known matching profile with `--profile`. RWI logs that it cannot verify the pairing. [RWI server](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/policy_server.py)

For a training snapshot, run `python -m motubrain2.checkpoints.convert` on a compute node and allow space for both copies of the weights.

The converter checks every parameter name and shape and copies the stored tensor bytes. The resulting bundle contains model weights, architecture and sampling settings. A single policy safetensors file can also be passed as `--source`, with the corresponding YAML or native architecture JSON as `--config`. Set the solver, step count and time shifts from the checkpoint's evaluation recipe. For example, an Euler teacher evaluated with video shift 6 and action shift 1 uses `--sampler euler --steps 30 --video-shift 6 --action-shift 1` during conversion. Uniform Euler sampling uses shifts of 1 for both streams.

Inference can also use a single archived safetensors file directly through
`--model` when its architecture config is beside it or one level above its
`ckpts/` directory. Pass the sampler and time shifts for the checkpoint in
the inference command. This path validates weight names and shapes in memory.

For numerical comparisons, match the per-camera latent grids, prompt, observed frames, starting noise, compute precision and solver schedule.

The policy weights contain the WAM parameters. Supply the frozen encoders separately and allocate GPU memory for the WAM, encoders, activations and CUDA runtime. You can place the encoders on another device with `--encoder-device`. The [benchmark checkpoint guide](benchmarks/checkpoints.md) lists release-specific profiles and shows how to convert and run a released student on a recorded observation.

Supply an observation in the [input format below](#bring-your-own-data). The Wan VAE can also load an original local Wan2.2 `.pth` with `--wan-config` pointing to its Diffusers VAE configuration directory. T5Gemma uses the encoder and tokenizer, and DA3 supplies DINO patch tokens from the observed camera views. Each weight download is subject to its upstream terms. [Wan VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/main/vae) · [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Depth Anything 3](https://huggingface.co/depth-anything/DA3-LARGE-1.1)

## Bring your own data

Pass one JSON observation to the inference CLI. Image and video paths are resolved relative to the observation file. A minimal inference observation for the generated tiny profile looks like this.

```json
{
  "instruction": "move the red block right",
  "cameras": {"front": ["observation.png"]}
}
```

| Field | Contents |
| --- | --- |
| `cameras` | For every camera source named in the profile, supply an ordered list of image paths or a video reference such as `{"video":"front.mp4","indices":[0,4,8,12,16]}`. Views must be synchronized. |
| `instruction` | A nonempty text instruction in the recording's language. |
| `state` | The robot state at the observed frame, in controller field order. Required for relative joint and pose fields. |
| `camera_extrinsic` | The calibrated 4 × 4 base-from-camera rigid transform. Required for camera-relative poses. |

The profile sets view order, cropping and resizing, latent horizon, action horizon and controller mapping. With a Wan temporal stride of four, provide `1 + 4 × (observed_frames − 1)` RGB frames per camera. The policy reserves the remaining latent slots for predicted frames. Geometry-conditioned WAMs also require `--da3` and the corresponding DA3 feature layers.

### Sparse episode history

For a policy trained with sparse episode history, set `sparse_history` in the robot profile and pass synchronized episode-indexed observations. For example, `{"video":"episode.mp4","indices":[40]}` selects frame 40 as the current observation. The profile determines which earlier frames are used. Indices before the start of the episode clamp to frame zero. An `images` list covering the full episode can replace `video`. See the [released history profiles and example frame indices](benchmarks/checkpoints.md#sparse-episode-history).

### Robot actions

Live Python callers can pass `rtc=TrainRTC(anchor, future, delay)` to
`RawPolicy.predict()`. The optional anchor is the prior controller waypoint.
`future` holds subsequent controller actions, and `delay` limits how many
action tokens are kept fixed at timestep zero. The anchor supplies the reference
pose for action conversion and decoding. The controller passes FP32 commands and calibration to the codec. Pose transforms use FP64 internally, and the sampler receives a normalized FP32 prefix.

Action fields are listed in **controller order** and have explicit offsets into the WAM's action vector. Use `linear` for absolute scalar channels, `relative` for displacements from the observed state, and `eef_absolute`, `eef_relative` or `eef_camera` for end-effector poses. Controller poses use XYZ and XYZW unit quaternions. The model uses XYZ and a six-dimensional rotation representation. Normalization can use explicit centers/scales or matching per-embodiment quantile statistics. The generated profile uses an identity mapping for six controls.

For the released Base-AgileX-Piper checkpoint, use the [dual-arm joint-space profile](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-qpos.json). It takes 14 controller values in radians and metres. [PiPER deployment guide](agilex-piper.md)

The Cartesian [Songling profile](../motubrain2/data/profiles/songling.json) accepts gripper commands in millimeters and clips them to the calibrated 0–70 mm range. Linear fields can specify `wire_scale` (controller units per model unit) and `wire_clip` (controller-unit bounds). The [Astribot](../motubrain2/data/profiles/astribot.json) and [RoboTwin](../motubrain2/data/profiles/robotwin.json) profiles use their own controller layouts. Supply the calibration and normalization statistics for the chosen robot.

During RTC, model-only coordinates receive the normalized value of a physical zero. Relative coordinates use stepwise bounds, and coordinates listed in `absolute_prediction_only_indices` use global bounds. The default pose decoder recovers the quaternion from its largest component. Set `quaternion_method` to `"signed_sqrt"` when replaying a controller that used signed component-wise square roots.

## Live control with LeRobot

Install the `lerobot` extra in a Python 3.12 environment with the driver for your robot. The bridge loads a LeRobot robot configuration and a controller JSON. The controller maps profile cameras to observation feature names (`camera_map`) and lists all robot command channels in profile wire order (`action_names`). Provide `state_names` and `camera_extrinsic` for profiles using relative state or camera-relative poses. A driver plugin can be registered through `driver_modules`. [LeRobot](https://github.com/huggingface/lerobot)

Run `python -m motubrain2.deployment.lerobot --help` for the policy and controller options. The bridge takes a new observation each round, executes `--execute-prefix` decoded actions at `--fps`, then replans. It supports a single observed frame per camera. Sparse histories currently require episode-indexed recordings or an application that supplies the correct history tensors at the training cadence. Camera calibration, actuator limits, command units and the physical robot driver must match your installation.

For a DA3-conditioned policy on a live robot, use two Python 3.12 environments. DA3 requires NumPy 1.x. Current LeRobot drivers use NumPy 2.x. Start with the policy environment from [Installation](#installation). Create the driver environment on the same Linux host, then start the bridge with the driver's interpreter and pass the policy interpreter through `--policy-python`.

```bash
python3.12 -m venv /tmp/motubrain-driver-env
/tmp/motubrain-policy-env/bin/python -m pip install -e '/tmp/Motubrain-2.0[geometry]'
/tmp/motubrain-driver-env/bin/python -m pip install -e '/tmp/Motubrain-2.0[lerobot]'
```

Install the hardware-specific LeRobot plugin in the driver environment. Use the same WAM, profile and frozen-encoder options as for offline inference. In the live command, supply the calibrated controller JSON with `--controller`, the task instruction with `--instruction`, the control frequency with `--fps`, and `--policy-python /tmp/motubrain-policy-env/bin/python`. The worker loads the policy once and returns controller actions to the driver after each observation. [DA3 package dependencies](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/pyproject.toml) · [LeRobot package dependencies](https://pypi.org/project/lerobot/)
