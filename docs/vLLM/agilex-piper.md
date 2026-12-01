# Run Motubrain2.0-Base-AgileX-Piper with vLLM-Omni

The GPU host serves the PiPER policy over vLLM-Omni’s Motubrain WebSocket. For each observation it predicts 24 waypoints for a dual-arm PiPER. Each waypoint contains six left joint angles, the left gripper opening, six right joint angles and the right gripper opening. RealWorldInference (RWI) provides the synchronous joint-position client. An adapter on the GPU host translates RWI requests into Motubrain WebSocket messages. [vLLM-Omni serving guide](https://github.com/vllm-project/vllm-omni/blob/dcfaf263cee69632a96ece5522e5142899d7c025/docs/models/motubrain2/deployment.md) · [PiPER client](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/configs/robots/piper/qpos_sync_pt3.py)

The upstream recipe covers Astribot S1 and RoboTwin. This guide configures the Motubrain worker for PiPER and checks its joint-space output against a recorded observation before deployment.

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf) for checkpoint contract support. Use the profile and statistics from the same pinned PiPER snapshot as the weights.

## Preparation

- **GPU host.** Stage the [PiPER checkpoint](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper), the matching Wan2.2 VAE, T5Gemma text encoder and DA3 geometry encoder. The repository provides the checkpoint’s [PiPER joint-position profile](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-qpos.json) and [action normalization statistics](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-action-stats.json).
- **Robot host.** Use the PiPER ROS 2 workspace with both arms’ drivers, both grippers and all three RGB cameras. The controller uses radians for joints and metres for gripper openings. [PiPER data wrapper](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/piper/data_wrapper.py)

## 1. Start the GPU policy

```text
Install the official vLLM-Omni checkout (dcfaf263cee6) and the native
Motubrain runtime. Prepare the Omni serving directory with the checkpoint
as its native policy. Set model_config.profile to agilex-piper-qpos.json inside the snapshot.
The profile resolves its adjacent statistics. Load
BF16 with the bundle's 30-step Euler sampler, video shift 6 and action shift 1.
Use synchronous execution with RTC disabled.

Create a PiPER overlay for the single-worker Motubrain deployment. Under
model_config.motubrain2_metadata, set camera_sources to head_camera,
left_camera, right_camera in that order, action_space to joint_position,
action_horizon to 24 and action_dim to 14. Start the listener on loopback and
connect to ws://127.0.0.1:8000/v1/realtime/robot/motubrain2. Confirm the initial
MessagePack metadata, model revision and sampling settings.
```

Before replay, run `python -m policy.check_backend_contract vllm` in the backend environment with `--model` pointing to the Omni serving directory and `--contract` pointing to the snapshot’s `sampling.json`. Pass the serving deploy YAML with `--config`. [RealWorldInference backend checks](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/docs/motubrain2-backends.md)

## 2. Replay a recorded observation

```text
Use synchronized head, left-wrist and right-wrist RGB frames, the capture-time
14D state, and the recording's original task text. Pass the task text verbatim
in the WebSocket request’s prompt field. Joint deltas are decoded relative to the observed joint
angles. Gripper targets are absolute. Both the state and the decoded actions
use radians and metres. The joint decoder needs no camera extrinsic.

Send the recording to the Motubrain WebSocket endpoint with an explicit seed and return_native_outputs
enabled. Require a finite float32 decoded_action of shape [24, 14], with
decoded_valid true for all coordinates. Compare it with native Motubrain
using the same images, state, prompt, normalization, sampler and seed. Report
joint differences in radians and gripper differences in metres.
```

## 3. Connect the physical robot

For live control, set `binary_gripper=True` in the `qpos_sync_pt3` preset used by the launcher on this robot. The controller binarizes both gripper widths after interpolation. Keep the decoded widths in metres when comparing policy outputs.

```text
Use the RWI PiPER qpos_sync_pt3 client preset. On the GPU host, configure
the site's RWI-to-Motubrain WebSocket adapter or implement it with RWI's custom policy
interface linked below. Pass the robot's instruction verbatim, send one RGB
frame per camera with the 14D joint/gripper state, and return the decoded chunk
with the observation's timestamp. Exercise that path with the same recording
and the motion client idle. Check the left and right grippers at zero-based
indices 6 and 13 and confirm both openings stay in metres across the bridge.

If the RWI-to-Motubrain WebSocket adapter is unavailable, report that the robot-facing
connection still needs to be commissioned. Once replay and fresh ROS
feedback are verified, ask the operator for the task and readiness
confirmation. Run one supervised rollout and report the observed outcome.
```

For the GPU adapter, use the [RWI custom policy interface](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/serve_policy.py). For a direct Motubrain WebSocket client, use the [official request and response examples](https://github.com/vllm-project/vllm-omni/blob/dcfaf263cee69632a96ece5522e5142899d7c025/docs/models/motubrain2/deployment.md).
