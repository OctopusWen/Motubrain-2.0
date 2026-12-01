# Run Motubrain 2.0 on AgileX PiPER with SGLang

SGLang serves the Base-AgileX-Piper checkpoint on the GPU host. It takes three RGB views, a task instruction and the current joint state, then returns 24 waypoints for two arms. RealWorldInference (RWI) runs the synchronous joint controller on the robot. A GPU-side bridge connects its WebSocket client to the SGLang HTTP endpoint. [Model](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper) · [Official cookbook](https://github.com/sgl-project/sglang/blob/c006cc6a87aabf70d5bde4b48a6aa531e624ec08/docs/cookbook/vla/GensPI/Motubrain-2.0.mdx) · [SGLang action API](https://github.com/sgl-project/sglang/blob/c006cc6a87aabf70d5bde4b48a6aa531e624ec08/examples/runtime/multimodal/motubrain2.md)

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf) for checkpoint contract support. Use the profile and statistics from the same pinned PiPER snapshot as the weights.

## 1. Prepare the GPU policy

The checkpoint predicts six relative joint coordinates and one absolute gripper width per arm. The decoded wire order is left joints, left gripper, right joints, right gripper. Joint targets are in radians and gripper widths are in metres. The checkpoint-specific profile formats the instruction as plain task text and reads its training normalization from the adjacent file. [PiPER qpos profile](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-qpos.json) · [PiPER action statistics](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-action-stats.json) · [RWI wire units](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/piper/data_wrapper.py)

```text
On the GPU host, install the official SGLang Diffusion checkout (c006cc6a87aa) and the native Motubrain
package with DA3 support. Stage GensPI/Motubrain2.0-Base-AgileX-Piper,
the Wan2.2 video VAE, T5Gemma encoder and tokenizer, and DA3-LARGE-1.1.

Use the linked agilex-piper-qpos.json profile as shipped, with
agilex-piper-action-stats.json in the same directory. Use this profile for
the native reference, the RWI bridge and the SGLang backend.

Set the pipeline JSON fields profile, wan, text_encoder and da3 to the
resolved absolute paths. Use BF16, rtc_enabled=false and
dit_cache_enabled=false for the reference replay. Read sampling.json from
the model bundle and verify 30 Euler steps, video shift 6 and action shift 1.

Start sglang serve with --model-path pointing to the downloaded model directory,
--pipeline-class-name Motubrain2Pipeline, --num-gpus 1, --pipeline-config-path
pointing to that JSON, and --host 127.0.0.1 --port 30000. Inspect
GET /v1/actions/metadata. Check for one observation frame, three camera keys,
a required 14-value state, camera_extrinsic_required=false, and a 24-by-14
decoded action chunk with 55 padded model coordinates.
```

The upstream integration replayed a 16-coordinate PiPER profile. Use the 14-coordinate joint profile above when comparing against this checkpoint on your hardware.

Before replay, run `python -m policy.check_backend_contract sglang` in the backend environment with `--model` pointing to the model directory and `--contract` pointing to the snapshot’s `sampling.json`. Pass the serving pipeline JSON with `--config`. [RealWorldInference backend checks](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/docs/motubrain2-backends.md)

## 2. Replay one recorded observation

Use synchronized RGB images and a time-matched 14-value state from the same PiPER setup. The profile converts gripper widths between model units and wire metres during decoding. The HTTP client passes them through in wire units.

```text
With the robot client idle, send a recorded sample to POST /v1/actions/generations.
Use its original task text as input.task, without an embodiment or action-layout
suffix. In input.observation supply the images head_camera, left_camera and
right_camera, and the 14-value state. Omit camera_extrinsic.
Set parameters.seed=42 and parameters.return_native_outputs=true.

Decode extras.native_outputs as base64 safetensors. Require decoded_action
to contain 24 by 14 finite values and decoded_valid to be a same-shaped,
all-true boolean mask. The grippers occupy columns 6 and 13 (zero-based).
Compare the decoded actions against native Motubrain using the same recording,
prompt, weights, statistics, seed and cache setting. Report the maximum
absolute difference and any mask mismatch.
```

## 3. Connect the PiPER client

For live control, set `binary_gripper=True` in the `qpos_sync_pt3` preset used by the launcher on this robot. The controller binarizes both gripper widths after interpolation. Keep the decoded widths in metres when comparing policy outputs.

The standard RWI client preset uses synchronous qpos control for both arms, with 7 Hz waypoints and a 50 Hz controller. The RWI-to-SGLang bridge runs on the GPU host. [PiPER client preset](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/configs/robots/piper/qpos_sync_pt3.py) · [SGLang bridge example for Astribot](astribot-s1.md#2-connect-rwi-to-the-sglang-action-endpoint)

```text
Configure a GPU-side RWI protocol-v1 bridge for the PiPER profile above.
Forward the task text once, the three camera images and the joint state.
Validate a finite [24, 14] decoded action with an all-true mask. Return it in
the RWI Action with the original observation timestamp. Omit the S1 bridge's
camera calibration, 25-D checks and S1 instruction template. First replay the
recorded observation through this bridge and compare it with the direct HTTP
result at the same seed.

On the robot host, source the PiPER ROS 2 workspace. Check fresh feedback
from both arms and all three cameras with the client idle. Point RWI_POLICY_URL
at the bridge through the SSH tunnel and verify a protocol-v1 hello/ready
handshake. After the operator supplies a task and clears the robot to move,
set RWI_INSTRUCTION to the exact task text. Run ./run_slave.sh piper/qpos_sync_pt3
from the RWI checkout. Monitor the operation and stop the client on completion,
loss of feedback or the operator's stop signal.
```
