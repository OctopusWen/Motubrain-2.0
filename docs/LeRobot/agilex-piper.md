# Run Motubrain 2.0 on AgileX PiPER with LeRobot

The **Base-AgileX-Piper** checkpoint controls two six-joint arms and their grippers. The policy reads three synchronized RGB images, the current joint and gripper state, and the task instruction. It predicts relative joint angles and absolute gripper openings over **24 waypoints** using **30 Euler steps**. The decoder adds the observed joint positions to produce absolute joint targets for the robot. [Model weights](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper) · [LeRobot exporter](https://github.com/huggingface/lerobot/blob/3ca8bb1f6c89a3a4dd35a707b86520ef4d6b5691/src/lerobot/policies/motubrain2/export.py)

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf) for checkpoint contract support. Use the profile and statistics from the same pinned PiPER snapshot as the weights.

## 1. Export the policy on the GPU host

Keep the [PiPER joint-space profile](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-qpos.json) and its [action statistics](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-action-stats.json) in the same directory. The exporter reads the statistics relative to the profile and copies both into the LeRobot bundle.

```text
Fetch refs/pull/5568/head from https://github.com/huggingface/lerobot.git.
Install LeRobot at revision 3ca8bb1f6c89a3a4dd35a707b86520ef4d6b5691
with the motubrain2 extra. Download the BF16 GensPI/Motubrain2.0-Base-AgileX-Piper
snapshot and record its revision. Stage the Wan 2.2 VAE, T5Gemma and DA3 Large assets.

Use the two linked JSON files as supplied. The profile selects left joints 0–5,
left gripper 16, right joints 17–22 and right gripper 33 in the model. It uses
the cobot_magic training statistics and conditions on the task instruction alone.

Run lerobot-export-motubrain2 with --checkpoint pointing to the BF16 weights,
--robot-profile to agilex-piper-qpos.json, --assets to the encoder assets and
--output to a new directory. Read back the 14-value state and action width,
24-waypoint horizon, Euler sampler, 30 steps and video/action shifts of 6/1.
```

Before replay, run `python -m policy.check_backend_contract lerobot` in the backend environment with `--model` pointing to the exported LeRobot directory and `--contract` pointing to the snapshot’s `sampling.json`. [RealWorldInference backend checks](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/docs/motubrain2-backends.md)

## 2. Replay one recorded observation

Each waypoint is ordered as six left joint angles, left gripper opening, six right joint angles and right gripper opening. Joint positions are in radians and gripper openings in metres on the RWI interface. The generic LeRobot export declares a camera-extrinsic feature, but joint-space decoding only needs the current joint state. [LeRobot controller decoding](https://github.com/huggingface/lerobot/blob/3ca8bb1f6c89a3a4dd35a707b86520ef4d6b5691/src/lerobot/policies/motubrain2/modeling_motubrain2.py)

```text
Load the export using Motubrain2Policy.from_pretrained. Replay one recorded PiPER
observation with its original task text as the sole task string. Supply batched RGB
images in observation.images.head_camera, observation.images.left_camera and
observation.images.right_camera and the [1,14] observation.state in controller order.
Omit the camera extrinsic. Call predict_chunk_outputs with seed=0 and no previous chunk.

Verify that decoded_action is finite and shaped [1,24,14], that decoded_valid has
the same shape and is true throughout, and that the two gripper columns are in
0–0.07 m. Check the first joint targets against the recorded robot state and the
rig's joint limits. Report the model revision and first waypoint. Keep replay offline.
```

## 3. Connect the PiPER client

For live control, set `binary_gripper=True` in the `qpos_sync_pt3` preset used by the launcher on this robot. The controller binarizes both gripper widths after interpolation. Keep the decoded widths in metres when comparing policy outputs.

Use the shipped synchronous PiPER joint client. Its GPU-side WebSocket bridge must wrap the **exported LeRobot policy** and use the same checkpoint-specific profile as the replay. [PiPER client preset](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/configs/robots/piper/qpos_sync_pt3.py) · [RWI policy adapter](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/policies/motubrain2/policy.py)

```text
On the GPU host, connect RWI's direct WebSocket server to the loaded LeRobot policy.
Use the task string as received, both arms' current state and the three RGB views.
Return decoded_action[0] as 24 by 14 float32 values after checking decoded_valid.
With actuator publishing disabled, replay the same observation and seed through the
bridge and compare the resulting waypoints with step 2.

On the PiPER host, source the robot's ROS 2 workspace, check fresh feedback from both
arms and all three cameras, and connect the RWI piper/qpos_sync_pt3 client to the
verified policy endpoint. Use synchronous execution with RTC off. For a live task,
send the operator's exact instruction and monitor joint positions and gripper widths.
```
