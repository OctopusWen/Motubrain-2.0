# Run Motubrain 2.0 on AgileX PiPER

The Base-AgileX-Piper checkpoint controls two six-joint arms and their grippers. From three RGB views, the current joint state and a task instruction, it predicts a chunk of 24 waypoints. Each waypoint contains **14 controller values**. [Released weights](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper) · [Sampling settings](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/sampling.json)

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf) for checkpoint contract support. Use the profile and statistics from the same pinned PiPER snapshot as the weights.

## 1. Replay a recorded observation

Use the [PiPER joint-space profile](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-qpos.json) and keep its [action normalization statistics](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper/blob/main/agilex-piper-action-stats.json) beside it. The weights predict joint offsets from the observed pose and absolute gripper openings. The decoder turns each joint offset into a target angle using the **same observed pose** for the whole chunk.

| Input or output | Format |
| --- | --- |
| Task | The original task text, without a robot description or prompt prefix |
| Cameras | One synchronized RGB frame each from `head_camera`, `left_camera` and `right_camera` |
| State and decoded waypoint | Left joints 1–6 (radians), left gripper opening (metres), right joints 1–6 (radians), right gripper opening (metres) |
| Sampler | BF16, 30 Euler steps, video shift 6, action shift 1, RTC off |

**GPU agent prompt**

```text
Replay one recorded observation using GensPI/Motubrain2.0-Base-AgileX-Piper.
Use python -m motubrain2.inference with the PiPER joint-space profile linked above,
the matching Wan VAE, T5Gemma and DA3, --bf16, and the bundle's sampling settings.
Pass the recording with --input and save the prediction with --output.

Check that decoded_action and decoded_valid both have shape [24, 14], with
finite values and a true mask throughout. Compare the decoded joint targets
with the measured angles and the recorded next command in radians. Check the
two grippers in metres (0–0.07). Report the results and saved prediction path.
```

The three camera views condition the policy. Joint decoding uses the measured joint state and requires no camera extrinsic. [Installation](usage.md#installation) · [Observation format](usage.md#bring-your-own-data)

## 2. Start the policy and prepare the robot

For live control, set `binary_gripper=True` in the `qpos_sync_pt3` preset used by the launcher on this robot. The controller binarizes both gripper widths after interpolation. Keep the decoded widths in metres when comparing policy outputs.

The GPU runs the native policy through RealWorldInference. On the robot, the supplied synchronous PiPER QPOS client reads the cameras and joint feedback and executes the returned targets. [Policy server](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/policy_server.py) · [PiPER client configuration](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/configs/robots/piper/qpos_sync_pt3.py)

```text
On the GPU host, run python -m policy.policy_server from RealWorldInference.
Pass the complete PiPER snapshot directory to --model and use the encoder options
from replay. RWI checks the profile and normalization against the io_contract object in sampling.json.
Confirm that sampling.json selects 30 Euler steps, video shift 6 and action shift 1.

On the robot, source its ROS 2 workspace and check fresh joint and gripper
feedback from both arms and one fresh RGB frame from each camera. Connect to
the policy endpoint through the deployment's SSH tunnel. With command publishing
disabled, replay the recorded request through the server and compare all 14
decoded channels with the offline result using the same seed and cache settings.
```

## 3. Execute one task

Use the task text as recorded during fine-tuning. Examples include “将桌面四色积木叠成积木柱”, “把桌面散放木签收入金属筒” and “把桌上两只杯子挂上木制杯架”.

```text
Once the checks pass, ask the operator for the task and confirmation that both
arms are ready. Set RWI_INSTRUCTION to the chosen task text and start the
piper/qpos_sync_pt3 client with the RealWorldInference slave launcher.
Monitor joint and gripper feedback, stop on completion or loss of feedback,
and report the observed outcome.
```
