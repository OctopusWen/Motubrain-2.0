<p align="center">
  <img src="docs/assets/motubrain-wordmark.png" width="420" alt="Motubrain">
</p>
<h3 align="center">Motubrain 2.0: An Agentic World Action Model with Aligned and Scaled Data</h3>
<p align="center">
  <a href="https://www.motubrain.cn/en/blog/motubrain-2/"><img src="https://img.shields.io/badge/Blog-Motubrain%202.0-237a73?style=flat" alt="Motubrain 2.0 blog post"></a>
  <a href="https://www.motubrain.com/assets/motubrain-2-tech-report.pdf"><img src="https://img.shields.io/badge/Technical%20Report-PDF-c34545?style=flat" alt="Technical Report (PDF)"></a>
  <a href="https://huggingface.co/collections/GensPI/motubrain-20" title="Find Motubrain 2.0 on Hugging Face"><img src="https://img.shields.io/badge/Model-Hugging%20Face-d6a900?style=flat&amp;logo=huggingface" alt="Hugging Face models"></a>
  <a href="https://www.modelscope.cn/collections/GensPI/Motubrain-20" title="Find Motubrain 2.0 on ModelScope"><img src="https://img.shields.io/badge/Model-ModelScope-87249a?style=flat&amp;logo=modelscope" alt="ModelScope models"></a>
  <a href="https://www.motubrain.com/"><img src="docs/assets/badge-website.svg" alt="Motubrain Homepage"></a>
  <a href="https://www.motubrain.com/motubrain2.0-live/" title="Training Livestream Replay"><img src="docs/assets/badge-live.svg" alt="Training Livestream Replay"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-72a728?style=flat" alt="CC BY-NC-SA 4.0 license"></a>
  <br><sub><a href="#overview">Overview</a> · <a href="#news">News</a> · <a href="#quickstart">Quickstart</a> · <a href="#model">Model</a> · <a href="#results">Results</a> · <a href="#citation">Citation</a></sub>
</p>

<p align="center">
  <a href="docs/assets/motubrain-overview.jpg"><img src="docs/assets/motubrain-overview.jpg" width="100%" alt="Motubrain 2.0 overview showing the pretraining data, the world–action model, how the planner uses it on a robot, and how execution traces guide tool and skill updates."></a>
</p>

## Overview

Motubrain 2.0 is a **20-billion-parameter world–action model (WAM)** for language-guided robot manipulation.

- **Architecture.** The model jointly predicts future camera views and robot actions. Action tokens attend to video, language, and selected geometry features. The video–language stream evolves independently of the action tokens, and the robot can act without decoding the predicted frames.
- **Data scale.** Roughly **500,000 hours of embodied data** bring together first-person human video, handheld gripper demonstrations, and robot teleoperation. The report separately estimates **2 million hours** of base-model training data, including internet video.
- **Agentic control.** Motubrain-Harness uses the WAM as a manipulation skill, chooses tools for other steps, and checks the outcome through the cameras. Robot execution traces guide revisions to shared tools and instructions while the model weights stay fixed.

## News

- **2026-12-07** · Released **Motubrain2.0-ICL-Distill** (Entangle), our four-step distilled human-video in-context world–action checkpoint and inference pipeline on the shared 20B WAM backbone. [Inference guide](docs/entangle.md) · [Blog](https://www.motubrain.com/en/blog/entangle/) · [arXiv](https://arxiv.org/abs/2611.28732) · [Checkpoint](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill)
- **2026-12-01** · Motubrain 2.0 policy serving is now on the main branches of [SGLang Diffusion](https://github.com/sgl-project/sglang/pull/53535) and [vLLM-Omni](https://github.com/vllm-project/vllm-omni/pull/11286). Nano-Base runs on the native Motubrain backend and is not yet supported by either integration.
- **2026-12-01** · We have released the Motubrain 2.0 inference code and model weights. [Inference guide](docs/usage.md)

## Quickstart

For the code to run Motubrain on a physical robot, see [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference).

Choose your robot and inference backend. The AgileX PiPER guides use the Base-AgileX-Piper joint-space policy. Each waypoint carries six joint targets and one gripper opening per arm.

| Backend | Astribot S1 | AgileX PiPER |
| --- | --- | --- |
| Native Motubrain | [Distill](docs/astribot-s1.md) · [Nano-Base](docs/Nano/astribot-s1.md) · [ICL-Distill](docs/entangle.md) | [PiPER guide](docs/agilex-piper.md) |
| [SGLang](https://github.com/sgl-project/sglang/blob/c006cc6a87aabf70d5bde4b48a6aa531e624ec08/docs/cookbook/vla/GensPI/Motubrain-2.0.mdx) | [S1 guide](docs/SGLang/astribot-s1.md) | [PiPER guide](docs/SGLang/agilex-piper.md) |
| LeRobot | [S1 guide](docs/LeRobot/astribot-s1.md) | [PiPER guide](docs/LeRobot/agilex-piper.md) |
| [vLLM-Omni](https://github.com/vllm-project/vllm-omni/blob/dcfaf263cee69632a96ece5522e5142899d7c025/docs/models/motubrain2/deployment.md) | [S1 guide](docs/vLLM/astribot-s1.md) | [PiPER guide](docs/vLLM/agilex-piper.md) |

For RealWorldInference deployments, use the weights, `sampling.json` (including its `io_contract`), profile and any normalization statistics from one pinned model snapshot. Send the plain task instruction from the robot. The GPU adapter applies the checkpoint’s template once.

### Run on Astribot S1

Choose the GPU backend you want to run. Copy its prompt into Codex or Claude Code on a machine with SSH access to both hosts and read access to the selected repositories. Replace the two host placeholders with your SSH logins or aliases.

<details open>
<summary><strong>Native Motubrain</strong> · Copy deployment prompt</summary>

[Open the Native Motubrain setup guide](docs/astribot-s1.md)

```text
GPU host: <enter your GPU host's SSH login or alias>
Astribot S1 host: <enter your robot's SSH login or alias>

Read the Native Motubrain setup guide on main:
https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/astribot-s1.md
If it returns 404 or cannot be opened, use the configured GitHub SSH key on the
machine running this agent to read the same guide from main.

Start the native Motubrain2.0-Distill policy server
on my GPU host. Install or reuse the RealWorldInference client on my S1. Verify the
SSH tunnel, all three cameras and fresh robot state while the motion client is idle.
When the checks pass, ask me to confirm the robot is ready to move and the emergency
stop is within reach. Wait for my confirmation, then ask exactly:
“What would you like the robot to do?”
Wait for my task before starting the client. Follow the guide and speak to me in English.
```

</details>

<details>
<summary><strong>SGLang</strong> · Copy deployment prompt</summary>

[Open the SGLang setup guide](docs/SGLang/astribot-s1.md)

```text
GPU host: <enter your GPU host's SSH login or alias>
Astribot S1 host: <enter your robot's SSH login or alias>

Read the SGLang setup guide on main:
https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/SGLang/astribot-s1.md
If it returns 404 or cannot be opened, use the configured GitHub SSH key on the
machine running this agent to read the same guide from main.

Serve Motubrain2.0-Distill through SGLang and its RealWorldInference adapter
on my GPU host. Install or reuse the RealWorldInference client on my S1. Verify the
SSH tunnel, all three cameras and fresh robot state while the motion client is idle.
When the checks pass, ask me to confirm the robot is ready to move and the emergency
stop is within reach. Wait for my confirmation, then ask exactly:
“What would you like the robot to do?”
Wait for my task before starting the client. Follow the guide and speak to me in English.
```

</details>

<details>
<summary><strong>LeRobot</strong> · Copy deployment prompt</summary>

[Open the LeRobot setup guide](docs/LeRobot/astribot-s1.md)

```text
GPU host: <enter your GPU host's SSH login or alias>
Astribot S1 host: <enter your robot's SSH login or alias>

Read the LeRobot setup guide on main:
https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/LeRobot/astribot-s1.md
If it returns 404 or cannot be opened, use the configured GitHub SSH key on the
machine running this agent to read the same guide from main.

Load the exported Motubrain2.0-Distill LeRobot policy and serve it through RealWorldInference
on my GPU host. Install or reuse the RealWorldInference client on my S1. Verify the
SSH tunnel, all three cameras and fresh robot state while the motion client is idle.
When the checks pass, ask me to confirm the robot is ready to move and the emergency
stop is within reach. Wait for my confirmation, then ask exactly:
“What would you like the robot to do?”
Wait for my task before starting the client. Follow the guide and speak to me in English.
```

</details>

<details>
<summary><strong>vLLM-Omni</strong> · Copy deployment prompt</summary>

[Open the vLLM-Omni setup guide](docs/vLLM/astribot-s1.md)

```text
GPU host: <enter your GPU host's SSH login or alias>
Astribot S1 host: <enter your robot's SSH login or alias>

Read the vLLM-Omni setup guide on main:
https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/vLLM/astribot-s1.md
If it returns 404 or cannot be opened, use the configured GitHub SSH key on the
machine running this agent to read the same guide from main.

Serve Motubrain2.0-Distill through vLLM-Omni and its RealWorldInference adapter
on my GPU host. Install or reuse the RealWorldInference client on my S1. Verify the
SSH tunnel, all three cameras and fresh robot state while the motion client is idle.
When the checks pass, ask me to confirm the robot is ready to move and the emergency
stop is within reach. Wait for my confirmation, then ask exactly:
“What would you like the robot to do?”
Wait for my task before starting the client. Follow the guide and speak to me in English.
```

</details>

### Checkpoint inputs, outputs and supported embodiments

**Nano-Base** is the 8.33B-parameter checkpoint for Astribot S1. It takes RGB images from the head and both wrist cameras, the 25D robot state, head-camera extrinsics, and the same three-line Chinese instruction template as Base. Each observation produces a chunk of 24 waypoints with 25 controller channels per waypoint. [Nano-Base on Hugging Face](https://huggingface.co/GensPI/Motubrain2.0-Nano-Base) · [Astribot S1 setup](docs/Nano/astribot-s1.md)

**ICL-Distill** (Entangle) is the four-step distilled human-video in-context checkpoint on the 20B backbone for Astribot S1. Instead of a text prompt, it takes a sliding human demonstration video window (default 13 frames at 5 Hz), the current head and wrist cameras (composed into a 3-view collage), the 23D robot state, and head-camera extrinsics, outputting 24 waypoints with 23 controller channels and an optional Adaptive Horizon prefix (`6–24` steps). [ICL-Distill on Hugging Face](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill) · [Entangle guide](docs/entangle.md) · [Blog](https://www.motubrain.com/en/blog/entangle/) · [arXiv](https://arxiv.org/abs/2611.28732)

Action shapes are **steps × channels** per observation. Each checkpoint links to its Hugging Face model card with the exact prompt template and action mask.

| Checkpoint and embodiment | Decoded output |
| --- | --- |
| [Base](https://huggingface.co/GensPI/Motubrain2.0-Base) · [Distill](https://huggingface.co/GensPI/Motubrain2.0-Distill)<br>Astribot S1 (zero-shot) | `24 × 25` Torso and hand poses, head joints and grippers.<br>Binarize both grippers before execution. |
| [Base-AgileX-Piper](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper)<br>AgileX PiPER (zero-shot)<br>Overhead camera 50 cm from base | `24 × 14` Joint and gripper targets per arm.<br>Binarize both grippers before execution. |
| [SFT-Astribot-S1-4tasks](https://huggingface.co/GensPI/Motubrain2.0-SFT-Astribot-S1-4tasks)<br>Astribot S1 | `24 × 25` Torso and hand poses, grippers. Head joints hold position.<br>Real-time chunking (RTC) is required. |
| [Nano-Base](https://huggingface.co/GensPI/Motubrain2.0-Nano-Base)<br>Astribot S1 · 8.33B parameters<br>Uses the same three-line Chinese prompt template as Base. | `24 × 25` Torso and hand poses, head joints and grippers.<br>Binarize both grippers before execution. |
| [ICL-Distill](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill)<br>Astribot S1 (zero-shot) · 20B · 4 consistency steps<br>Conditioned on a single human demonstration video (`t_offset` 3D RoPE). | `24 × 23` Torso and hand poses and grippers at 10 Hz.<br>Supports optional Adaptive Horizon (`6–24` steps). |
| [RoboCasa365](https://huggingface.co/GensPI/Motubrain2.0-RoboCasa365)<br>PandaOmron (RoboCasa365 simulation) | `72 × 12` Base, torso, control mode, end-effector deltas and gripper. |
| [RoboDojo](https://huggingface.co/GensPI/Motubrain2.0-RoboDojo)<br>Dual-arm ARX X5 (RoboDojo simulation) | `32 × 14` Absolute joint targets and gripper per arm. |
| [RoboTwin2.0](https://huggingface.co/GensPI/Motubrain2.0-RoboTwin2.0)<br>Dual-arm ALOHA AgileX<br>RoboTwin 2.0 simulation | `24 × 16` Pose (XYZ, XYZW) and gripper per arm. |
| [EBench](https://huggingface.co/GensPI/Motubrain2.0-EBench)<br>ARX Lift2 (GenManip simulation) | `36 × 19` Arm poses and grippers, chassis XY deltas (yaw locked).<br>Convert XYZW to WXYZ for GenManip. |
| [VLABench](https://huggingface.co/GensPI/Motubrain2.0-VLABench)<br>Franka Panda (VLABench simulation) | `12 × 8` Hand pose and gripper.<br>Convert the pose to world coordinates and the quaternion to WXYZ. |
| [LIBERO-Plus](https://huggingface.co/GensPI/Motubrain2.0-LIBERO-Plus)<br>Franka Panda (LIBERO-Plus simulation) | `24 × 7` IW0-normalized pose deltas and gripper.<br>Convert for simulation, execute 12 steps, then reobserve and replan. |

<details>
<summary>Camera inputs, robot state, instruction format and DiT actions</summary>

| Checkpoint | RGB inputs and robot state | Instruction | DiT action (active channels) |
| --- | --- | --- | --- |
| [Base](https://huggingface.co/GensPI/Motubrain2.0-Base) · [Distill](https://huggingface.co/GensPI/Motubrain2.0-Distill) | Head and both wrists.<br>25D robot state and head-camera extrinsics. | 3-line Chinese | `24 × 55` (52/55) |
| [Nano-Base](https://huggingface.co/GensPI/Motubrain2.0-Nano-Base) | Head and both wrists.<br>25D robot state and head-camera extrinsics. | 3-line Chinese (same as Base) | `24 × 55` (52/55) |
| [ICL-Distill](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill) | Human demonstration window (5 Hz) + stitched head and both wrists.<br>23D robot state and head-camera extrinsics. | Bundled pad embedding (`pad_caption.safetensors`, no T5Gemma needed) | `24 × 55` (29/55) |
| [Base-AgileX-Piper](https://huggingface.co/GensPI/Motubrain2.0-Base-AgileX-Piper) | Overhead and both wrists.<br>14D joint and gripper state. | Plain text | `24 × 55` (14/55) |
| [SFT-Astribot-S1-4tasks](https://huggingface.co/GensPI/Motubrain2.0-SFT-Astribot-S1-4tasks) | Head and both wrists.<br>25D robot state and head-camera extrinsics. | 3-line Chinese | `24 × 55` (29/55) |
| [RoboCasa365](https://huggingface.co/GensPI/Motubrain2.0-RoboCasa365) | Left external, eye-in-hand and right external (+5 history).<br>16D gripper, end-effector and base state. | Plain text | `72 × 12` (12/12) |
| [RoboDojo](https://huggingface.co/GensPI/Motubrain2.0-RoboDojo) | Overhead and both wrists (+9 history).<br>14D joint and gripper state. | 3-line Chinese (ARX X5 layout) | `32 × 55` (32/55) |
| [RoboTwin2.0](https://huggingface.co/GensPI/Motubrain2.0-RoboTwin2.0) | Overhead and both wrists.<br>16D pose and gripper state and head-camera extrinsics. | Plain text | `24 × 55` (20/55) |
| [EBench](https://huggingface.co/GensPI/Motubrain2.0-EBench) | Left, overlook, right and top (+5 history).<br>19D dual-arm and chassis state. | Plain text | `36 × 55` (22/55) |
| [VLABench](https://huggingface.co/GensPI/Motubrain2.0-VLABench) | High, external (`cam_external_1`) and right wrist.<br>8D evaluation state. Absolute pose decoding needs no reference state. | Plain text | `12 × 55` (10/55) |
| [LIBERO-Plus](https://huggingface.co/GensPI/Motubrain2.0-LIBERO-Plus) | External and right wrist, both 512 × 512 (+5 history).<br>No robot state. | Plain text | `24 × 7` (7/7) |

Each camera supplies one current RGB image. **+5 history** adds the episode’s first frame and four earlier frames spaced 3 frames apart per camera. **+9 history** adds the first frame and eight earlier frames spaced 16 frames apart. Camera extrinsics are 4 × 4 camera-to-base transforms.

The native policy returns `video` (video latents), `action` (DiT action), `decoded_action` (the decoded chunk above) and `decoded_valid` (a Boolean mask with the same shape as the decoded chunk).

</details>

### Reproduce a benchmark

The [benchmark guides](docs/benchmarks/README.md) cover simulator setup, rollout commands, scoring and reported results.

[Inference guide](docs/usage.md) · [Released weights](https://huggingface.co/collections/GensPI/motubrain-20) · [Robot observations and profiles](docs/usage.md#bring-your-own-data) · [Live control with LeRobot](docs/usage.md#live-control-with-lerobot)

Explore the [WAM architecture](motubrain2/model), [inference pipeline](motubrain2/inference), and [robot deployment](motubrain2/deployment).

## Model

### Architecture and parameters

<p align="center">
  <a href="docs/assets/wam-architecture.png"><img src="docs/assets/wam-architecture.png" width="100%" alt="Report Figure 4. Head and wrist cameras are encoded separately. The action stream reads video, language, and geometry. Two heads predict future camera views and robot actions."></a>
</p>

A **Vidu** video generator supplies the visual and language features. A new action pathway learns to read these features and, at selected layers, geometry from a frozen Depth Anything 3 encoder. The robot can execute the action sequence without decoding the predicted frames.

| Backbone | Transformer layers | Action representation |
| :--- | :--- | :--- |
| 20B parameters | 24 layers. Actions attend to video and language in layers 7–24. | 55 coordinates shared across embodiments, masked to each robot’s valid controls |
| Nano-Base (8.33B parameters) | 26 layers. Actions attend to video and language in layers 7–26. | 55 coordinates, 52 active for Astribot S1 |

**Motubrain2.0-ICL-Distill (Entangle)** conditions actions on a reference video. At deployment, this four-step distilled variant places a sliding human demonstration window and the robot’s stitched 3-view observations in temporal order (`+F_c` temporal-offset 3D RoPE with action tokens anchored at `π_A(k) = F_c + k / ρ`), predicts future robot views and a 24-step action chunk in 4 consistency steps, and replans online after executing a prefix (with optional Adaptive Horizon truncation). [Entangle guide](docs/entangle.md) · [Blog](https://www.motubrain.com/en/blog/entangle/) · [arXiv](https://arxiv.org/abs/2611.28732) · [Checkpoint](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill) · [Project website](https://entangle-robotics.github.io/)

### Data

Motubrain 2.0 draws on roughly **2.5 million hours of data**. About **2 million hours** come from base-model pretraining data, including internet video. The **500,000 hours of embodied data** span roughly 35 million episodes. By duration, about 77% is first-person human video, 18% is multi-view footage from the Universal Manipulation Interface (UMI), and 5% is robot teleoperation.

Video-only windows train the model to predict how the scene changes. In demonstrations, tracked hands provide human motion, UMI records gripper trajectories and opening widths, and teleoperation pairs camera observations with robot controls. These signals map to a shared action space. Only time-aligned, valid action coordinates contribute to the action loss.

<p align="center">
  <a href="docs/assets/embodied-data-pyramid.png"><img src="docs/assets/embodied-data-pyramid.png" width="100%" alt="Report Figure 1. Egocentric human video is the largest part of the roughly 500,000-hour embodied corpus, followed by multi-view UMI and robot teleoperation. Base-model training data are counted separately."></a>
</p>

### Agentic control and RSI

**Motubrain-Harness** can use the WAM for a familiar skill such as opening a drawer, use geometric tools for precise placement, and check fresh camera frames before continuing. **Harness-level recursive self-improvement (RSI)** groups failures across robots and revises shared tool code, skills, and instructions. The vision–language model, WAM weights, and robot runtime stay fixed.

<p align="center">
  <a href="docs/assets/agentic-rsi-fleet.png"><img src="docs/assets/agentic-rsi-fleet.png" width="100%" alt="A vision-language model controls Astribot S1 through 15 skills and 21 MCP tools, including the Motubrain 2.0 action model. The fleet RSI loop uses traces from 13 robots across 18 tasks to diagnose failures, revise tools, skills, and instructions, and deploy the updates."></a>
</p>

## Results

Results are from the technical report draft. [Pretraining](#pretraining) · [Real-robot SFT](#real-robot-sft) · [Benchmarks](#benchmarks) · [Agentic & RSI](#agentic-control-and-rsi-results)

### Pretraining

We evaluated the WAM zero-shot on six Astribot S1 tasks. At each of 19 pretraining checkpoints, the robot acted directly on instructions and observations in 148 valid trials per condition. **Clean** scenes used standard white lighting. **Random** scenes added flashing RGB lights and distractor objects.

<p align="center">
  <a href="docs/assets/astribot-pretraining-task-success.png"><img src="docs/assets/astribot-pretraining-task-success.png" width="100%" alt="Success rates on six Astribot S1 tasks across 19 pretraining checkpoints. Each panel compares clean and randomized scenes."></a>
</p>

*Each panel shows Clean (solid line, circles) and Random (dashed line, diamonds) at all 19 checkpoints. Changing the outcome of one trial changes the whiteboard rate by 5 percentage points and the drawer rate by about 4.17 points.*

<table>
  <thead>
    <tr><th rowspan="2" scope="col">Task</th><th colspan="3" scope="colgroup">Clean</th><th colspan="3" scope="colgroup">Random</th></tr>
    <tr><th scope="col">Success / valid</th><th scope="col">Rate (%)</th><th scope="col">Score</th><th scope="col">Success / valid</th><th scope="col">Rate (%)</th><th scope="col">Score</th></tr>
  </thead>
  <tbody>
    <tr><th align="left" scope="row">Headphone hanging</th><td align="right">18/24</td><td align="right">75.00</td><td align="right">87.50</td><td align="right">15/24</td><td align="right">62.50</td><td align="right">79.17</td></tr>
    <tr><th align="left" scope="row">Whiteboard wiping</th><td align="right">8/20</td><td align="right">40.00</td><td align="right">58.50</td><td align="right">1/20</td><td align="right">5.00</td><td align="right">25.00</td></tr>
    <tr><th align="left" scope="row">Drawer organization</th><td align="right">12/24</td><td align="right">50.00</td><td align="right">55.46</td><td align="right">10/24</td><td align="right">41.67</td><td align="right">51.29</td></tr>
    <tr><th align="left" scope="row">Pick, hand over, and place</th><td align="right">19/36</td><td align="right">52.78</td><td align="right">60.94</td><td align="right">14/36</td><td align="right">38.89</td><td align="right">65.47</td></tr>
    <tr><th align="left" scope="row">Flower insertion</th><td align="right">12/20</td><td align="right">60.00</td><td align="right">65.00</td><td align="right">8/20</td><td align="right">40.00</td><td align="right">62.50</td></tr>
    <tr><th align="left" scope="row">Tableware stacking</th><td align="right">16/24</td><td align="right">66.67</td><td align="right">81.25</td><td align="right">15/24</td><td align="right">62.50</td><td align="right">66.67</td></tr>
    <tr><th align="left" scope="row"><strong>Overall</strong></th><td align="right"><strong>85/148</strong></td><td align="right"><strong>57.41</strong></td><td align="right"><strong>68.11</strong></td><td align="right"><strong>63/148</strong></td><td align="right"><strong>41.76</strong></td><td align="right"><strong>58.35</strong></td></tr>
  </tbody>
</table>

Overall counts sum trials across all six tasks in the final evaluation. Overall success rates and scores give each task equal weight. Scores range from 0 to 100 and allow partial credit.

### Real-robot SFT

**Few-shot adaptation.** Each of seven robot–task pairs on Astribot S1 and AgileX PiPER contributes equally to the mean success rate.

| Fine-tuning demonstrations per task | Clean scenes | Randomized scenes |
| :--- | ---: | ---: |
| 1 | 21.8% | 26.0% |
| 30 | **72.1%** | **71.7%** |

**Multi-task fine-tuning.** In a separate experiment, all five policies trained on the same teleoperation dataset. Columns show the percentage of real-robot trials that completed each task.

| Policy | Pour water | Stack cups | Wipe board | Operate drawer |
| :--- | ---: | ---: | ---: | ---: |
| **Motubrain 2.0 WAM** | **45.83%** | **70.83%** | **55.00%** | **91.67%** |
| π₀.₅ | 12.50% | 62.50% | 0.00% | 25.00% |
| VPP2 | 20.83% | 20.83% | 10.00% | 12.50% |
| Xiaomi-Robotics-1 | 4.17% | 58.33% | 15.00% | 25.00% |
| OpenWAM | 0.00% | 29.17% | 0.00% | 4.17% |

<p align="center">
  <a href="docs/assets/wam-real-world-rollouts.webp"><img src="docs/assets/wam-real-world-rollouts.webp" width="100%" alt="Report Figure 9. Five head-camera observations per physical rollout, from left to right. Rows show pouring water, stacking cups, wiping a whiteboard, and operating a drawer."></a>
</p>

<p align="center">
  <a href="docs/assets/real-world-task-performance-by-embodiment.png"><img src="docs/assets/real-world-task-performance-by-embodiment.png" width="100%" alt="Success rate and composite score versus demonstration count for four Astribot S1 tasks and three AgileX PiPER tasks in Clean and Random scenes."></a>
</p>

*In the separate few-shot experiment, each column tracks one robot–task pair as the number of fine-tuning demonstrations increases. Filled markers indicate the peak of each curve.*

### Benchmarks

<p align="center">
  <a href="docs/benchmarks/assets/simulation-benchmarks.png"><img src="docs/benchmarks/assets/simulation-benchmarks.png" width="100%" alt="Task success rates across six simulation benchmarks. Blue bars show Motubrain 2.0-WAM and gray bars show comparison models."></a>
</p>

The chart reports 87.29% on RoboTwin 2.0 and averages four RoboDojo groups (40.91%). The table below reports 87.33% on RoboTwin 2.0 and includes the Open group in the RoboDojo average (32.27%).

| Benchmark | Overall success (%) | Evaluation |
| :--- | ---: | :--- |
| [RoboTwin 2.0](docs/benchmarks/evaluation.md#robotwin-20) | [**87.33**](docs/benchmarks/evaluation.md#robotwin-20) | Four-step student, mean of clean (91.50%) and randomized (83.16%) success on 50 tasks |
| [RoboCasa365](docs/benchmarks/evaluation.md#robocasa365) | [**64.7**](docs/benchmarks/evaluation.md#robocasa365) | Mean across 50 kitchen tasks, each weighted equally |
| [RoboDojo](docs/benchmarks/evaluation.md#robodojo) | [**32.27**](docs/benchmarks/evaluation.md#robodojo) | Four-step CM inference across 42 bimanual tasks and five equally weighted capability groups |
| [LIBERO-Plus](docs/benchmarks/evaluation.md#libero-plus) | [**95.1**](docs/benchmarks/evaluation.md#libero-plus) | Four-step student, 9,538 of 10,030 variants solved |
| [EBench](docs/benchmarks/evaluation.md#ebench) | [**73.5**](docs/benchmarks/evaluation.md#ebench) | 26 tasks, 510 episodes, four camera views |
| [VLABench](docs/benchmarks/evaluation.md#vlabench) | [**67.08**](docs/benchmarks/evaluation.md#vlabench) | Four-step student, task- and group-averaged success across 10 tasks, five groups and 2,460 fixed scenes |

RoboCasa365 and RoboDojo report means over three evaluation seeds.

### Agentic control and RSI results

**Agentic control.** Each tabletop task had eight matched trials per setting. Four of the six tasks used commands covered by WAM training.

| Control system | Four tasks in training coverage | All six tabletop tasks |
| :--- | ---: | ---: |
| WAM alone | 7/32 | 7/48 |
| Motubrain-Harness with the WAM tool disabled | 25/32 | 29/48 |
| **Motubrain-Harness with the WAM** | **29/32** | **32/48** |

**RSI across the fleet.** Five robots of the same type ran ten development tasks in one building. The sixth revision completed more tasks and took longer per episode.

| Measure | Initial revision (V1) | Sixth revision (V6) |
| :--- | ---: | ---: |
| Tabletop successes, 6 tasks | 28/48 | 32/48 |
| Mobile successes, 4 tasks | 3/23 | 13/23 |
| **Overall successes** | **31/71 (44%)** | **45/71 (63%)** |
| Median episode duration | 144 s | 487 s |

## Citation

If you use Motubrain 2.0 in your research, please cite the [technical report](https://www.motubrain.com/assets/motubrain-2-tech-report.pdf).

```bibtex
@techreport{motubrain2026wam,
  title       = {Motubrain 2.0: An Agentic World Action Model with Aligned and Scaled Data},
  author      = {{Motubrain Team}},
  institution = {Shengshu Technology},
  year        = {2026},
  url         = {https://www.motubrain.com/assets/motubrain-2-tech-report.pdf}
}
```

If you use human-video in-context inference (`Motubrain2.0-ICL-Distill` / Entangle), please also cite:

```bibtex
@misc{xiang2026entanglescalinghumanvideoincontext,
  title         = {Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts},
  author        = {Chendong Xiang and Chengwen Zhang and Ruowen Zhao and Zeyuan Wang and Shuhe Huang and Rongxu Cui and Min Zhao and Fan Bao and Hengkai Tan and Jun Zhu},
  year          = {2026},
  eprint        = {2611.28732},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.28732}
}
```

## License

This repository and its associated model weights are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).

**Third-party components.** Third-party software, models and other materials are subject to their respective licenses and terms.

| Component | Part used | Stage | Upstream source modified? | License |
| --- | --- | --- | --- | --- |
| Wan2.2-TI2V-5B | Video VAE for encoding camera frames and decoding video latents | Training and inference | Yes. Training uses a lightly adapted VAE. The released inference code loads the VAE through Diffusers. | [Apache License 2.0](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers#license-agreement) |
| t5gemma-9b-9b-prefixlm-it | Frozen 9B text encoder for task instructions | Training and inference | No. Motubrain calls the encoder through Transformers. | [Google Gemma Terms of Use](https://ai.google.dev/gemma/terms) |
| DA3-LARGE-1.1 | Frozen backbone for extracting multi-view geometry features | Training and inference with geometry conditioning | No. Motubrain selects intermediate features from the upstream backbone. | Code under [Apache License 2.0](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/LICENSE). Weights listed as [CC BY-NC 4.0](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/README.md?plain=1#L221) in the upstream model table. |
