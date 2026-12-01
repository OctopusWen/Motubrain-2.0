# Run Motubrain 2.0 Nano-Base on Astribot S1

Run the native Nano-Base policy on the GPU host and the RealWorldInference client on the S1. The robot sends a plain task instruction and one synchronized observation. The policy returns 24 waypoints for synchronous execution.

| Astribot S1 interface | Nano-Base |
| --- | --- |
| RGB | One current image each from the head, left wrist and right wrist |
| State and calibration | 25-channel end-effector state. RWI combines torso and head joint feedback with this S1’s head-camera mount calibration to compute the camera-to-base transform. |
| Instruction | Send the raw task, for example `把海绵放进托盘。`. RealWorldInference fills in the same three-line Chinese template as Base (task, embodiment and action layout) before text encoding. |
| Native outputs | `video` (predicted latents), `action` (24 × 55, 52 active channels), `decoded_action` (24 × 25) and `decoded_valid` (24 × 25 Boolean mask) |
| Controller output | Torso and hand poses, head joints and two grippers. Binarize both grippers in SDK closure units before execution. |

## 1. Prepare the GPU host

The examples use a writable deployment directory at `/srv/motubrain`. Substitute the absolute paths of your installation on each host. For a new GPU environment, install CUDA-enabled PyTorch 2.9 or later in a Python 3.12 environment. Check out the native policy and the contract-aware RealWorldInference server, then install the geometry and WebSocket dependencies.

```bash
git clone https://github.com/shengshu-ai/Motubrain-2.0.git /srv/motubrain/Motubrain-2.0
git -C /srv/motubrain/Motubrain-2.0 checkout --detach refs/tags/snapshot-2026-12-01
git clone https://github.com/shengshu-ai/RealWorldInference.git /srv/motubrain/RealWorldInference
git -C /srv/motubrain/RealWorldInference checkout --detach 81d12f9635bbe5183be9567e3d432f5e9d925eaf
python -m pip install -e '/srv/motubrain/Motubrain-2.0[geometry]' websockets opencv-python-headless
```

Download one complete Nano-Base snapshot from either host below. It contains BF16 and standalone MXFP8 weights, the sampling recipe and embedded `io_contract` in `sampling.json`, the S1 profile and its normalization statistics. [Hugging Face model card](https://huggingface.co/GensPI/Motubrain2.0-Nano-Base) · [ModelScope CN model card](https://modelscope.cn/models/GensPI/Motubrain2.0-Nano-Base)

**Hugging Face**

```bash
hf download GensPI/Motubrain2.0-Nano-Base \
  --revision 11d4ff659eef625fc9af54389b58f1a7e8df7650 \
  --local-dir /srv/motubrain/models/Motubrain2.0-Nano-Base
```

**ModelScope CN**

```bash
modelscope download GensPI/Motubrain2.0-Nano-Base \
  --revision af5b55107f391e1decc62ddd3f05f7799ef2297c \
  --local-dir /srv/motubrain/models/Motubrain2.0-Nano-Base
```

The three frozen encoders are separate downloads. Reuse their local directories if this GPU already serves another Motubrain policy. The Wan path below points to the Diffusers VAE subdirectory, the T5Gemma directory includes its tokenizer, and the DA3 directory includes its model configuration. Supply the measured head-camera mount calibration for the physical S1 as a JSON file with a finite 4 × 4 `matrix`. [Wan VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/main/vae) · [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1)

## 2. Start the native policy

In the GPU environment, run the RWI server in a persistent terminal. The command selects GPU 0, BF16 weights and encoder offload. Each encoder runs on the GPU and returns to host memory when idle. The checkpoint selects 30 Euler steps, video shift 6 and action shift 1.

```bash
cd /srv/motubrain/RealWorldInference
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -m policy.policy_server \
  --model /srv/motubrain/models/Motubrain2.0-Nano-Base \
  --embodiment astribot_s1 --device cuda:0 --encoder-offload \
  --wan /srv/motubrain/models/Wan2.2-TI2V-5B-Diffusers/vae \
  --text-encoder /srv/motubrain/models/t5gemma-9b-9b-prefixlm-it \
  --da3 /srv/motubrain/models/DA3-LARGE-1.1 \
  --calibration /srv/motubrain/calibration/astribot-s1-head.json \
  --policy-id motubrain2-nano-base-astribot-s1 --port 8765
```

For **MXFP8** on an RTX 5090, install the native `[geometry,mxfp8]` extras in the policy environment with a compatible CUDA compiler, then append `--mxfp8` to the same server command. The default selects BF16 even when both weights are present. Before connecting the robot, check that the server logs identify the selected Nano weight and verified `astribot_s1` contract, followed by `Listening on ws://127.0.0.1:8765`. [MXFP8 environment setup](../usage.md#mxfp8-environment)

## 3. Connect the S1 and check readiness

On a new **robot** installation, repeat the RealWorldInference clone and checkout from step 1. Source ROS 2 Humble and the installed Astribot SDK, activate the robot client environment, and install its dependencies. Open the tunnel from the S1 using the GPU host’s SSH alias in place of `gpu-host`. Reuse an existing forward if it points to this Nano server.

```bash
source /opt/ros/humble/setup.bash
source /path/to/astribot_sdk/env.sh
cd /srv/motubrain/RealWorldInference
python -m pip install -r /srv/motubrain/RealWorldInference/slave-requirements.txt
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8765:127.0.0.1:8765 gpu-host
export RWI_POLICY_URL=ws://127.0.0.1:8765
```

With the motion client idle, run this WebSocket handshake in the robot environment. A matching `ready` reply confirms that the tunnel reaches a policy server. Check the Nano weight in the GPU log to identify which server answered.

```bash
python - <<'PY'
import asyncio
import json
import os
import uuid

import websockets

async def check():
    session = uuid.uuid4().hex
    async with websockets.connect(os.environ["RWI_POLICY_URL"], open_timeout=5) as ws:
        await ws.send(json.dumps({"type": "hello", "session_id": session,
                                  "payload": {"protocol_version": 1, "instruction": "preflight"}}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        if (reply.get("type"), reply.get("session_id")) != ("ready", session):
            raise SystemExit(f"Unexpected policy reply: {reply}")
        print("S1 policy tunnel ready")

asyncio.run(check())
PY
```

Use the S1’s read-only sensor monitor to check one fresh, decoded RGB frame from each RWI camera key (`head_camera`, `left_camera`, `right_camera`), a fresh finite 25-channel end-effector state, and current torso and head joint feedback. Check these feeds together before starting the motion client.

## 4. Execute one task

Reuse the deployment’s synchronous Cartesian end-effector configuration. For a fresh robot checkout, copy `/srv/motubrain/RealWorldInference/configs/robots/astribot_s1/eef_rtc.py` to `/srv/motubrain/RealWorldInference/eef_sync.py`. In the copy, set `ASYNC_MODE = "sync"` and both `gripper_left_full_close_threshold` and `gripper_right_full_close_threshold` to `20.0`.

Check the outgoing gripper conversion in the robot deployment before motion. In the pinned RWI controller, the below-threshold branch passes the intermediate value through. For Nano, set the assignment in `AstribotS1Robot._apply_eef_gripper_full_close` to `out[..., index] = np.where(value >= threshold, 100.0, 0.0)`. The following hardware-free check covers both grippers at and below the threshold. [S1 controller source](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/controller.py)

```bash
cd /srv/motubrain/RealWorldInference
RWI_INSTRUCTION=preflight python - <<'PY'
from types import SimpleNamespace
import numpy as np
from controllers.hardware.astribot_s1.controller import AstribotS1Robot
from eef_sync import config

limits = (config.controller.gripper_left_full_close_threshold,
          config.controller.gripper_right_full_close_threshold)
assert config.action.async_mode == "sync" and limits == (20.0, 20.0)
probe = np.zeros((2, 25))
probe[:, [16, 24]] = [[19.9, 20.0], [20.0, 19.9]]
wire = AstribotS1Robot._apply_eef_gripper_full_close(
    SimpleNamespace(_gripper_full_close_thresholds=limits), probe)
np.testing.assert_array_equal(wire[:, [16, 24]], [[0, 100], [100, 0]])
print("Synchronous S1 config and binary grippers ready")
PY
```

Once the checks pass, ask the on-site operator to confirm the robot is ready to move and the emergency stop is within reach. Wait for confirmation, then ask **“What would you like the robot to do?”** Set `RWI_INSTRUCTION` to the operator’s plain task text in the robot terminal and launch the client. The command below prompts for that instruction.

```bash
cd /srv/motubrain/RealWorldInference
read -r -p 'Task instruction: ' RWI_INSTRUCTION
export RWI_INSTRUCTION
python -u -m slave.agent --config /srv/motubrain/RealWorldInference/eef_sync.py
```

Confirm `mode=sync` in the client log and monitor the cameras and robot state during execution. Stop the client with Ctrl+C when the task finishes or the operator asks to stop, and wait for `Shutdown done`.
