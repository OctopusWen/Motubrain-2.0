# Run Motubrain2.0-Distill on Astribot S1 with vLLM-Omni

The GPU host runs two processes. vLLM-Omni predicts 24 Cartesian waypoints per request. A RealWorldInference adapter accepts the S1 protocol, prepares the same model inputs as the native S1 policy, and returns the decoded waypoints. The S1 runs ROS 2 Humble, the Astribot SDK, and the synchronous RealWorldInference motion client.

| Connection | Address on its host | First exchange |
| --- | --- | --- |
| GPU adapter to vLLM | `ws://127.0.0.1:8000/v1/realtime/robot/motubrain2` | Server sends binary MessagePack policy metadata |
| S1 to GPU adapter through SSH | `ws://127.0.0.1:8765` | S1 sends JSON `hello`, adapter replies JSON `ready` |

Use the saved deployment environment when returning to an existing S1. Check both listeners, the loaded model revision and the calibration identity before reusing them. If another service owns either port, report the conflict. Keep the motion client idle until the operator has confirmed readiness and provided a task.

## Install the GPU services

The paths below form an example deployment under `/opt/s1` on each host. Create the directory with permissions for the deployment account or substitute an absolute installation directory throughout. The server requires a supported NVIDIA GPU with enough memory for the policy and its encoders. The installation example uses a CUDA 13 compatible Linux driver and the vLLM 0.34.0 CUDA wheels. [CUDA installation details](https://github.com/vllm-project/vllm-omni/blob/dcfaf263cee69632a96ece5522e5142899d7c025/docs/getting_started/installation/gpu/cuda.inc.md) If only the machine running your deployment agent has GitHub SSH access, clone the repositories there, check out the revisions shown below and copy those checkouts to the indicated hosts.

```bash
git clone https://github.com/vllm-project/vllm-omni.git /opt/s1/vllm-omni
git -C /opt/s1/vllm-omni checkout --detach dcfaf263cee69632a96ece5522e5142899d7c025
git clone git@github.com:shengshu-ai/Motubrain-2.0.git /opt/s1/Motubrain-2.0
git -C /opt/s1/Motubrain-2.0 checkout --detach refs/tags/snapshot-2026-12-01
git clone git@github.com:shengshu-ai/RealWorldInference.git /opt/s1/RealWorldInference
git -C /opt/s1/RealWorldInference fetch origin refs/pull/2/head
git -C /opt/s1/RealWorldInference checkout --detach 81d12f9635bbe5183be9567e3d432f5e9d925eaf
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git /opt/s1/Depth-Anything-3
git -C /opt/s1/Depth-Anything-3 checkout --detach 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4

uv venv --python 3.12 /opt/s1/vllm-env
uv pip install --python /opt/s1/vllm-env/bin/python --torch-backend=cu130 'vllm==0.34.0'
uv pip install --python /opt/s1/vllm-env/bin/python -e /opt/s1/vllm-omni \
  /opt/s1/Motubrain-2.0 einops omegaconf addict opencv-python-headless 'websockets>=13'
export PYTHONPATH=/opt/s1/Depth-Anything-3/src:/opt/s1/RealWorldInference
/opt/s1/vllm-env/bin/python -c 'import vllm, vllm_omni; from depth_anything_3.model.dinov2.dinov2 import DinoV2; from motubrain2.inference.policy import RawPolicy; print(vllm.__version__, vllm_omni.__file__)'
```

### Stage the checkpoint and frozen encoders

Use one pinned [Distill snapshot](https://huggingface.co/GensPI/Motubrain2.0-Distill) containing `model.safetensors`, `config.json`, `sampling.json` (with `io_contract`), `astribot_s1_profile.json` and `astribot_s1_action_stats.json`. Set the policy and bridge to the profile in this snapshot. Supply this physical S1’s head-camera mount calibration at `/opt/s1/assets/head-calibration.json`.

On first installation, create a fresh serving directory. The outer JSON files identify the Omni pipeline. The checkpoint's own configuration and sampling recipe stay inside the policy directory.

```bash
test -s /opt/s1/assets/Motubrain2.0-Distill/model.safetensors &&
test -s /opt/s1/assets/Motubrain2.0-Distill/config.json &&
test -s /opt/s1/assets/Motubrain2.0-Distill/sampling.json &&
test -s /opt/s1/assets/Motubrain2.0-Distill/astribot_s1_profile.json &&
test -s /opt/s1/assets/Motubrain2.0-Distill/astribot_s1_action_stats.json &&
mkdir /opt/s1/astribot-serving &&
ln -s /opt/s1/assets/Motubrain2.0-Distill /opt/s1/astribot-serving/policy &&
printf '%s\n' '{"architectures":["Motubrain2Pipeline"]}' > /opt/s1/astribot-serving/config.json &&
printf '%s\n' '{"_class_name":"Motubrain2Pipeline"}' > /opt/s1/astribot-serving/model_index.json
```

Save this YAML as `/opt/s1/astribot-offline-sync.yaml`. Populate the example asset paths with the original Wan2.2 VAE and matching diffusers VAE configuration, T5Gemma weights and tokenizer, and DA3-LARGE weights and configuration. The base configuration supplies the Astribot camera order and controller dimensions. The Distill bundle supplies the four-step consistency sampler, video shift 6 and action shift 1. [Official serving recipe](https://github.com/vllm-project/vllm-omni/blob/dcfaf263cee69632a96ece5522e5142899d7c025/docs/models/motubrain2/deployment.md)

```yaml
base_config: /opt/s1/vllm-omni/vllm_omni/deploy/motubrain2-astribot.yaml
stages:
  - stage_id: 0
    enforce_eager: false
    engine_extras:
      model_config:
        profile: /opt/s1/assets/Motubrain2.0-Distill/astribot_s1_profile.json
        wan: /opt/s1/assets/Wan2.2_VAE.pth
        wan_config: /opt/s1/assets/wan-vae-config
        wan_subfolder: null
        text_encoder: /opt/s1/assets/t5gemma-9b-9b-prefixlm-it
        da3: /opt/s1/assets/da3_large.safetensors
        da3_config: /opt/s1/assets/da3_large_config.json
        rtc:
          enabled: false
```

Distill runs all four DiT forwards by default. Base enables the Motubrain velocity cache with thresholds 0.95 and 0.93. Set `dit_cache_enabled: true` or `dit_cache_enabled: false` inside this stage’s `model_config` to override the checkpoint default. Keep vLLM’s generic `cache_backend` at its default. Compare cached and uncached decoded chunks on a recording with the same seed.

Start vLLM in the saved service environment or a persistent GPU terminal. Confirm BF16 in the deployment and confirm the sampling recipe against the checkpoint. Keep this environment when starting the adapter in a second GPU terminal.

```bash
export PYTHONPATH=/opt/s1/Depth-Anything-3/src:/opt/s1/RealWorldInference
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MOTUBRAIN_VLLM_OMNI_DISABLE=1 VLLM_PLUGINS=vllm_omni_register_models
/opt/s1/vllm-env/bin/python -m policy.check_backend_contract vllm --model /opt/s1/astribot-serving \
  --config /opt/s1/astribot-offline-sync.yaml --contract /opt/s1/assets/Motubrain2.0-Distill/sampling.json &&
/opt/s1/vllm-env/bin/python -m vllm.entrypoints.cli.main serve /opt/s1/astribot-serving \
  --omni --deploy-config /opt/s1/astribot-offline-sync.yaml --host 127.0.0.1 --port 8000
```

## Bridge RealWorldInference to Motubrain WebSocket on the GPU

RealWorldInference sends a JSON inference header followed by a binary observation. Its server owns the handshake, single-session lock and response framing. It calls a user-supplied policy for the action. Save the following deployment adapter as `/opt/s1/s1_vllm.py`. It uses the official Motubrain MessagePack codec and the RWI profile's exact instruction template, camera names and wire settings. At each new episode it verifies the Motubrain WebSocket metadata and resets the backend. The physical S1 policy seeds each request with 42 plus the number of successfully completed predictions in the episode. [RWI server interface](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/serve_policy.py) · [S1 policy defaults](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/policy_server.py#L53-L64)

```python
import numpy as np
from websockets.sync.client import connect

from policy.policies.base_policy import BasePolicy
from policy.policies.motubrain2.astribot_camera import AstribotHeadCameraExtrinsicProvider
from policy.policies.motubrain2.profile import adapter_config
from utils.message import Action
from vllm_omni.entrypoints.motubrain2_codec import pack_message, unpack_message


class S1MotubrainWS(BasePolicy):
    def __init__(self):
        self.profile = adapter_config("/opt/s1/assets/Motubrain2.0-Distill/astribot_s1_profile.json")
        self.camera_pose = AstribotHeadCameraExtrinsicProvider("/opt/s1/assets/head-calibration.json")
        self.ws = None

    def set_session_id(self, session_id):
        self.session_id = session_id

    def reset(self):
        self.close()
        self.ws = connect("ws://127.0.0.1:8000/v1/realtime/robot/motubrain2",
                          open_timeout=10, close_timeout=2, max_size=64 * 1024 * 1024)
        meta = unpack_message(self.ws.recv(timeout=10))
        if ((meta.get("action_horizon"), meta.get("action_dim")) != (24, 25)
                or tuple(meta.get("camera_sources", ())) != self.profile.cameras):
            raise ValueError("Unexpected Motubrain WebSocket policy metadata")
        self.ws.send(pack_message({"endpoint": "reset"}))
        if unpack_message(self.ws.recv(timeout=10)) != {"status": "reset successful"}:
            raise ValueError("Motubrain WebSocket session reset failed")
        self.completed = 0

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_wire_config(self):
        return self.profile.wire_config

    def update_obs(self, observation):
        self.obs = observation

    def get_action(self):
        obs = self.obs
        if obs.action_constraint is not None or (obs.kwargs or {}).get("rtc_d", 0):
            raise ValueError("Synchronous operation requires RTC off")
        camera = (obs.kwargs or {}).get("camera_extrinsic")
        if camera is None:
            if obs.joint_state is None:
                raise ValueError("Missing head-camera extrinsic and capture-time joint state")
            camera = self.camera_pose(obs.joint_state)
        camera = np.asarray(camera)
        state = np.asarray(obs.state)
        if (camera.shape != (4, 4) or state.shape != (25,)
                or not np.isfinite(camera).all() or not np.isfinite(state).all()):
            raise ValueError("Invalid head-camera-to-base transform or EEF state")
        instruction = obs.instruction if obs.instruction is not None else self.instruction
        payload = dict(prompt=self.profile.prompt(instruction), session_id=self.session_id, seed=42 + self.completed,
                       state=state, camera_extrinsic=camera)
        for name in self.profile.cameras:
            clip = np.asarray(obs.images[name])
            if clip.ndim == 3:
                clip = clip[None]
            if (clip.ndim != 4 or clip.shape[0] != 1 or clip.shape[-1] != 3
                    or min(clip.shape) == 0 or clip.dtype != np.uint8):
                raise ValueError(f"Expected one uint8 RGB frame for {name}")
            payload[name] = np.ascontiguousarray(clip[0])
        self.ws.send(pack_message(payload))
        actions = unpack_message(self.ws.recv(timeout=120))
        if (not isinstance(actions, np.ndarray) or actions.dtype != np.float32
                or actions.shape != (24, 25) or not np.isfinite(actions).all()):
            raise ValueError("Invalid decoded action chunk from Motubrain WebSocket")
        self.completed += 1
        return Action(action=actions, timestamp=obs.timestamp)

    def close(self):
        if self.ws is not None:
            self.ws.close()
            self.ws = None
```

Start the adapter with the same RWI revision used on the S1. The RWI server also carries the observation timing metadata into the response. [RWI direct protocol](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/direct_server.py)

```bash
export PYTHONPATH=/opt/s1/Depth-Anything-3/src:/opt/s1/RealWorldInference
/opt/s1/vllm-env/bin/python -m policy.serve_policy \
  --policy-path /opt/s1 --policy s1_vllm:S1MotubrainWS --host 127.0.0.1 --port 8765
```

**Commission a new adapter with recorded observations while the robot is idle.** Send a trusted recorded RWI session through the adapter and compare the decoded chunk to the native S1 policy using the same frame, calibrated extrinsic, formatted instruction, stats and seed. Check the second chunk at seed 43 and the first chunk after a new handshake at seed 42. For a direct Motubrain WebSocket diagnostic, set the top-level request field `return_native_outputs` to `True`. The reply contains four typed arrays. Compare `video` and `action` to the native model tensors, compare `decoded_action` as finite float32 `[24,25]`, and require `decoded_valid` to be Boolean, the same shape and all true. The default controller response already requires every controller coordinate to be valid. Record discrepancies before enabling motion. Use a fresh RWI session for live operation. [Model output checks](https://github.com/vllm-project/vllm-omni/blob/dcfaf263cee69632a96ece5522e5142899d7c025/vllm_omni/diffusion/models/motubrain2/pipeline_motubrain2.py)

For an end-to-end dry run on the GPU, use a trusted observation captured with RWI's `Observation.to_bytes()`. Run this in the adapter's Python environment with `PYTHONPATH` set as above. It exercises the real robot-facing listener and exits after one prediction.

```python
import json
import uuid
from pathlib import Path

import numpy as np
from websockets.sync.client import connect
from utils.message import Action, Observation

record = Path("/opt/s1/replay/observation.bin").read_bytes()
obs = Observation.from_bytes(record)
if not obs.instruction:
    raise ValueError("Supply the exact recorded instruction before replay")
sid = uuid.uuid4().hex
with connect("ws://127.0.0.1:8765") as ws:
    ws.send(json.dumps({"type": "hello", "session_id": sid,
                        "payload": {"protocol_version": 1, "instruction": obs.instruction}}))
    ready = json.loads(ws.recv(timeout=15))
    assert (ready["type"], ready["session_id"]) == ("ready", sid)
    ws.send(json.dumps({"type": "infer", "session_id": sid,
                        "payload": {"step": (obs.kwargs or {}).get("obs_step", 0), "obs_bytes": len(record)}}))
    ws.send(record)
    header = json.loads(ws.recv(timeout=150))
    assert (header["type"], header["session_id"]) == ("action", sid), header
    blob = ws.recv(timeout=10)
    assert len(blob) == header["payload"]["action_bytes"]
    result = Action.from_bytes(blob)
    assert result.timestamp == obs.timestamp
    assert result.action.shape == (24, 25) and result.action.dtype == np.float32
    assert np.isfinite(result.action).all()
    print("First recorded chunk passed framing, shape, dtype and timing checks")
```

## Prepare the S1 and tunnel

Use the robot's existing ROS 2 Humble and Astribot SDK environment. For a new client, clone RealWorldInference and check out the same revision as on the GPU at `/opt/s1/RealWorldInference`. In a dedicated, ROS-compatible client environment, install the dependencies in `/opt/s1/RealWorldInference/slave-requirements.txt`. Save the ROS, SDK, client Python and publisher setup for this S1 in `/opt/s1/robot-env.sh`. Source it on each login. Set `RWI_POLICY_URL=ws://127.0.0.1:8765`. Bring up camera and state publishers with the site's saved commands. When the robot provides the camera-only service and its cameras are stopped, use:

```bash
source /opt/ros/humble/setup.bash
source /opt/s1/robot-env.sh
export RWI_POLICY_URL=ws://127.0.0.1:8765
timeout 5s ros2 service call /astribot_camera_control std_srvs/srv/SetBool '{data: true}'
```

Copy `/opt/s1/RealWorldInference/configs/robots/astribot_s1/eef_rtc.py` to `/opt/s1/RealWorldInference/eef_sync.py` once. Set `ASYNC_MODE = "sync"` and both `gripper_left_full_close_threshold` and `gripper_right_full_close_threshold` to `20.0`. Retain the EEF frame remap, gripper conversion, interpolation and limits for this S1. The pinned controller preserves the incoming value below threshold. In `/opt/s1/RealWorldInference/controllers/hardware/astribot_s1/controller.py`, set the final assignment in `_apply_eef_gripper_full_close` to `out[..., index] = np.where(value >= threshold, 100.0, 0.0)`. This applies after conversion to SDK closure units at controller indices 16 and 24. [S1 controller](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/controller.py)

Save this read-only check as `/opt/s1/RealWorldInference/check_eef_sync.py` on the robot. Run it during preflight and immediately before each launch.

```python
from types import SimpleNamespace
import numpy as np
from controllers.hardware.astribot_s1.controller import AstribotS1Robot
from eef_sync import config

thresholds = (config.controller.gripper_left_full_close_threshold,
              config.controller.gripper_right_full_close_threshold)
if config.action.async_mode != "sync" or thresholds != (20.0, 20.0):
    raise SystemExit("Check sync mode and both gripper thresholds")
cmd = np.zeros((3, 25))
cmd[:, [16, 24]] = [[19.9, 100], [20, 20], [100, 19.9]]
stub = SimpleNamespace(_gripper_full_close_thresholds=thresholds)
out = AstribotS1Robot._apply_eef_gripper_full_close(stub, cmd)
if not np.array_equal(out[:, [16, 24]], [[0, 100], [100, 100], [100, 0]]):
    raise SystemExit("Check binary gripper commands")
print("async_mode=sync left_threshold=20.0 right_threshold=20.0 binary_grippers=ok")
```

Preview the ready pose on first setup or whenever its calibration changes. On the S1, `python3 /opt/s1/RealWorldInference/controllers/hardware/astribot_s1/reset.py --dry-run` reads the configured target without moving the robot.

Reuse one known-good loopback SSH tunnel. To create it, run **one** of the following with the site's authorized SSH alias and configured port.

```bash
# Forward from the S1 to the GPU
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8765:127.0.0.1:8765 s1-gpu
```

```bash
# Reverse forward from the GPU to the S1
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -R 127.0.0.1:8765:127.0.0.1:8765 s1-robot
```

## Readiness and operator confirmation

1. On the S1, run `RWI_INSTRUCTION=preflight python3 /opt/s1/RealWorldInference/check_eef_sync.py`. Verify the sync mode, both thresholds and the binary gripper check.
2. Keep the motion client idle. Use the site's read-only SDK or ROS probe on the same subscriptions as the client. In **one 10-second window**, collect a fresh decoded RGB frame from each of `head_camera`, `left_camera` and `right_camera`, plus fresh finite 25D EEF state. If the adapter computes the camera transform from joints, check that the synchronized joint state arrives as well. Report the missing feed on timeout.
3. On the S1, run the probe below once. A matching `ready` verifies the SSH path, RWI adapter and its Motubrain WebSocket handshake. If a check fails, fix the named component and repeat that check once. If it still fails, report the blocker and keep the motion client idle.

```bash
python3 - <<'PY'
import asyncio
import json
import uuid
import websockets

async def check():
    sid = uuid.uuid4().hex
    async with websockets.connect("ws://127.0.0.1:8765", open_timeout=3, close_timeout=1) as ws:
        await ws.send(json.dumps({"type": "hello", "session_id": sid,
                                  "payload": {"protocol_version": 1, "instruction": "preflight"}}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
    if (reply.get("type"), reply.get("session_id")) != ("ready", sid):
        raise SystemExit(f"Unexpected RWI response: {reply}")
    print("S1 tunnel and vLLM adapter ready")

asyncio.run(check())
PY
```

Speak to the operator in English. After preflight passes, say **“Please reply when the robot is ready to move and the emergency stop is within reach.”** Wait for the operator's confirmation. Then ask exactly **“What would you like the robot to do?”** Wait for the task before launching. For a listed task, use the exact policy instruction below. For another task, use the operator's wording. The GPU adapter applies the embodiment template once.

| Operator task | Exact `RWI_INSTRUCTION` |
| --- | --- |
| Pick up the headphones with your right hand and hang them on the stand. | 用右手拿起耳机，将它挂到耳机架上。 |
| Pick up the beige plate on the right with your right hand and stack it on the blue plate in the middle. | 用右手拿起右侧的米色盘子，将它叠放在中间的蓝色盘子上。 |
| Pick up the white charger with your right hand and put it in the pink plate. | 用右手拿起白色充电器，将它放进粉色盘子里。 |
| Pick up the ring-shaped bread with your left hand and put it on the blue plate. | 左手把圆形带孔的面包放到蓝色盘子里 |

## Execute one task, stop and return

Start the live camera and state monitor before the first action. Export the selected `RWI_INSTRUCTION` in the S1 client shell. For each launch, including a retry, run these commands on the S1. Confirm `AsyncExecutor init: mode=sync` in the client log. In synchronous mode the S1 finishes each chunk before requesting another.

```bash
cd /opt/s1/RealWorldInference
: "${RWI_INSTRUCTION:?Set the operator-approved task in this shell}"
export RWI_INSTRUCTION
python3 /opt/s1/RealWorldInference/check_eef_sync.py &&
  python3 -u -m slave.agent --config /opt/s1/RealWorldInference/eef_sync.py
```

On **“pause”, “stop” or “暂停”**, stop the active motion immediately and hold position. Send Ctrl+C (SIGINT) to the task's client and wait for `Shutdown done`. On loss of feedback or a fault, stop in place and report the last verified state. If placement is unclear, hold and inspect the live view. For a placement, verify the specified hand released the requested objects, the count and the destination. Two bread slices released together count as two when both are visible on the plate.

After confirmed success, end policy actions at the final release and perform **one return** to the configured ready pose. With the stock client, send Ctrl+C, wait for `Shutdown done` and process exit, then run the command below once on the S1. For a site client with a verified return-on-SIGUSR1 handler, signal that task's client once and let the handler complete the return.

```bash
python3 /opt/s1/RealWorldInference/controllers/hardware/astribot_s1/reset.py --duration 5
```

Compare fresh feedback with `reset.eef_pose` in `/opt/s1/RealWorldInference/controllers/hardware/astribot_s1/config.yaml`. Require the torso and each wrist to be within **15 mm and 3 degrees** of their targets and each gripper within **3 SDK closure units**. The head follows the effectors during the return. Report the task outcome and return measurements in English, including any value outside tolerance. Leave the S1 idle and keep the GPU services, sensor publishers and tunnel available for the next instruction. [Ready-pose routine](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/reset.py)
