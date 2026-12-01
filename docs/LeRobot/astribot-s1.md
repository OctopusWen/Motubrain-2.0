# Run Motubrain 2.0 Distill on an Astribot S1 with LeRobot

The GPU host runs the LeRobot policy. The S1 sends three RGB images, robot state and a task over an SSH tunnel. RealWorldInference (RWI) returns a 24-waypoint Cartesian end-effector (EEF) chunk. The S1 executes it synchronously before requesting another chunk.

On a commissioned pair, reuse the saved environment, exported bundle, camera calibration, server and tunnel. Verify the listener's command line, backend, weight revision and calibration before reusing port 8765. Start at **Check the S1 before motion** on every run. For a new pair, the absolute paths below illustrate a deployment under `/opt/astribot` on each host. Substitute your installation's paths, SSH aliases and GPU allocation. Have the administrator make the deployment directories writable by the service account.

## Prepare the GPU host

Use a CUDA GPU with BF16 support and enough memory for the trunk, Wan VAE, T5Gemma, DA3 and inference buffers. Use the allocated compute host for export and recorded inference. Use the LeRobot revision from [PR #5568](https://github.com/huggingface/lerobot/pull/5568), a complete Distill snapshot, the frozen encoders and this S1’s head-camera mount calibration. [Distill weights](https://huggingface.co/GensPI/Motubrain2.0-Distill)

On a new GPU host with Git, Git LFS and uv, provision the following checkouts and interpreter. RWI imports the native package's RTC type. The bridge below loads the model with LeRobot. If only the machine running your deployment agent has GitHub SSH access, clone the repositories there, check out the revisions shown below and copy those checkouts to the indicated hosts.

```bash
mkdir -p /opt/astribot/src /opt/astribot/venvs /opt/astribot/bridge /opt/astribot/calibration
git clone https://github.com/huggingface/lerobot.git /opt/astribot/src/Motubrain-2.0-LeRobot
git -C /opt/astribot/src/Motubrain-2.0-LeRobot fetch origin refs/pull/5568/head
git -C /opt/astribot/src/Motubrain-2.0-LeRobot checkout --detach 3ca8bb1f6c89a3a4dd35a707b86520ef4d6b5691
git clone git@github.com:shengshu-ai/Motubrain-2.0.git /opt/astribot/src/Motubrain-2.0
git -C /opt/astribot/src/Motubrain-2.0 checkout refs/tags/snapshot-2026-12-01
git clone git@github.com:shengshu-ai/RealWorldInference.git /opt/astribot/src/RealWorldInference
git -C /opt/astribot/src/RealWorldInference fetch origin refs/pull/2/head
git -C /opt/astribot/src/RealWorldInference checkout 81d12f9635bbe5183be9567e3d432f5e9d925eaf
uv venv --python 3.12 /opt/astribot/venvs/lerobot
uv pip install --python /opt/astribot/venvs/lerobot/bin/python --torch-backend=auto \
  -e '/opt/astribot/src/Motubrain-2.0-LeRobot[motubrain2]' \
  -e /opt/astribot/src/Motubrain-2.0 'websockets>=15' opencv-python-headless
```

Use the saved Distill snapshot or local Hub cache for the requested revision. It must contain `model.safetensors`, `config.json`, `sampling.json` (with `io_contract`), `astribot_s1_profile.json` and `astribot_s1_action_stats.json`. For this example the snapshot is at `/opt/astribot/models/Motubrain2.0-Distill`. Stage the following encoder inputs under `/opt/astribot/assets`.

| Encoder | Expected absolute path |
| --- | --- |
| Wan 2.2 VAE | Diffusers directory `/opt/astribot/assets/wan2.2/vae` or original `/opt/astribot/assets/wan2.2/Wan2.2_VAE.pth` |
| T5Gemma | `/opt/astribot/assets/t5_gemma_model_9b`, including weights, configuration and tokenizer |
| DA3 Large | `/opt/astribot/assets/da3/da3_large_config.json` and `/opt/astribot/assets/da3/da3_large.safetensors` |

Use the S1 profile and its adjacent statistics from that Distill snapshot for the export. Supply this S1's separate **head-camera mount calibration** at `/opt/astribot/calibration/s1-head-camera.json`. RWI expects the mount transform in a JSON `matrix` field. It combines this matrix with live torso and head joint angles to obtain the camera-to-base transform. [Normalization profile](https://huggingface.co/GensPI/Motubrain2.0-Distill/blob/main/astribot_s1_profile.json) · [RWI camera geometry](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/policies/motubrain2/astribot_camera.py)

Export once to a new directory outside the input assets tree. The resulting bundle contains policy weights, LeRobot config, processors, encoder assets and the S1 controller profile and statistics. Keep a record of the input checkpoint and asset revisions with it. [LeRobot exporter](https://github.com/huggingface/lerobot/blob/3ca8bb1f6c89a3a4dd35a707b86520ef4d6b5691/src/lerobot/policies/motubrain2/export.py)

```bash
/opt/astribot/venvs/lerobot/bin/lerobot-export-motubrain2 \
  --checkpoint /opt/astribot/models/Motubrain2.0-Distill/model.safetensors \
  --robot-profile /opt/astribot/models/Motubrain2.0-Distill/astribot_s1_profile.json \
  --assets /opt/astribot/assets \
  --output /opt/astribot/models/lerobot-s1-distill &&
PYTHONPATH=/opt/astribot/src/RealWorldInference /opt/astribot/venvs/lerobot/bin/python \
  -m policy.check_backend_contract lerobot --model /opt/astribot/models/lerobot-s1-distill \
  --contract /opt/astribot/models/Motubrain2.0-Distill/sampling.json
```

## Bridge LeRobot to the robot's WebSocket

The S1 client speaks RWI's direct WebSocket protocol. Save the following adapter as **`/opt/astribot/bridge/lerobot_s1.py`** on the GPU host. It uses RWI's S1 prompt, camera geometry and action checks, with one LeRobot model per server process. [LeRobot inference](https://github.com/huggingface/lerobot/blob/3ca8bb1f6c89a3a4dd35a707b86520ef4d6b5691/src/lerobot/policies/motubrain2/modeling_motubrain2.py) · [RWI policy adapter](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/policies/motubrain2/policy.py)

```python
from types import SimpleNamespace

import torch
from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy as LeRobotPolicy
from policy.policies.motubrain2.policy import Motubrain2Policy


class LeRobotCore:
    def __init__(self, bundle):
        self.model = LeRobotPolicy.from_pretrained(bundle, device="cuda")
        cfg = self.model.config
        settings = (cfg.dtype, cfg.sampler, cfg.inference_steps, cfg.video_shift, cfg.action_shift)
        if settings != (torch.bfloat16, "cm4", 4, 6, 1) or not cfg.reference_inference:
            raise ValueError(f"Expected the released BF16 Distill sampler, got {settings}")
        if cfg.memory_frames or cfg.controller_profile != "astribot_s1_profile.json":
            raise ValueError("Expected the single-frame Astribot S1 export")
        cfg.seed, cfg.increment_seed = 42, True
        print(f"Loaded LeRobot S1 bundle {bundle} with settings {settings}", flush=True)
        self.processor = SimpleNamespace(
            actions=SimpleNamespace(wire_dim=cfg.action_feature.shape[0]),
            action_steps=cfg.chunk_size, observed_frames=1, sparse_history=None,
        )

    def reset(self):
        self.model.reset()

    def predict(self, payload, *, rtc=None):
        if rtc is not None:
            raise ValueError("This deployment requires synchronous EEF control")
        batch = {
            "task": [payload["instruction"]],
            "observation.state": torch.as_tensor(payload["state"])[None],
            "observation.camera_extrinsic": torch.as_tensor(payload["camera_extrinsic"])[None],
        }
        for source in ("head_camera", "left_camera", "right_camera"):
            batch[f"observation.images.{source}"] = payload["cameras"][source].permute(0, 3, 1, 2)
        return {key: value[0] for key, value in self.model.predict_chunk_outputs(batch).items()}


class LeRobotS1(Motubrain2Policy):
    def __init__(self, bundle, profile, calibration):
        super().__init__(raw_policy=LeRobotCore(bundle), profile=profile,
                         calibration_path=calibration)
```

The three camera features are uint8 RGB `[1,3,H,W]`, state is `[1,25]` and the transform is `[1,4,4]`. RWI applies the S1 instruction template once and uses the observation transform when supplied, otherwise the calibrated live joint state. A new session resets the seed to 42. Each completed prediction advances it by one. RWI sends only the finite float32 `decoded_action[24,25]` after checking the Boolean `decoded_valid[24,25]` is all true. The action carries the observation timestamp. [S1 wire and prompt profile](https://huggingface.co/GensPI/Motubrain2.0-Distill/blob/main/astribot_s1_profile.json)

Distill runs all four DiT forwards by default. Base enables velocity caching with thresholds 0.95 and 0.93. To override the checkpoint default, set `cfg.dit_cache_enabled = True` or `cfg.dit_cache_enabled = False` alongside the seed in the bridge above. Existing exported bundles keep their saved sampling recipe. Replay the same recording and seed with caching off and on to measure the change in controller actions. For cross-backend parity, use the same cache settings on both policies.

**Commission with a recorded observation.** Before the first live run or after changing the backend, use a trusted observation saved by RWI's `Observation.to_bytes()`. It must include this robot's three views, 25D state, timestamp, plain task and either live joint state or the calibrated camera-to-base matrix. The command below exercises the same RWI session and LeRobot inference offline. To compare all four outputs, place the unbatched native reference in `/opt/astribot/commission/native.safetensors` from the same input, formatted prompt, seed 42, four steps, encoder versions, GPU and precision settings. If no reference is available, record that numerical parity on this installation is unverified. Investigate any mismatch before enabling motion.

```bash
cd /opt/astribot/src/RealWorldInference
PYTHONPATH=/opt/astribot/bridge HF_HUB_OFFLINE=1 /opt/astribot/venvs/lerobot/bin/python - <<'PY'
from pathlib import Path

import numpy as np
import torch
from lerobot_s1 import LeRobotCore, Motubrain2Policy
from policy.runtime import PolicyRuntime
from safetensors.torch import load_file
from utils.message import Observation

directory = Path("/opt/astribot/commission")
obs = Observation.from_bytes((directory / "s1-observation.bin").read_bytes())
if obs.timestamp is None or not obs.instruction or not obs.instruction.strip():
    raise ValueError("Record a timestamp and plain task with the observation")
reference = directory / "native.safetensors"

class ReplayCore(LeRobotCore):
    def predict(self, payload, **kwargs):
        result = super().predict(payload, **kwargs)
        if reference.is_file():
            expected = load_file(reference)
            for key in ("video", "action", "decoded_action", "decoded_valid"):
                torch.testing.assert_close(result[key].cpu(), expected[key], atol=0, rtol=0, msg=key)
        return result

runtime = PolicyRuntime(Motubrain2Policy(
    raw_policy=ReplayCore("/opt/astribot/models/lerobot-s1-distill"),
    profile="/opt/astribot/models/Motubrain2.0-Distill/astribot_s1_profile.json",
    calibration_path="/opt/astribot/calibration/s1-head-camera.json",
))
runtime.initialize_session("offline-replay", obs.instruction)
action = runtime.infer(obs, obs.instruction)
assert action.timestamp == obs.timestamp and action.action.shape == (24, 25)
assert action.action.dtype == np.float32 and np.isfinite(action.action).all()
print("Recorded S1 chunk passed. Native reference compared:", reference.is_file())
PY
```

Start the server on the GPU in a persistent terminal or service. The server binds to loopback and accepts one session at a time. Confirm the reported LeRobot bundle and sampler, then wait for `Listening on ws://127.0.0.1:8765` before checking the tunnel. If another service owns the port, report the conflict. [RWI server CLI](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/serve_policy.py)

```bash
cd /opt/astribot/src/RealWorldInference
HF_HUB_OFFLINE=1 /opt/astribot/venvs/lerobot/bin/python -m policy.serve_policy \
  --policy-path /opt/astribot/bridge --policy lerobot_s1:LeRobotS1 \
  --policy-kwargs '{"bundle":"/opt/astribot/models/lerobot-s1-distill","profile":"/opt/astribot/models/Motubrain2.0-Distill/astribot_s1_profile.json","calibration":"/opt/astribot/calibration/s1-head-camera.json"}' \
  --host 127.0.0.1 --port 8765
```

## Configure the S1

On the S1, install or reuse the RWI checkout at the same pinned commit. Source ROS 2 Humble, this S1's Astribot SDK and the Python environment that can import both. The SDK environment path below is an example. Install the client dependencies into that environment. Keep the motion client idle while preparing the robot.

```bash
git clone git@github.com:shengshu-ai/RealWorldInference.git /opt/astribot/src/RealWorldInference
git -C /opt/astribot/src/RealWorldInference fetch origin refs/pull/2/head
git -C /opt/astribot/src/RealWorldInference checkout 81d12f9635bbe5183be9567e3d432f5e9d925eaf
source /opt/ros/humble/setup.bash
source /opt/astribot/sdk/env.sh
python3 -m venv --system-site-packages /opt/astribot/venvs/rwi-s1
source /opt/astribot/venvs/rwi-s1/bin/activate
python3 -m pip install -r /opt/astribot/src/RealWorldInference/slave-requirements.txt
export RWI_POLICY_URL=ws://127.0.0.1:8765
```

On first setup, copy the shipped S1 configuration into the root of the robot's checkout. Set `ASYNC_MODE = "sync"` and both `gripper_left_full_close_threshold=20.0` and `gripper_right_full_close_threshold=20.0` in the copy. Preserve the three cameras, Cartesian EEF layout and frame remap. Sync mode disables RTC requests. [S1 configuration](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/configs/robots/astribot_s1/eef_rtc.py)

```bash
cp -n /opt/astribot/src/RealWorldInference/configs/robots/astribot_s1/eef_rtc.py /opt/astribot/src/RealWorldInference/eef_sync.py
```

At the pinned RWI revision, a below-threshold value passes through to the gripper. For binary control, edit `/opt/astribot/src/RealWorldInference/controllers/hardware/astribot_s1/controller.py` on the S1. In `_apply_eef_gripper_full_close`, replace the third argument of `np.where(value >= threshold, 100.0, value)` with `0.0`. This applies the threshold after conversion to SDK closure units. Both hands must command 0 below 20 and 100 at or above 20. [Outgoing gripper command](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/controller.py#L886-L905)

Save this check as **`/opt/astribot/src/RealWorldInference/check_eef_sync.py`**. It tests the installed controller method without opening the SDK.

```python
from types import SimpleNamespace

import numpy as np
from controllers.hardware.astribot_s1.controller import AstribotS1Robot
from eef_sync import config

left = config.controller.gripper_left_full_close_threshold
right = config.controller.gripper_right_full_close_threshold
if (config.action.async_mode, left, right) != ("sync", 20.0, 20.0):
    raise SystemExit("Check sync mode and both 20.0 gripper thresholds")
controller = SimpleNamespace(_gripper_full_close_thresholds=(left, right))
indices = [16, 24]
targets = np.zeros((3, 25))
targets[:, indices] = [[19.9, 100], [20, 20], [100, 19.9]]
out = AstribotS1Robot._apply_eef_gripper_full_close(controller, targets)
if not np.array_equal(out[:, indices], [[0, 100], [100, 100], [100, 0]]):
    raise SystemExit("Check the outgoing binary gripper commands")
print("sync, RTC off, left/right thresholds 20.0, binary grippers OK")
```

Preview the configured ready pose on first setup or after changing the installed hardware configuration. The dry run prints the target without connecting to hardware.

```bash
python3 /opt/astribot/src/RealWorldInference/controllers/hardware/astribot_s1/reset.py --dry-run
```

Open **one** SSH tunnel when the saved forward is absent. Replace `gpu-host` or `s1-host` with the authorized SSH alias. From the S1, use the local forward below.

```bash
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8765:127.0.0.1:8765 gpu-host
```

For an installation where the GPU connects to the S1, run the reverse forward on the GPU instead.

```bash
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -R 127.0.0.1:8765:127.0.0.1:8765 s1-host
```

## Check the S1 before motion

1. In the S1 client environment run `RWI_INSTRUCTION=preflight python3 /opt/astribot/src/RealWorldInference/check_eef_sync.py`. Confirm the sync, threshold and binary checks pass.
2. Start the installed camera and state publishers if needed. Use the installation's receive-only ROS or SDK monitor to collect a **fresh** decoded uint8 RGB frame from each of `head_camera`, `left_camera` and `right_camera`, and a fresh finite 25D EEF state in **one shared 10-second window**. Check image timestamps and live joint feedback (20 or 22 finite values) if the GPU derives camera pose from joints. On first setup, configure the monitor against the same SDK sources as the controller. The default camera names are `head_rgbd`, `left_wrist_rgbd` and `right_wrist_rgbd`. On installations exposing the camera-only ROS service, `timeout 5s ros2 service call /astribot_camera_control std_srvs/srv/SetBool '{data: true}'` can start stopped cameras. [S1 feedback sources](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/controller.py#L957-L980)
3. From the S1, send a real RWI hello. A matching ready reply checks the endpoint and profile. The probe closes the session so the live client starts a fresh episode.

```bash
python3 - <<'PY'
import asyncio
import json
import uuid
import websockets

async def check():
    session = uuid.uuid4().hex
    hello = {"type": "hello", "session_id": session,
             "payload": {"protocol_version": 1, "instruction": "preflight"}}
    async with websockets.connect("ws://127.0.0.1:8765", open_timeout=3, close_timeout=1) as ws:
        await ws.send(json.dumps(hello))
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
    p = reply.get("payload", {})
    wire = p.get("wire_config", {})
    assert (reply.get("type"), reply.get("session_id"), p.get("protocol_version")) == ("ready", session, 1), reply
    assert (wire.get("video_length"), wire.get("video_action_rate"), wire.get("image_format")) == (1, 2, "raw"), wire
    print("S1 policy tunnel ready")

asyncio.run(check())
PY
```

If a check fails, identify the missing feed, setting or failed connection. Correct it and retry that check once. If it still fails, report the blocker and leave the motion client idle.

## Run one operator-approved task

Speak to the on-site operator in English. Keep the motion client idle through **both** replies.

1. After preflight passes, say **“Please reply when the robot is ready to move and the emergency stop is within reach.”** Wait for an explicit confirmation.
2. Ask exactly **“What would you like the robot to do?”** Wait for the operator's task.
3. Set `RWI_INSTRUCTION` to the matching Chinese instruction below, or use the operator's wording for another task. Enter just the task. The GPU adapter formats it for the model.

| Operator's task | Exact policy instruction |
| --- | --- |
| Pick up the headphones with your right hand and hang them on the stand. | 用右手拿起耳机，将它挂到耳机架上。 |
| Pick up the beige plate on the right with your right hand and stack it on the blue plate in the middle. | 用右手拿起右侧的米色盘子，将它叠放在中间的蓝色盘子上。 |
| Pick up the white charger with your right hand and put it in the pink plate. | 用右手拿起白色充电器，将它放进粉色盘子里。 |
| Pick up the ring-shaped bread with your left hand and put it on the blue plate. | 左手把圆形带孔的面包放到蓝色盘子里 |

Start live camera and state monitoring before the first action. On the S1, run the following in the sourced client environment. The first command reads one line of task text from the terminal. Run the configuration check on every launch, including retries.

```bash
IFS= read -r RWI_INSTRUCTION
export RWI_INSTRUCTION
export RWI_POLICY_URL=ws://127.0.0.1:8765
cd /opt/astribot/src/RealWorldInference
python3 /opt/astribot/src/RealWorldInference/check_eef_sync.py && \
  python3 -u -m slave.agent --config /opt/astribot/src/RealWorldInference/eef_sync.py
```

Confirm `AsyncExecutor init: mode=sync` in the startup log. Follow the requested hand, object, count and destination on camera. For placement, verify the final release. Two bread slices released together count as two when both are visible on the plate.

**Stop, pause or fault.** On “pause”, “stop” or “暂停”, stop the active client immediately with Ctrl+C (SIGINT), wait for `Shutdown done` and hold the current pose. On a fault or lost feedback, stop in place and report the last verified state. For an unclear placement, hold and check the camera view. The on-site operator can use the emergency stop whenever needed.

**Confirmed success.** Stop issuing policy actions at task completion or the final release. With the stock client, send Ctrl+C to this task's client, wait for `Shutdown done` and process exit, then run the following **once** on the S1. If an installed task supervisor has a verified SIGUSR1 handler that stops the client and returns to ready, use that handler as the single return. [S1 return implementation](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/reset.py)

```bash
python3 /opt/astribot/src/RealWorldInference/controllers/hardware/astribot_s1/reset.py --duration 5
```

Compare fresh SDK-native state with `reset.eef_pose` in `/opt/astribot/src/RealWorldInference/controllers/hardware/astribot_s1/config.yaml`. The torso and each wrist must be within **15 mm and 3°** of their targets, and each gripper within **3 SDK closure units**. The stock Cartesian reset sends the torso, wrists and grippers. Report the task result, the measured return and any out-of-tolerance component in English. Leave the robot idle, with the server and tunnel available for the next task.
