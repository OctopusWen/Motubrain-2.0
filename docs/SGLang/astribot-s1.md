# Run Motubrain 2.0 Distill on an Astribot S1 with SGLang

The GPU host runs two processes. SGLang predicts 24 waypoints from three RGB views, the instruction and the current robot pose. RealWorldInference (RWI) accepts the S1's WebSocket connection and calls SGLang over HTTP. The S1 executes each chunk in synchronous Cartesian end-effector (EEF) mode and then requests the next chunk.

The examples use **`/opt/motubrain-s1` on each host** and SSH aliases `gpu-host` and `s1-host`. Substitute your installation paths and authorized aliases. Keep the motion client idle throughout setup and commissioning.

## 1. Prepare the GPU host

Use a Linux NVIDIA GPU with BF16 support, enough memory for the WAM and all three encoders, and a CUDA driver compatible with the SGLang environment. Use a writable deployment directory. These revisions identify the interfaces used below. If only the machine running your deployment agent has GitHub SSH access, clone the repositories there, check out the revisions shown below and copy those checkouts to the indicated hosts.

```bash
mkdir -p /opt/motubrain-s1/src /opt/motubrain-s1/config /opt/motubrain-s1/bridge
git clone https://github.com/sgl-project/sglang.git /opt/motubrain-s1/src/SGLang
git -C /opt/motubrain-s1/src/SGLang checkout --detach c006cc6a87aabf70d5bde4b48a6aa531e624ec08
git clone git@github.com:shengshu-ai/Motubrain-2.0.git /opt/motubrain-s1/src/Motubrain
git -C /opt/motubrain-s1/src/Motubrain checkout --detach refs/tags/snapshot-2026-12-01
git clone git@github.com:shengshu-ai/RealWorldInference.git /opt/motubrain-s1/src/RWI
git -C /opt/motubrain-s1/src/RWI fetch origin refs/pull/2/head
git -C /opt/motubrain-s1/src/RWI checkout --detach 81d12f9635bbe5183be9567e3d432f5e9d925eaf
```

Use a Python 3.12 SGLang Diffusion environment for the pinned official source above. On a provisioned GPU image, activate its environment, install the native policy with DA3, and select the pinned SGLang source for both GPU terminals. Preserve the image's matched PyTorch and CUDA dependencies. On a new environment, install SGLang's diffusion extra with `python -m pip install --pre -e '/opt/motubrain-s1/src/SGLang/python[diffusion]'` using the wheel index for that platform. [SGLang package and CUDA dependencies](https://github.com/sgl-project/sglang/blob/c006cc6a87aabf70d5bde4b48a6aa531e624ec08/python/pyproject.toml)

```bash
python -m pip install -e '/opt/motubrain-s1/src/Motubrain[geometry]'
export PYTHONPATH=/opt/motubrain-s1/src/SGLang/python:/opt/motubrain-s1/src/RWI
unset SGLANG_EXTERNAL_MODEL_PACKAGE
python -m pip check
python -c 'import sglang, torch, depth_anything_3; print(sglang.__file__, torch.__version__, torch.version.cuda); assert torch.cuda.is_bf16_supported()'
```

Stage the exact Distill revision and its frozen encoders locally on the GPU. Reuse an existing snapshot or Hugging Face cache first. If downloading, use an account with access to the checkpoint and gated T5Gemma weights, and pin the revisions you intend to deploy. The native Distill directory must contain readable, nonempty `model.safetensors`, `config.json`, `sampling.json` (with `io_contract`), `astribot_s1_profile.json` and `astribot_s1_action_stats.json`. The example expects the Diffusers Wan VAE directory, T5Gemma encoder **and tokenizer**, and DA3 model directory. A standalone Wan `.pth` or DA3 weights file also needs its matching `wan_config` or `da3_config` path. [Distill weights](https://huggingface.co/GensPI/Motubrain2.0-Distill) · [Wan VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/main/vae) · [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [DA3](https://huggingface.co/depth-anything/DA3-LARGE-1.1)

Use the Distill snapshot’s profile for both SGLang and the RWI bridge. The profile resolves its training statistics in that directory. Supply this physical S1’s head-camera mount calibration (a finite 4 × 4 JSON `matrix`) at `/opt/motubrain-s1/config/head-camera.json`. [Distill profile](https://huggingface.co/GensPI/Motubrain2.0-Distill/blob/main/astribot_s1_profile.json)

```bash
python - <<'PY'
from pathlib import Path
from motubrain2.inference.sampling import sampling_options

root = Path("/opt/motubrain-s1/models/Distill")
for name in ("model.safetensors", "config.json", "sampling.json",
             "astribot_s1_profile.json", "astribot_s1_action_stats.json"):
    assert (root / name).stat().st_size > 0, root / name
recipe = sampling_options(root)
assert recipe == dict(sampler="consistency", steps=4, video_shift=6.0, action_shift=1.0), recipe
PY
```

Save the following as `/opt/motubrain-s1/config/sglang.json` after updating paths.

```json
{
  "profile": "/opt/motubrain-s1/models/Distill/astribot_s1_profile.json",
  "wan": "/opt/motubrain-s1/models/Wan2.2/vae",
  "text_encoder": "/opt/motubrain-s1/models/T5Gemma",
  "da3": "/opt/motubrain-s1/models/DA3",
  "encoder_device": "cuda:0",
  "dit_cache_enabled": false,
  "materialize_dtype": "bf16",
  "rtc_enabled": false
}
```

Keep `dit_cache_enabled` false for the reference replay. Enable it explicitly to compare approximate DiT caching. On a four-step chunk the last forward can be skipped when the velocity similarity exceeds a threshold. Replay a recording with both settings before using the approximation on the robot.

Run the backend in its own terminal. Reuse an existing listener only after checking its process, checkpoint revision, and configuration. Report a port conflict if another service is listening.

```bash
python -m policy.check_backend_contract sglang --model /opt/motubrain-s1/models/Distill \
  --config /opt/motubrain-s1/config/sglang.json --contract /opt/motubrain-s1/models/Distill/sampling.json &&
HF_HUB_OFFLINE=1 sglang serve --model-path /opt/motubrain-s1/models/Distill \
  --pipeline-class-name Motubrain2Pipeline --num-gpus 1 \
  --pipeline-config-path /opt/motubrain-s1/config/sglang.json \
  --host 127.0.0.1 --port 30000
```

## 2. Connect RWI to the SGLang action endpoint

SGLang serves `GET /v1/actions/metadata` and `POST /v1/actions/generations`. The S1 client speaks RWI protocol v1. The following GPU-side adapter uses the released RWI policy class to apply the S1 instruction template once, order the cameras, and obtain the camera-to-base transform from the observation or calibrated live joint state. RWI also returns the original observation timestamp with the action. [SGLang action interface](https://github.com/sgl-project/sglang/blob/c006cc6a87aabf70d5bde4b48a6aa531e624ec08/python/sglang/multimodal_gen/configs/pipeline_configs/motubrain2.py) · [RWI S1 policy](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/policy/policies/motubrain2/policy.py)

Save the module as `/opt/motubrain-s1/bridge/s1_sglang.py`. This adapter requires synchronous observations and requests the four native tensors from the same forward pass. The action exposed to the robot is the finite float32 `decoded_action` with an all-true boolean `decoded_valid` mask. The other two tensors are packed video latents (`video`) and model-space actions (`action`). Ordinary SGLang clients can read the controller chunk at `data[0].action.values`. This adapter reads `extras.native_outputs` to validate the original boolean mask.

```python
import base64
import json
from types import SimpleNamespace
from urllib.request import Request, urlopen

import torch
from safetensors.torch import load
from policy.policies.motubrain2.policy import Motubrain2Policy
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import pack_msgpack, unpack_msgpack

API = "http://127.0.0.1:30000/v1/actions"
CAMERAS = ["head_camera", "left_camera", "right_camera"]


class SGLangRaw:
    def __init__(self):
        with urlopen(API + "/metadata", timeout=5) as response:
            meta = json.load(response)
        inp, out, defaults = meta["input"], meta["output"], meta["defaults"]
        if not (
            meta["policy_family"] == "motubrain2" and meta["model_impl"] == "real"
            and meta["model_path"] == "/opt/motubrain-s1/models/Distill"
            and meta["runtime"]["materialize_dtype"] == "bf16"
            and defaults["sampler"] == "consistency" and defaults["num_inference_steps"] == 4
            and inp["image_keys"] == CAMERAS and inp["observation_frames"] == 1
            and inp["history_frames"] is None and not inp["http_session_id_required"]
            and inp["state_dim"] == 25 and inp["camera_extrinsic_required"]
            and (out["action_horizon"], out["action_dim"], out["padded_action_dim"]) == (24, 25, 55)
        ):
            raise ValueError(f"Unexpected S1 backend metadata: {meta}")
        self.processor = SimpleNamespace(actions=SimpleNamespace(wire_dim=25),
                                         action_steps=24, observed_frames=1, sparse_history=None)
        self.session_id = None
        self.reset()

    def reset(self):
        self.completed = 0

    def predict(self, payload, *, rtc=None):
        if rtc is not None or not self.session_id:
            raise ValueError("Expected a named synchronous RWI session with RTC off")
        obs = {
            "images": {key: payload["cameras"][key].numpy() for key in CAMERAS},
            "state": payload["state"], "camera_extrinsic": payload["camera_extrinsic"],
            "session_id": self.session_id, "reset": self.completed == 0,
        }
        body = {"input": {"task": payload["instruction"], "observation": obs},
                "parameters": {"seed": 42 + self.completed, "return_native_outputs": True}}
        req = Request(API + "/generations", data=pack_msgpack(body),
                      headers={"Content-Type": "application/msgpack", "Accept": "application/msgpack"})
        with urlopen(req, timeout=300) as response:
            archive = unpack_msgpack(response.read())["extras"]["native_outputs"]
        if (archive["format"], archive["encoding"]) != ("safetensors", "base64"):
            raise ValueError("Unknown native output format")
        result = load(base64.b64decode(archive["data"], validate=True))
        if set(result) != {"video", "action", "decoded_action", "decoded_valid"}:
            raise ValueError("Incomplete native output")
        action, mask = result["decoded_action"], result["decoded_valid"]
        if not (action.dtype == torch.float32 and action.shape == (24, 25)
                and action.isfinite().all() and mask.dtype == torch.bool
                and mask.shape == action.shape and mask.all()):
            raise ValueError("Invalid S1 controller chunk")
        self.completed += 1
        return result


class S1Policy(Motubrain2Policy):
    def __init__(self):
        self.backend = SGLangRaw()
        super().__init__(raw_policy=self.backend,
                         profile="/opt/motubrain-s1/models/Distill/astribot_s1_profile.json",
                         calibration_path="/opt/motubrain-s1/config/head-camera.json")

    def set_session_id(self, session_id):
        self.backend.session_id = session_id
```

In the second GPU terminal activate the same environment and set the same `PYTHONPATH` as in step 1. Inspect the advertised model path and metadata, then start the RWI service. Each new RWI session starts at seed 42. Keep both processes bound to loopback.

```bash
curl --fail --silent --show-error http://127.0.0.1:30000/v1/actions/metadata | python -m json.tool
cd /opt/motubrain-s1/src/RWI
python -m policy.serve_policy --policy s1_sglang:S1Policy \
  --policy-path /opt/motubrain-s1/bridge --host 127.0.0.1 --port 8765
```

Before the first live deployment, replay a trusted recorded S1 observation on the GPU while the motion client is idle. In a third GPU terminal with the same environment, read a recorded binary RWI inference payload (the bytes produced by `Observation.to_bytes()`). If its instruction was supplied in the RWI header, export that recording's original raw instruction as `RWI_INSTRUCTION`. This uses the adapter's preprocessing and checks the chunk without connecting to the robot. For a native reference produced with the same recording, prompt, geometry, statistics, environment and seed 42, export `NATIVE_REFERENCE=/opt/motubrain-s1/recordings/native-seed42.safetensors` to check all four tensors for exact equality. Resolve mismatches before motion.

```bash
cd /opt/motubrain-s1/src/RWI
PYTHONPATH=/opt/motubrain-s1/bridge:/opt/motubrain-s1/src/SGLang/python:/opt/motubrain-s1/src/RWI python - <<'PY'
import os
import uuid
from pathlib import Path
import torch
from safetensors.torch import load_file
from s1_sglang import S1Policy
from utils.message import Observation

obs = Observation.from_bytes(Path("/opt/motubrain-s1/recordings/s1-observation.bin").read_bytes())
instruction = obs.instruction or os.environ["RWI_INSTRUCTION"]
assert instruction.strip()
policy = S1Policy()
if "NATIVE_REFERENCE" in os.environ:
    reference = load_file(os.environ["NATIVE_REFERENCE"])
    predict = policy.backend.predict
    def compare(payload, *, rtc=None):
        result = predict(payload, rtc=rtc)
        for name, tensor in result.items():
            torch.testing.assert_close(tensor, reference[name], rtol=0, atol=0, msg=f"Mismatch: {name}")
        return result
    policy.backend.predict = compare
policy.set_session_id(uuid.uuid4().hex)
policy.reset()
policy.set_instruction(instruction)
policy.update_obs(obs)
action = policy.get_action()
assert action.action.shape == (24, 25) and action.timestamp == obs.timestamp
print("Recorded S1 inference passed")
PY
```

## 3. Prepare the S1 and check it without motion

Use the robot's ROS 2 Humble and installed Astribot SDK. The absolute SDK setup path below is an example. Use the SDK-compatible interpreter on this robot. In a writable client checkout, install the same RWI revision and source this environment in every robot terminal.

```bash
mkdir -p /opt/motubrain-s1/src
git clone git@github.com:shengshu-ai/RealWorldInference.git /opt/motubrain-s1/src/RWI
git -C /opt/motubrain-s1/src/RWI fetch origin refs/pull/2/head
git -C /opt/motubrain-s1/src/RWI checkout --detach 81d12f9635bbe5183be9567e3d432f5e9d925eaf
source /opt/ros/humble/setup.bash
source /opt/astribot-sdk/env.sh
python3 -m pip install -r /opt/motubrain-s1/src/RWI/slave-requirements.txt
export RWI_POLICY_URL=ws://127.0.0.1:8765
cd /opt/motubrain-s1/src/RWI
```

Save the following as `/opt/motubrain-s1/src/RWI/eef_sync.py`. This selects Cartesian EEF control, waits for each chunk to finish, and disables realtime chunking (RTC). It checks the outgoing SDK closure values on both hands every time the configuration loads, without constructing the robot controller.

```python
from types import SimpleNamespace
import numpy as np

from configs.robots.astribot_s1.eef_rtc import config
from controllers.hardware.astribot_s1.controller import AstribotS1Robot

config.action.async_mode = "sync"
config.action.rtc = None
config.controller.gripper_left_full_close_threshold = 20.0
config.controller.gripper_right_full_close_threshold = 20.0
assert config.controller.action_type == "eef" and config.controller.eef_torso_mode == "cartesian"
assert not config.debug_sim and config.controller.invert_gripper
thresholds = (config.controller.gripper_left_full_close_threshold,
              config.controller.gripper_right_full_close_threshold)
assert thresholds == (20.0, 20.0) and config.action.async_mode == "sync"
test = np.zeros((3, 25))
test[:, [16, 24]] = [[19.9, 100.0], [20.0, 20.0], [100.0, 19.9]]
out = AstribotS1Robot._apply_eef_gripper_full_close(
    SimpleNamespace(_gripper_full_close_thresholds=thresholds), test)
np.testing.assert_array_equal(out[:, [16, 24]], [[0, 100], [100, 100], [100, 0]])
```

The pinned RWI controller leaves SDK values below threshold partially closed. In the robot's local `/opt/motubrain-s1/src/RWI/controllers/hardware/astribot_s1/controller.py`, change the assignment inside `_apply_eef_gripper_full_close` from `np.where(value >= threshold, 100.0, value)` to `np.where(value >= threshold, 100.0, 0.0)` for enabled thresholds. This applies after conversion to SDK units. A closure below 20 commands **0 (open)** and a closure of 20 or above commands **100 (closed)**. Run the config test and preview the site's approved ready pose. The dry run reads the target without connecting. [RWI gripper conversion](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/controller.py#L886-L905)

```bash
RWI_INSTRUCTION=preflight python3 /opt/motubrain-s1/src/RWI/eef_sync.py
python3 /opt/motubrain-s1/src/RWI/controllers/hardware/astribot_s1/reset.py --dry-run
```

Bring up the robot's camera and state publishers using the installed SDK commands. On S1 installations that expose the camera-only ROS service, `timeout 5s ros2 service call /astribot_camera_control std_srvs/srv/SetBool '{data: true}'` starts stopped cameras. Open **one** SSH forward if the existing forward is absent. From the S1 use the first command, or from the GPU use the second if only that direction is authorized.

```bash
# On the S1
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:8765:127.0.0.1:8765 gpu-host
```

```bash
# On the GPU, for reverse forwarding
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -R 127.0.0.1:8765:127.0.0.1:8765 s1-host
```

With the client idle, issue **only a handshake** on the S1. The matching `ready` confirms that an RWI service answered through the tunnel.

```bash
python3 - <<'PY'
import asyncio, json, uuid, websockets

async def check():
    session = uuid.uuid4().hex
    async with websockets.connect("ws://127.0.0.1:8765", open_timeout=3) as ws:
        await ws.send(json.dumps({"type": "hello", "session_id": session,
                                  "payload": {"protocol_version": 1, "instruction": "preflight"}}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), 3))
    assert (reply["type"], reply["session_id"]) == ("ready", session), reply
    wire = reply["payload"]["wire_config"]
    assert reply["payload"]["protocol_version"] == 1 and wire["video_length"] == 1
    print("RWI ready", wire)

asyncio.run(check())
PY
```

Use a read-only ROS/SDK monitor with the robot's publishers running. In **one ten-second window**, receive a fresh, decoded RGB frame from each of `head_rgbd` → `head_camera`, `left_wrist_rgbd` → `left_camera` and `right_wrist_rgbd` → `right_camera`, plus fresh finite 25D EEF state and live joints for the camera transform. Check acquisition timestamps and inspect all three images. An already cached frame or an advertised topic alone cannot establish freshness. Use the SDK's decoded color subscriptions (`register_image_callback(..., "color", ..., need_decode=True)`), pose getter (`get_current_cartesian_pose`) and joint getter (`get_current_joints_position`). Leave the stock motion client stopped during these checks. Report any missing feed, failed handshake or bad setting. Correct that component and retry its check once. If it still fails, leave the S1 idle and report the blocker. [Camera and state acquisition](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/controller.py)

For a first installation, this S1 probe uses the controller's decoded camera channels and SDK state getters. It assumes hardware ROS timestamps use the S1's wall clock. Keep the camera viewer open for visual inspection. An outer timeout also bounds unresponsive SDK calls.

```bash
cd /opt/motubrain-s1/src/RWI
timeout 15s python3 - <<'PY'
import time
from types import SimpleNamespace

import cv2
import numpy as np
from core.astribot_api.astribot_client import Astribot
from controllers.hardware.astribot_s1.controller import AstribotS1Robot, _msg_stamp_to_sec
from controllers.hardware.astribot_s1.reset import _read_current_eef

robot = Astribot(freq=50)
names = {"head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"}
seen = {}
subscriptions = []
start = time.time()
deadline = time.monotonic() + 10

def got_image(topic, msg, width, height, pixels):
    stamp = _msg_stamp_to_sec(msg)
    if (stamp is not None and start <= stamp <= time.time() and msg.format.lower() == "jpeg"
            and pixels.dtype == np.uint8 and pixels.shape == (height, width, 3)
            and height > 0 and width > 0):
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        seen[robot.get_camera_name_from_topic_name(topic)] = (stamp, rgb.shape)

for name in names:
    subscriptions.append(robot.register_image_callback(name, "color", got_image, need_decode=True))
eef = _read_current_eef(robot)
joints = AstribotS1Robot._read_qpos_from_sdk(SimpleNamespace(_robot=robot))
assert eef.shape == (25,) and joints.shape == (22,) and all(np.isfinite(x).all() for x in (eef, joints))
while names.difference(seen) and time.monotonic() < deadline:
    time.sleep(0.02)
if names.difference(seen) or time.monotonic() > deadline:
    raise SystemExit(f"S1 feedback deadline expired; missing cameras: {names.difference(seen)}")
print("Fresh three-camera and robot-state feedback", seen)
PY
```

## 4. Run one operator-approved task

1. After configuration, sensor, recording and tunnel checks pass, ask **“Is the robot ready to move, and is the emergency stop within reach?”** Wait for the on-site operator's affirmative reply.
2. Ask exactly **“What would you like the robot to do?”** Wait for the actual task. Start the read-only camera and state monitor before the first action and keep it visible throughout execution.
3. Set `RWI_INSTRUCTION` to the Chinese string below for a matching request. For a different task, use the operator's wording verbatim. The bridge applies the robot-specific template. Launch a fresh client session only after receiving the task.

| Operator request | Exact value of `RWI_INSTRUCTION` |
| --- | --- |
| Pick up the headphones with your right hand and hang them on the stand. | 用右手拿起耳机，将它挂到耳机架上。 |
| Pick up the beige plate on the right with your right hand and stack it on the blue plate in the middle. | 用右手拿起右侧的米色盘子，将它叠放在中间的蓝色盘子上。 |
| Pick up the white charger with your right hand and put it in the pink plate. | 用右手拿起白色充电器，将它放进粉色盘子里。 |
| Pick up the ring-shaped bread with your left hand and put it on the blue plate. | 左手把圆形带孔的面包放到蓝色盘子里 |

In the S1 terminal export the chosen instruction, for example `export RWI_INSTRUCTION='左手把圆形带孔的面包放到蓝色盘子里'` after the matching request. For every launch or authorized retry, including after a configuration edit, run the config test in that same shell. Confirm `AsyncExecutor init: mode=sync` in the startup log.

```bash
cd /opt/motubrain-s1/src/RWI
: "${RWI_INSTRUCTION:?Export the operator-approved task first}"
python3 /opt/motubrain-s1/src/RWI/eef_sync.py && \
  python3 -u -m slave.agent --config /opt/motubrain-s1/src/RWI/eef_sync.py
```

**Stop or fault.** On “pause”, “stop”, “暂停”, feedback loss or unexpected motion, immediately stop this task's client (Ctrl+C/SIGINT) and hold position. Use the physical emergency stop if needed. Wait for `Shutdown done` and client exit. Report the last verified state. If a placement is unclear, stop and inspect the camera view. Wait for a new operator instruction.

**Confirmed success.** Watch the specified hand, release, object count and destination. At confirmed completion, stop policy actions with Ctrl+C and wait for `Shutdown done` and exit. Only then return to the checked ready pose **once** from the same robot environment.

```bash
python3 /opt/motubrain-s1/src/RWI/controllers/hardware/astribot_s1/reset.py --duration 5
```

Use fresh SDK-native feedback to compare against `reset.eef_pose` in `/opt/motubrain-s1/src/RWI/controllers/hardware/astribot_s1/config.yaml`. Require the torso and each wrist within 15 mm and 3° of target and each gripper within 3 SDK closure units. The head follows the effectors during return. Report task outcome, return measurements and any out-of-tolerance component in English. Leave the robot idle. The backend, bridge, sensor services and tunnel can stay running for the next task. [S1 reset implementation](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/reset.py)
