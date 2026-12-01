# Run Motubrain 2.0 on Astribot S1

The GPU host predicts actions. The Astribot S1 sends camera frames and robot state to the GPU over an SSH tunnel, then executes the actions it receives.

## Quick start on a previously deployed pair

Use the SSH aliases and deployment directories from the last run. Start the first two actions in parallel.

1. **On the GPU**, reuse the running Distill policy for this S1 on `127.0.0.1:8765`. If it is stopped, start the saved service or launcher with the existing Python environment and weights. For a saved systemd user unit, `systemctl --user start "$POLICY_UNIT"` also succeeds when the unit is already active. Set `POLICY_UNIT` to its saved name and `HF_HUB_OFFLINE=1` in the service environment. Report a port conflict if a different service owns the port.
2. **On the S1**, source the saved ROS 2 Humble, SDK and client environment (for example, `source ./robot-env.sh` in the deployment directory). Bring up any stopped camera or state publishers with their saved startup commands. Reuse the [SSH tunnel](#ssh-tunnel) or open it in the direction that worked last time. Keep the motion client idle.
3. Once the policy is listening, run the [readiness check](#readiness-check) once from the S1, then continue to [step 3](#3-execute-one-task). Between tasks, keep the policy, sensor services and tunnel running.

For back-to-back tasks, prepare one SSH control shell and the read-only camera and state monitor while waiting for the operator. Reuse the deployment's saved task supervisor when it supports the requested hand and task. Once the instruction arrives, export it and run the step 3 launch check. Keep the monitor running alongside the client so the operator can see the grasp and release.

Use the setup below for a new pair or just the component that is missing. With separate host agents, give step 1 to the GPU agent and step 2 to the S1 agent. Save the working SSH targets, launch commands and asset paths with the deployment for the next start.

## Preparation

### GPU host (NVIDIA RTX PRO 6000)

- Policy code and server — [Motubrain-2.0](https://github.com/shengshu-ai/Motubrain-2.0) and [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference)
- Policy weights — [Motubrain2.0-Distill](https://huggingface.co/GensPI/Motubrain2.0-Distill)
- Encoders — Wan VAE, T5Gemma, and DA3
- Robot-specific file — head-camera mount calibration for this physical S1

### Robot (Astribot S1)

- Robot client — [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference)
- Runtime — ROS 2 Humble and the Astribot SDK
- Connection — an authorized SSH login in either direction between the two hosts

## 1. Start the policy

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf) for checkpoint contract support. Reuse the Motubrain-2.0 checkout and the policy Python environment. On a new GPU, install the policy with DA3 geometry support once in a persistent environment. [GPU installation](https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/usage.md#installation)

Stop at the first usable copy of the requested Distill revision. For the released bundle, check that `model.safetensors`, `config.json`, `sampling.json` (with `io_contract`), `astribot_s1_profile.json` and `astribot_s1_action_stats.json` are readable and nonempty. File metadata is sufficient for this lookup. Export the resolved directory as `NEW_CHECKPOINT_PATH` in the saved launcher.

1. Use `NEW_CHECKPOINT_PATH` from the environment or the previous launcher. If that path has moved, check earlier deployments such as `~/deployments/*/snapshots/GensPI-Motubrain2.0-Distill/<revision>/` and the configured shared model directory. A snapshot belonging to another S1 deployment can supply the same policy weights. Keep the calibration for the S1 in use.
2. Look in the Hugging Face cache from the policy environment. The command below uses `HF_HUB_CACHE` or the Hub cache under `HF_HOME` (normally `~/.cache/huggingface/hub`). Export `DISTILL_REVISION` with the saved commit if one was pinned. [Hub cache reference](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download#huggingface_hub.snapshot_download)

   ```bash
   python - <<'PY'
   import os
   from huggingface_hub import snapshot_download

   print(snapshot_download("GensPI/Motubrain2.0-Distill",
                           revision=os.getenv("DISTILL_REVISION"), local_files_only=True))
   PY
   ```

3. If a file is still missing, fetch only that file from the same revision into the existing bundle or cache. For example, a missing `sampling.json` requires only that JSON. Apply the same lookup order to Wan VAE, T5Gemma (including its tokenizer) and DA3 (including its config).

Set `POLICY_PYTHON` to the policy interpreter and `POLICY_GPU` to the selected RTX PRO 6000 or the deployment’s saved GPU placement. Restore `MOTUBRAIN2_WAN_VAE`, `MOTUBRAIN2_TEXT_ENCODER` and `MOTUBRAIN2_DA3` from the launcher environment. Use the normalization statistics beside the release profile. Clear any saved `MOTUBRAIN2_ACTION_STATS_PATH` or `MOTUBRAIN2_IO_CONTRACT` override and set `RWI_ASTRIBOT_HEAD_CAMERA_CALIB_PATH` to this S1’s measured calibration.

If the saved launcher offloads model blocks to the CPU, it transfers those weights during each prediction. When one GPU has enough free memory for the policy, encoders and inference buffers, benchmark keeping them on that GPU. Compare response times and predicted actions on the same recorded observations before selecting the placement for live tasks.

With the local assets configured, start the policy from the RealWorldInference root in its service or a persistent terminal. [Policy launcher and encoder options](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/run_motubrain2_policy.sh)

```bash
HF_HUB_OFFLINE=1 MOTUBRAIN2_POLICY_PORT=8765 ./run_motubrain2_policy.sh
```

Distill runs all four DiT forwards by default. Base enables velocity caching with thresholds 0.95 and 0.93. To opt in on Distill, copy the launcher to your deployment, preserve its checkpoint, calibration and encoder arguments, and append `set -- "$@" --dit-cache` just before its final `exec "$@"`. Use `--no-dit-cache` to force full forwards on Base. For a four-step chunk, only the last forward can be skipped. Compare the decoded actions on a recorded observation with the same seed before enabling caching for live control.

On first startup, confirm BF16, four-step consistency sampling, video shift 6 and action shift 1. The current startup log should reach `Listening on ws://127.0.0.1:8765`. Before reusing a service, confirm its startup log reports the verified Distill weight and the `astribot_s1` contract. The robot sends raw task text and RWI applies that profile’s instruction template once.

## 2. Prepare the robot

On first setup, source ROS 2 Humble and the installed Astribot SDK, activate the robot client environment, and install any missing dependencies from `slave-requirements.txt`. Save that environment with `RWI_POLICY_URL=ws://127.0.0.1:8765` and record the installed camera and state startup commands. If the S1 exposes the camera-only service below, use it when its cameras are stopped.

```bash
timeout 5s ros2 service call /astribot_camera_control std_srvs/srv/SetBool '{data: true}'
```

In the RealWorldInference root, create `eef_sync.py` from `configs/robots/astribot_s1/eef_rtc.py` if needed. Set `ASYNC_MODE = "sync"` and set both `gripper_left_full_close_threshold=20.0` and `gripper_right_full_close_threshold=20.0` in `ControllerConfig`. Apply these settings to existing deployments too.

Enable binary control for both hands from the first pickup. In SDK closure units, each gripper commands 0 (open) below 20.0 and 100 (closed) at or above 20.0. Run this once from the S1 client's RealWorldInference checkout to update the outgoing EEF commands after conversion to SDK units. [RealWorldInference S1 controller](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/controller.py)

```bash
python3 - <<'PY'
from pathlib import Path

path = Path("controllers/hardware/astribot_s1/controller.py")
source = path.read_text(encoding="utf-8")
previous = "out[..., index] = np.where(value >= threshold, 100.0, value)"
binary = "out[..., index] = np.where(value >= threshold, 100.0, 0.0)"

if source.count(previous) == 1 and binary not in source:
    path.write_text(source.replace(previous, binary, 1), encoding="utf-8")
elif previous in source or source.count(binary) != 1:
    raise SystemExit("Inspect _apply_eef_gripper_full_close in the S1 controller.")
PY
```

Save or update this configuration check in the RealWorldInference root. Preflight and launch both use it to check the thresholds and the controller's binary outputs without connecting to the robot.

```bash
cat > check_eef_sync.py <<'PY'
from types import SimpleNamespace

import numpy as np

from controllers.hardware.astribot_s1.controller import AstribotS1Robot
from eef_sync import config

mode = config.action.async_mode
left = config.controller.gripper_left_full_close_threshold
right = config.controller.gripper_right_full_close_threshold
if (mode, left, right) != ("sync", 20.0, 20.0):
    raise SystemExit(
        "Set ASYNC_MODE to 'sync' and both gripper full-close thresholds "
        "to 20.0 in eef_sync.py."
    )

# Test outgoing SDK closure values for the 25D Cartesian EEF configuration.
controller = SimpleNamespace(_gripper_full_close_thresholds=(left, right))
targets = np.zeros((3, 25))
grippers = [16, 24]
targets[:, grippers] = [[19.9, 100.0], [20.0, 20.0], [100.0, 19.9]]
commands = AstribotS1Robot._apply_eef_gripper_full_close(controller, targets)
if not np.array_equal(commands[:, grippers], [[0, 100], [100, 100], [100, 0]]):
    raise SystemExit("Apply the binary gripper assignment in the S1 controller.")
print(f"async_mode={mode} left_threshold={left} right_threshold={right} binary_grippers=ok")
PY
```

Preview the ready pose on first setup or after changing `reset.eef_pose` in `controllers/hardware/astribot_s1/config.yaml`. The dry run reads the target without moving the robot.

```bash
python3 controllers/hardware/astribot_s1/reset.py --dry-run
```

### SSH tunnel

Reuse the saved forward on the S1’s `127.0.0.1:8765`. When it is absent, run **one** of the commands below. Set the target variable to the SSH alias or `user@host` for that direction. Use the alias’s configured port or add `-p` for a non-default port.

```bash
# From the S1 when it has SSH access to the GPU
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8765:127.0.0.1:8765 "$GPU_SSH_TARGET"
```

```bash
# From the GPU when it has SSH access to the S1
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -R 127.0.0.1:8765:127.0.0.1:8765 "$S1_SSH_TARGET"
```

### Readiness check

Run one read-only pass from the **S1**, in the client environment and RealWorldInference root, with the motion client idle.

- Run `RWI_INSTRUCTION=preflight python3 check_eef_sync.py`. It must report `async_mode=sync left_threshold=20.0 right_threshold=20.0 binary_grippers=ok`.
- Use the saved sensor probe to collect one fresh, decoded image from **each** of the head, left wrist and right wrist cameras and a fresh, finite robot state through the same subscriptions the client uses. Give all four a single 10-second window once the publishers are up. Finish as soon as all four arrive and report any missing feed on timeout. On a deployment with a local `read_feedback.py` helper, run `timeout 10s python3 -u read_feedback.py`. On first setup, save the equivalent read-only ROS or SDK probe for this S1. The client's camera keys are `head_camera`, `left_camera` and `right_camera`.
- After the GPU is listening, run `python3 check_policy_tunnel.py`. One WebSocket `hello` and a matching `ready` verify both the forward and the policy endpoint.

If the tunnel helper is missing, save it once as `check_policy_tunnel.py` in the RealWorldInference root.

```python
import asyncio
import json
import uuid

import websockets


async def check_tunnel():
    session = uuid.uuid4().hex
    hello = {
        "type": "hello",
        "session_id": session,
        "payload": {"protocol_version": 1, "instruction": "preflight"},
    }
    async with websockets.connect(
        "ws://127.0.0.1:8765", open_timeout=3, close_timeout=1
    ) as ws:
        await ws.send(json.dumps(hello))
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
    if (reply.get("type"), reply.get("session_id")) != ("ready", session):
        raise SystemExit(f"Unexpected policy reply: {reply}")
    print("Policy tunnel ready")


asyncio.run(check_tunnel())
```

If a check fails, report the exact connection, feed or setting. Fix the affected component and retry only that check once. If it still fails, report the blocker and leave the motion client idle. Reserve dependency audits, recorded inference and DDS troubleshooting for a separate diagnostic run.

## 3. Execute one task

This test uses synchronous control (`sync`, RTC off). The Astribot S1 finishes each action sequence before requesting the next one.

```text
Speak to the on-site operator in English. After the configuration, tunnel, camera
and state checks pass, ask the operator to reply when the robot is ready to move
and the emergency stop is within reach. Wait for that reply, then ask exactly
“What would you like the robot to do?” Wait for the task before launching.

Start monitoring the live cameras and robot state before the first action. For a
placement, watch the specified hand release the requested objects and confirm
their number and destination in the camera view. Two bread slices released
together count as two when both are visible on the plate.

If the reply describes one of the examples below, export its exact Chinese policy
instruction as RWI_INSTRUCTION. For another task, set RWI_INSTRUCTION to the
operator's wording. For every launch, including retries, run this command from
the RealWorldInference root. It starts the client only if the configuration
check passes with the task instruction in the current environment.

python3 check_eef_sync.py && python3 -u -m slave.agent --config eef_sync.py

Confirm “AsyncExecutor init: mode=sync” in the startup log. If the operator says
“pause”, “stop” or “暂停”, stop the active motion immediately and hold the current
pose until the next operator instruction. For a running policy client, send
Ctrl+C (SIGINT) to that client and wait for “Shutdown done”. On a fault or loss
of feedback, stop in place and report the last verified state. If a placement
is unclear, stop and check the camera view while the robot holds position.

On confirmed success, stop policy actions automatically, at the final release
for a placement. The final motion is one return to the configured S1 ready
pose. If the installed client has a verified SIGUSR1 handler that performs
this return, send SIGUSR1 to this task's client and let the handler finish.
With the stock client, send Ctrl+C (SIGINT) to this task's client. Wait for
“Shutdown done” and for the client to exit, then run this command once from
the RealWorldInference root in the same robot environment.

python3 controllers/hardware/astribot_s1/reset.py --duration 5

Verify the return against reset.eef_pose using fresh robot state. For this
workflow, the torso and each wrist must be within 15 mm and 3 degrees of their
targets, and each gripper within 3 SDK closure units. The head follows the
effectors during the return. Report the task result and whether the return
passed, including any out-of-tolerance measurement. Leave the robot idle until
the next operator instruction.
```

| Example operator reply | `RWI_INSTRUCTION` |
| --- | --- |
| Pick up the headphones with your right hand and hang them on the stand. | 用右手拿起耳机，将它挂到耳机架上。 |
| Pick up the beige plate on the right with your right hand and stack it on the blue plate in the middle. | 用右手拿起右侧的米色盘子，将它叠放在中间的蓝色盘子上。 |
| Pick up the white charger with your right hand and put it in the pink plate. | 用右手拿起白色充电器，将它放进粉色盘子里。 |
| Pick up the ring-shaped bread with your left hand and put it on the blue plate. | 左手把圆形带孔的面包放到蓝色盘子里 |

Keep the GPU policy server and SSH tunnel running between tasks. The robot-side return uses the [S1 reset routine](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/reset.py) and its [configured ready pose](https://github.com/shengshu-ai/RealWorldInference/blob/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/hardware/astribot_s1/config.yaml#L74-L108).
