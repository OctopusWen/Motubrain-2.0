# Evaluate Motubrain 2.0 on RoboTwin 2.0

The RoboTwin 2.0 simulator sends camera frames, end-effector poses, the head-camera transform and the task instruction to a Motubrain 2.0 policy server, then executes the actions it receives. [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference) provides the simulator worker, the evaluation launcher and the policy server. The server loads the policy through this repository's `RawPolicy`. [Back to the RoboTwin 2.0 results](evaluation.md#robotwin-20)

## Preparation

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf). Download a complete model snapshot at a single Hub revision. RWI reads `io_contract` from the snapshot’s `sampling.json` and verifies the selected profile before serving.

- Linux host with an NVIDIA GPU. The SAPIEN simulator renders through Vulkan.
- Policy code and server — [Motubrain-2.0](https://github.com/shengshu-ai/Motubrain-2.0) and [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference)
- Policy weights — the four-step DMD student from the [RoboTwin 2.0 model card](https://huggingface.co/GensPI/Motubrain2.0-RoboTwin2.0), with its inference configuration and the action statistics `rw_n2_q1.json`
- Encoders — [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it), and [DA3](https://huggingface.co/depth-anything/DA3-LARGE-1.1)
- Profile — the snapshot’s `profile.json` and its adjacent `rw_n2_q1.json`. No camera calibration file is needed: the simulator sends the head-camera transform with every observation.

Download the snapshot. It needs about 39 GB of disk:

```bash
hf download GensPI/Motubrain2.0-RoboTwin2.0 --revision e3bd9b76c091f9ac204f5b107d134ff218ad2ebf \
  --local-dir /path/to/motubrain-robotwin
```

```text
/path/to/motubrain-robotwin/
├── config.json
├── model.safetensors
├── profile.json
├── rw_n2_q1.json
└── sampling.json
```

Pass the downloaded directory to `--model`. It contains the native policy and its four-step CM sampler settings.

### GPU memory

The BF16 policy weights alone take about 39 GB, so 24 GB and 32 GB GPUs cannot hold the policy. The frozen encoders, activations and a RoboTwin scene, which holds several GB, come on top of that. We have not yet measured the peak for this release. A 96 GB GPU (RTX PRO 6000 class) held the same-sized RoboCasa365 policy and its simulator at about 62 GB. If one GPU cannot hold both, run the policy server on another GPU or host and pass its address to the launcher with `--policy-url` (see [step 3](#3-run-the-evaluation)).

## 1. Create the two environments

**Simulator environment.** RoboTwin pins its own torch, SAPIEN, mplib and curobo stack, so give it a separate Python 3.10 environment. Follow the [RoboTwin 2.0 adapter guide](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/simulation/robotwin) in RealWorldInference. It lists the supported RoboTwin commit, the asset download (about 16 GB), the curobo build and the Vulkan requirements.

**Policy environment.** Use Python 3.10 or later and CUDA-enabled PyTorch 2.9 or later, as in the [inference guide](../usage.md#installation). Install this repository with the geometry extra and the server dependencies:

```bash
python3.12 -m venv /path/to/motubrain-policy-env
/path/to/motubrain-policy-env/bin/python -m pip install -e '/path/to/Motubrain-2.0[geometry]'
/path/to/motubrain-policy-env/bin/python -m pip install 'websockets>=15,<17' opencv-python-headless pyyaml
```

Do not install RealWorldInference into either environment. Its launcher puts the checkout on `PYTHONPATH`, and the policy server inherits that path.

## 2. Check the policy command

The launcher starts the policy server with the command below. `{port}` is filled in by the launcher. Use the policy environment's absolute interpreter path.

```bash
/path/to/motubrain-policy-env/bin/python -m policy.policy_server \
  --model /path/to/motubrain-robotwin \
  --wan /path/to/Wan2.2_VAE.pth --wan-config /path/to/wan2.2-vae-diffusers-config \
  --text-encoder /path/to/t5gemma-9b-9b-prefixlm-it \
  --da3 /path/to/da3_large.safetensors --da3-config /path/to/da3_large_config.json \
  --policy-id motubrain2-robotwin --port {port}
```

The server uses BF16. The released sampling recipe selects four-step consistency sampling with a video shift of 6 and an action shift of 1, the settings on the model card. An original Wan2.2 `.pth` needs `--wan-config`, the Diffusers VAE config directory. Alternatively, pass `--wan Wan-AI/Wan2.2-TI2V-5B-Diffusers --wan-subfolder vae`. The checkpoint uses DA3 geometry features, so `--da3` is required.

The profile reads the simulator cameras `cam_high`, `cam_left_wrist` and `cam_right_wrist` in that order. It uses the current frame of each view and predicts 24 steps of 16-dimensional actions: `[xyz, quaternion xyzw, gripper]` for the left arm, then the same for the right arm. The model predicts the two poses relative to the current pose, expressed in the head-camera frame. The server converts them to world-frame targets with the observed state and the head-camera transform. Both come from RoboTwin's `--action-type eef` observations, so **always run the simulator with `--action-type eef`**. The instruction is passed to the model unchanged. The simulator requests a new chunk after executing all 24 steps.

## 3. Run the evaluation

Run from the RealWorldInference checkout. Start with one task and two episodes:

```bash
cd /path/to/RealWorldInference
export ROBOTWIN_DIR=/path/to/RoboTwin
export SIM_PYTHON=/path/to/envs/RoboTwin/bin/python
bash controllers/simulation/robotwin/run_eval.sh \
  --tasks beat_block_hammer --num-episodes 2 --action-type eef --save-video \
  --policy-timeout 2400 --policy-cmd '<policy command from step 2>'
```

Loading the checkpoint and encoders takes several minutes. `--policy-timeout 2400` lets the launcher wait up to 40 minutes. Per-episode results are in `worker0/results.json` and videos in `worker0/exec_videos/` under the output directory (`outputs/sim/robotwin/<timestamp>` by default).

The benchmark covers the 50 RoboTwin 2.0 tasks in two settings, each with 100 episodes per task: clean scenes (`demo_clean`) and randomized scenes (`demo_randomized`, with cluttered tables, random backgrounds, lighting and table height). The policy was trained on clean demonstrations only. Run the two settings separately:

```bash
for SETTING in demo_clean demo_randomized; do
  bash controllers/simulation/robotwin/run_eval.sh \
    --task-config "$SETTING" --num-episodes 100 --action-type eef \
    --set instruction_index=null \
    --num-workers 8 --policy-timeout 2400 --output-dir /path/to/results/$SETTING \
    --policy-cmd '<policy command from step 2>'
done
```

Every task starts at seed 100000. A seed whose scripted expert fails is skipped, and the next seed is tried, so each episode runs on a solvable scene. `--set instruction_index=null` draws one of RoboTwin's seen instructions at random for each episode, as RoboTwin's own `script/eval_policy.py` does. Without it, every episode uses the first instruction.

Each worker renders on its own GPU and starts its own policy server, so every GPU needs room for both. To use a policy server that is already running, for example on another host, start it yourself and pass `--policy-url ws://127.0.0.1:8765` with a single worker. The server listens only on `127.0.0.1`, so forward the port over SSH when it runs on another host.

A run is finished when `results_merged.json` in the output directory has `"complete": true`. It reports the success rate of each task and the average over tasks. The [published mean](evaluation.md#robotwin-20) weights the clean and randomized averages equally.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Missing profile or statistics, or SHA-256 mismatch | Restore `profile.json` and `rw_n2_q1.json` from the same model revision as the weights and contract. |
| `Motubrain inference requires a finite 16-D state` | The simulator runs with the default `qpos` actions; add `--action-type eef` |
| `This profile requires observation.kwargs['camera_extrinsic']` | Same cause: only `--action-type eef` observations carry the head-camera transform |
| `action dim 16 does not match controller dim 14` | Same cause; the policy returns 16-dimensional EEF actions |
| `Missing camera views: cam_left_wrist, ...` | The task config does not collect wrist cameras; keep `camera.collect_wrist_camera: true` |
| `pass --config to select the matching architecture` | Pass the downloaded directory containing `config.json`, `model.safetensors` and `sampling.json` to `--model` |
| A Wan2.2 `.pth` tries to download the `Wan-AI/Wan2.2-TI2V-5B-Diffusers` config | Pass `--wan-config` with a local copy of the Wan2.2 Diffusers VAE config directory |
| `supply --da3 exactly when the checkpoint uses geometry features` | Pass `--da3` (and `--da3-config` for a local weight file) |
| CUDA out of memory | The policy server and the simulator share each worker's GPU; start the server on another GPU and pass `--policy-url` |
| `policy server ... is not reachable` | Check `logs/policy0.log` in the output directory; raise `--policy-timeout` if the model is still loading |
| `"complete": false` | Read `problems` in `results_merged.json`, then the worker logs |

For simulator installation errors such as Vulkan, curobo or asset problems, see the troubleshooting table in the [RoboTwin 2.0 adapter guide](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/simulation/robotwin).
