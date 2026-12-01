# Evaluate Motubrain 2.0 on RoboCasa365

The RoboCasa365 simulator sends camera frames, robot state and the task instruction to a Motubrain 2.0 policy server, then executes the actions it receives. [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference) provides the simulator worker, the evaluation launcher and the policy server. The server loads the policy through this repository's `RawPolicy`. [Back to the RoboCasa365 results](evaluation.md#robocasa365)

## Preparation

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf). Download a complete model snapshot at a single Hub revision. RWI reads `io_contract` from the snapshot’s `sampling.json` and verifies the selected profile before serving.

- Linux host with an NVIDIA GPU. The MuJoCo simulator renders through EGL.
- Policy code and server — [Motubrain-2.0](https://github.com/shengshu-ai/Motubrain-2.0) and [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference)
- Policy weights — the native [RoboCasa365 model bundle](https://huggingface.co/GensPI/Motubrain2.0-RoboCasa365)
- Encoders — [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it), and [DA3](https://huggingface.co/depth-anything/DA3-LARGE-1.1)
- Profile — the snapshot’s `profile.json`. This model requires neither a separate statistics file nor camera calibration.

Download the weights. They need about 39 GB of disk:

```bash
hf download GensPI/Motubrain2.0-RoboCasa365 --revision d1befe29b44ecdbe0241f4973d961ca2c2be2cb5 \
  --local-dir /path/to/motubrain-robocasa365
```

Pass the downloaded directory to `--model`. It contains the policy weights (`model.safetensors`), architecture (`config.json`) and four-step CM sampler settings (`sampling.json`).

### GPU memory

One 96 GB GPU (RTX PRO 6000 class) held both the policy server and the simulator. Peak memory was about 62 GB. Only the policy server needs most of that memory. The simulator can share its GPU when about 64 GB is free. Otherwise, run the policy server on another GPU or host and pass its address to the launcher with `--policy-url` (see [step 3](#3-run-the-evaluation)).

## 1. Create the two environments

**Simulator environment.** robocasa pins its own NumPy, MuJoCo and robosuite versions, so give it a separate Python 3.11 environment. Follow the [RoboCasa365 adapter guide](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/simulation/robocasa365) in RealWorldInference. It lists the supported robocasa and robosuite commits, the kitchen asset download (about 23 GB) and the EGL packages.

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
  --model /path/to/motubrain-robocasa365 \
  --wan /path/to/Wan2.2_VAE.pth --wan-config /path/to/wan2.2-vae-diffusers-config \
  --text-encoder /path/to/t5gemma-9b-9b-prefixlm-it \
  --da3 /path/to/da3_large.safetensors --da3-config /path/to/da3_large_config.json \
  --port {port}
```

The server uses BF16. The released sampling recipe selects four-step consistency sampling with a video shift of 6 and an action shift of 1. An original Wan2.2 `.pth` needs `--wan-config`, the Diffusers VAE config directory. Alternatively, pass `--wan Wan-AI/Wan2.2-TI2V-5B-Diffusers --wan-subfolder vae`.

The profile maps the simulator cameras `cam_agentview_left`, `cam_eye_in_hand` and `cam_agentview_right` to the head, right-wrist and side views. It uses a sparse five-frame history with a stride of three and predicts 72 steps of 12-dimensional RoboCasa actions. The simulator requests a new chunk after executing all 72 steps.

## 3. Run the evaluation

Run from the RealWorldInference checkout. Start with one task and two episodes:

```bash
cd /path/to/RealWorldInference
SIM_PYTHON=/path/to/envs/robocasa/bin/python \
bash controllers/simulation/robocasa365/run_eval.sh \
  --tasks CloseFridge --num-episodes 2 --split target \
  --policy-cmd '<policy command from step 2>'
```

Loading the checkpoint and encoders takes several minutes; the launcher waits up to 30 minutes by default (`--policy-timeout`). In our test, both `CloseFridge` episodes succeeded.

The benchmark covers 50 tasks: Atomic Seen (18), Composite Seen (16) and Composite Unseen (16). RealWorldInference names this task set `target50` and evaluates it on the `target` split with 50 episodes per task. The published numbers use three evaluation seeds. Set the seed of each run with `--set seed=<seed>`:

```bash
SIM_PYTHON=/path/to/envs/robocasa/bin/python \
bash controllers/simulation/robocasa365/run_eval.sh \
  --task-set target50 --split target --num-episodes 50 --set seed=<seed> \
  --num-workers 8 --output-dir /path/to/results/seed-<seed> \
  --policy-cmd '<policy command from step 2>'
```

Each worker renders on its own GPU and starts its own policy server, so every GPU needs room for both. To use a policy server that is already running, for example on another host, start it yourself and pass `--policy-url ws://127.0.0.1:8765` with a single worker. The server listens only on `127.0.0.1`, so forward the port over SSH when it runs on another host.

A run is finished when `results_merged.json` in the output directory has `"complete": true`. Its `by_subset` field reports the three task groups. Average each group and the overall score across the three seeds to compare with the [published table](evaluation.md#robocasa365).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `pass --config to select the matching architecture` | Pass the downloaded native model directory to `--model` |
| A Wan2.2 `.pth` tries to download the `Wan-AI/Wan2.2-TI2V-5B-Diffusers` config | Pass `--wan-config` with a local copy of the Wan2.2 Diffusers VAE config directory |
| `an original Wan2.2 .pth needs its 48-channel residual VAE config` | `--wan-config` points to a different VAE; use the Wan2.2 VAE config |
| `supply --da3 exactly when the checkpoint uses geometry features` | Pass `--da3` (and `--da3-config` for a local weight file) for this checkpoint |
| `policy server ... is not reachable` | Check `logs/policy0.log` in the output directory; raise `--policy-timeout` if the model is still loading |
| `"complete": false` | Read `problems` and `missing_tasks` in `results_merged.json`, then the worker logs |

For simulator installation errors, see the troubleshooting table in the [RoboCasa365 adapter guide](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/simulation/robocasa365).
