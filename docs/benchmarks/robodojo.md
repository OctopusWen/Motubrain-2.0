# Evaluate Motubrain 2.0 on RoboDojo

The RoboDojo Isaac Sim client sends camera frames, joint state and the task instruction to a bridge, which forwards them to a Motubrain 2.0 policy server and returns the actions it predicts. [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference) provides the bridge, the evaluation launcher and the policy server. The server loads the policy through this repository's `RawPolicy`. [Back to the RoboDojo results](evaluation.md#robodojo)

> **Status.** This guide has not yet been run end to end. The bridge has been tested against RoboDojo's policy server code. No complete run of the released policy inside Isaac Sim has been recorded yet.

## Preparation

Use RealWorldInference at [`81d12f9`](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf). Download a complete model snapshot at a single Hub revision. RWI reads `io_contract` from the snapshot’s `sampling.json` and verifies the selected profile before serving.

- Linux host with an NVIDIA GPU. Isaac Sim 5.1 renders through Vulkan.
- Simulator — a RoboDojo checkout with its Isaac Sim 5.1 environment and assets, installed with RoboDojo's own install guide
- Policy code, bridge and server — [Motubrain-2.0](https://github.com/shengshu-ai/Motubrain-2.0) and [RealWorldInference](https://github.com/shengshu-ai/RealWorldInference)
- Policy bundle — [Motubrain2.0-RoboDojo on Hugging Face](https://huggingface.co/GensPI/Motubrain2.0-RoboDojo)
- Encoders — [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it), and [DA3](https://huggingface.co/depth-anything/DA3-LARGE-1.1)
- Profile — the snapshot’s `profile.json` and `action_normalization.json`. No camera calibration file is needed.

Download the repository. It needs about 39 GB of disk:

```bash
hf download GensPI/Motubrain2.0-RoboDojo --revision 9529a8cb9fc25892ebd651ca13cbc0507d955a47 --local-dir /path/to/motubrain-robodojo
```

The policy server reads these files from the downloaded directory.

```text
/path/to/motubrain-robodojo/
├── action_normalization.json
├── profile.json
├── config.json
├── model.safetensors
└── sampling.json
```

Pass the directory to `--model`. The bundle uses four consistency-model (CM) denoising steps per action chunk, with a video shift of 6 and an action shift of 1.

### GPU memory

The BF16 policy weights alone take about 39 GB, so 24 GB and 32 GB GPUs cannot hold the policy. The frozen encoders and activations come on top of that, and Isaac Sim needs GPU memory of its own. We have not measured the peak for RoboDojo. As a rough reference, a 96 GB GPU (RTX PRO 6000 class) held the same-sized RoboCasa365 policy and its simulator at about 62 GB. If one GPU cannot hold the policy server and Isaac Sim together, put them on separate GPUs (see [step 3](#3-run-the-evaluation)).

## 1. Create the environments

**Simulator environment.** Isaac Sim 5.1 needs its own Python 3.11 environment. Install RoboDojo, its assets and that environment with RoboDojo's install guide, then check the install with `bash $ROBODOJO_ROOT/scripts/robodojo.sh tasks --only-runnable`. The [RoboDojo adapter guide](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/simulation/robodojo) in RealWorldInference lists the Vulkan and container requirements and the environment variables of its optional Isaac Sim runtime script. The simulator environment needs nothing from RealWorldInference or this repository.

**Policy environment.** Use Python 3.10 or later and CUDA-enabled PyTorch 2.9 or later, as in the [inference guide](../usage.md#installation). Install this repository with the geometry extra and the server dependencies:

```bash
python3.12 -m venv /path/to/motubrain-policy-env
/path/to/motubrain-policy-env/bin/python -m pip install -e '/path/to/Motubrain-2.0[geometry]'
/path/to/motubrain-policy-env/bin/python -m pip install 'websockets>=15,<17' opencv-python-headless pyyaml
```

**Bridge.** The bridge runs RoboDojo's MessagePack WebSocket server and needs no GPU or torch, so the policy environment can host it. Add the packages that server imports:

```bash
/path/to/motubrain-policy-env/bin/python -m pip install msgpack msgpack-numpy pydantic h5py
```

Do not install RealWorldInference into any environment. Its launcher puts the checkout on `PYTHONPATH`, and the bridge and the policy server inherit that path.

## 2. Check the policy command

The launcher starts the policy server with the command below. `{port}` is filled in by the launcher. Use the policy environment's absolute interpreter path.

```bash
/path/to/motubrain-policy-env/bin/python -m policy.policy_server \
  --model /path/to/motubrain-robodojo \
  --wan /path/to/Wan2.2_VAE.pth --wan-config /path/to/wan2.2-vae-diffusers-config \
  --text-encoder /path/to/t5gemma-9b-9b-prefixlm-it \
  --da3 /path/to/da3_large.safetensors --da3-config /path/to/da3_large_config.json \
  --policy-id motubrain2-robodojo --port {port}
```

The server defaults to BF16. An original Wan2.2 `.pth` needs `--wan-config`, the Diffusers VAE config directory. Alternatively, pass `--wan Wan-AI/Wan2.2-TI2V-5B-Diffusers --wan-subfolder vae`. The checkpoint uses DA3 geometry features, so `--da3` is required. The profile reads the released ARX X5 normalization from the adjacent `action_normalization.json`.

The profile reads the cameras `cam_high`, `cam_left_wrist` and `cam_right_wrist` in that order. The bridge renames RoboDojo's `cam_head` to `cam_high` by default. The profile uses a sparse nine-frame history with a stride of 16 and predicts 32 steps of 14-dimensional joint actions: six joint positions and the gripper for the left arm, then the same for the right arm. These are RoboDojo's `joint` state and actions, so **always run the simulator with `--action-type joint`**, which is also the launcher's default. The instruction is inserted into the embodiment prompt the model was trained with. The client requests a new chunk after executing all 32 steps, and the bridge sends the frames recorded since the previous request with it.

## 3. Run the evaluation

Run from the RealWorldInference checkout. Start with one task, one seed and one episode:

```bash
cd /path/to/RealWorldInference
export ROBODOJO_ROOT=/path/to/RoboDojo
export ROBODOJO_SIM_ENV=/path/to/envs/robodojo
export BRIDGE_PYTHON=/path/to/motubrain-policy-env/bin/python
bash controllers/simulation/robodojo/run_eval.sh \
  --tasks stack_bowls --seeds 0 --num-episodes 1 --action-type joint --save-video \
  --server-timeout 2400 --policy-cmd '<policy command from step 2>'
```

`ROBODOJO_SIM_ENV` is the Isaac Sim environment's prefix directory or conda environment name. Loading the checkpoint and encoders takes several minutes. `--server-timeout 2400` lets the launcher wait up to 40 minutes instead of the default 15. Results are in `results_merged.json` under the output directory (`outputs/robodojo/<timestamp>` by default). Logs are in `logs/`: the policy server in `logs/policy_w0_e0/policy0.log`, the bridge in `logs/bridge0.log` and each client run in `logs/client_<run>.log`. Head-camera videos are kept in `worker0/exec_videos/` with `--save-video`. Add `--dry-run` to write the job queue and commands without starting anything.

The benchmark covers 42 tasks in five capability dimensions: generalization, memory, precision, long-horizon and open. RealWorldInference names this task set the `official` protocol. Standard tasks run 50 episodes. Each of the 12 generalization tasks runs 25 standard episodes and 25 episodes of its paired `_random` configuration, for 2,100 episodes per seed. The published numbers use three evaluation seeds. Run each seed into its own output directory:

```bash
bash controllers/simulation/robodojo/run_eval.sh \
  --protocol official --seeds <seed> --num-episodes native --action-type joint \
  --num-workers 4 --server-timeout 2400 --output-dir /path/to/results/seed-<seed> \
  --policy-cmd '<policy command from step 2>'
```

`--seeds` also accepts a comma-separated list (`--seeds <seed1>,<seed2>,<seed3>`) for one run over all seeds; its `by_seed` field then reports each seed without the dimension weighting. `--dimension memory,precision` restricts a run to some dimensions.

Each worker runs one Isaac Sim client and one bridge, and with `--policy-cmd` it starts one policy server. Worker `w` renders on GPU `--env-gpu-offset` + `w` and runs its policy server on GPU `--policy-gpu-offset` + `w`. Both offsets default to 0, so the client and the policy server of a worker share a GPU. To give each its own GPU, pass for example `--num-workers 4 --env-gpu-offset 0 --policy-gpu-offset 4` on an eight-GPU host. Keep `--num-envs 1`: every simulated environment needs its own policy server, and a worker starts all of its servers on the same GPU. Policy ports start at `--policy-base-port` (8765) and bridge ports at `--bridge-base-port` (19000). To use a policy server that is already running, for example on another host, start it yourself and pass `--policy-url ws://127.0.0.1:8765` instead of `--policy-cmd`, with one URL per worker. The server listens only on `127.0.0.1`, so forward the port over SSH when it runs on another host.

A run is finished when `run_eval.sh` exits with status 0 and `num_failed_items` in `results_merged.json` is 0. Rerun with the same `--output-dir` to resume: task and seed pairs with a complete result are skipped. `success_rate` is the mean over the five dimensions, and `by_dimension` reports each dimension. Average them across the three seeds to compare with the [published table](evaluation.md#robodojo).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Missing normalization or SHA-256 mismatch | Restore `action_normalization.json` and `profile.json` from the same revision as the weights and contract. |
| `Motubrain inference requires a finite 14-D state` | The client runs with `--action-type ee`; use `--action-type joint` |
| `joint action last dimension must be 14, ...` or `ee action last dimension must be 16, ...` | Same cause; the policy returns 14-dimensional joint actions |
| `Missing camera views: cam_high, ...` | A `--view-map-json` override renamed the cameras; keep the default map `cam_head`, `cam_left_wrist`, `cam_right_wrist` → `cam_high`, `cam_left_wrist`, `cam_right_wrist` |
| `pass --config to select the matching architecture` | Pass the downloaded bundle directory to `--model` and keep its weights and JSON files together |
| A Wan2.2 `.pth` tries to download the `Wan-AI/Wan2.2-TI2V-5B-Diffusers` config | Pass `--wan-config` with a local copy of the Wan2.2 Diffusers VAE config directory |
| `supply --da3 exactly when the checkpoint uses geometry features` | Pass `--da3` (and `--da3-config` for a local weight file) |
| `infer requires a valid obs_bytes length` in the bridge or policy log | One request exceeded the policy server's 64 MiB limit. The profile asks for uncompressed images, and each request carries up to 32 frames from each of the three cameras, so camera frames must stay below about 230,000 pixels (640 × 360 fits, 640 × 480 does not). The bridge has no option to compress or resize images. |
| CUDA out of memory | Put the policy server on its own GPU with `--policy-gpu-offset`, or start it elsewhere and pass `--policy-url` |
| `policy server ... is not reachable` or `bridge ... not ready` | Check `logs/policy_w0_e0/policy0.log` and `logs/bridge0.log`; raise `--server-timeout` if the model is still loading |
| `policy already has an active slave` in the bridge log | Two environments share one policy server; keep `--num-envs 1` or give each environment its own URL |
| Non-zero exit or `num_failed_items` above 0 | In `failures` in `results_merged.json`, read the entries whose `status` is `failed` and their `reason`, then the client log each one names. `failures` also lists completed tasks with unsuccessful episodes. |

For Isaac Sim rendering, cache and XPolicyLab import errors, see the troubleshooting section of the [RoboDojo adapter guide](https://github.com/shengshu-ai/RealWorldInference/tree/81d12f9635bbe5183be9567e3d432f5e9d925eaf/controllers/simulation/robodojo).
