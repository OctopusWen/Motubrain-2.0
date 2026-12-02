# Evaluate Motubrain 2.0 on EBench

EBench evaluates one policy on **19 mobile manipulation tasks and 7 dexterous tabletop tasks**. The simulator provides four synchronized camera streams, robot state and a task instruction. The evaluation client returns the policy's commands to the simulator. The Motubrain 50k-step EMA checkpoint achieved **73.5% overall success** and **83.5/100 overall Score** across 510 official episodes. [Results by task family](evaluation.md#ebench)

## Preparation

- **Evaluation service.** For the official held-out evaluation, register on the EBench platform and use its online submission workflow to obtain an evaluation endpoint and task ID. Install the matching GenManip client in the environment that will connect to the service. [EBench setup](https://sage-physicalai.github.io/EBench-doc/) · [Client and online evaluation workflow](https://github.com/InternRobotics/genmanip-client#online-evaluation-workflow)
- **Policy.** Obtain the four-view EBench EMA checkpoint, its architecture configuration, the matching EBench robot profile and action normalization. Install Motubrain with the geometry extra on a CUDA host and provide the Wan VAE, T5Gemma and DA3 encoders. [Policy installation](../usage.md#installation) · [Profile and observation format](../usage.md#bring-your-own-data)
- **Rollout adapter.** Supply a Motubrain adapter for the GenManip client. It must map the four views and robot state into policy observations and translate decoded commands into the benchmark action format. This repository does not ship that adapter or the benchmark weights.

## 1. Map the four camera views

| Input in the EBench observation | Policy view | Target image area |
| --- | --- | ---: |
| `overlook_camera_view` | Head | 120,000 pixels |
| `left_camera_view` | Left wrist | 30,000 pixels |
| `right_camera_view` | Right wrist | 30,000 pixels |
| `top_camera_view` | Overhead | 120,000 pixels |

The checkpoint retains the pretrained embeddings for head and wrist views and adds a fourth embedding for the overhead camera during fine-tuning. At inference, load all four learned embeddings from the checkpoint. The resize targets are **areas per image**. Supply frames from the same observation time and use the EBench profile's `causal_5_to_2` history with frame stride 3.

## 2. Check one prediction

Keep the architecture configuration beside the weight file. Point the command to an episode-indexed observation and a profile with the EBench controller mapping and normalization.

```bash
python -m motubrain2.inference \
  --model /path/to/ebench/model.safetensors \
  --profile /path/to/ebench/profile.json \
  --input /path/to/ebench/observation.json \
  --wan Wan-AI/Wan2.2-TI2V-5B-Diffusers --wan-subfolder vae \
  --text-encoder google/t5gemma-9b-9b-prefixlm-it \
  --da3 depth-anything/DA3-LARGE-1.1 --device cuda --bf16 \
  --sampler euler --steps 30 --video-shift 6 --action-shift 1 \
  --output /path/to/ebench/prediction.safetensors
```

Inspect `decoded_action` in controller units and `decoded_valid` before passing commands to the client. Verify the arm, gripper and mobile-base fields against the profile. The EBench checkpoint's 55 model coordinates are an internal representation.

## 3. Run and score the official evaluation

With the GenManip client installed, set `EBENCH_BASE_URL`, `EBENCH_TOKEN` and `EBENCH_TASK_ID` from your evaluation account. Submit once and keep the returned endpoint and task ID for the policy worker:

```bash
gmp online submit \
  --base_url "${EBENCH_BASE_URL:?}" --token "${EBENCH_TOKEN:?}" \
  --task_id "${EBENCH_TASK_ID:?}" --model_name Motubrain-2.0 \
  --model_type VLA --benchmark_set EBench --print_endpoint
```

1. Connect your policy-backed evaluation client to the assigned endpoint with the task ID and credentials for your submission. The upstream `gmp eval` example uses fake actions for a connectivity check. For a scored rollout, invoke Motubrain from the client's action callback. [EBench policy integration and reference clients](https://github.com/InternRobotics/EBench)
2. On episode reset, reset the policy and camera history. For each action request, send the current synchronized observation and instruction to the policy, then pass decoded controller actions back to the simulator. Inspect one episode trace for camera order and action alignment before evaluating the full set.
3. Confirm that the submission contains **510 distinct official episodes across all 26 tasks**. Record success rate (task completion) and Score (partial progress on a 0–100 scale) for each task. Average the task metrics within each family and over all 26 tasks for the overall result.

| Reported metric | Mobile (19 tasks) | Tabletop (7 tasks) | Overall (26 tasks) |
| --- | ---: | ---: | ---: |
| Success rate (%) | 72.7 | 75.7 | **73.5** |
| Score (0–100) | 83.3 | 84.0 | **83.5** |

The EMA checkpoint ranked highest on both overall metrics among the methods compared in the technical report. [Full comparison](evaluation.md#ebench)
