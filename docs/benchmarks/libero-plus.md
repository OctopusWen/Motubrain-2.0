# Evaluate Motubrain 2.0 on LIBERO-Plus

LIBERO-Plus measures whether a policy can still solve the same manipulation task when the scene, instruction, or robot changes. The Motubrain student takes two camera views and an instruction and predicts a chunk of seven-dimensional actions in four denoising steps. It solved **9,538 of 10,030 variants (95.1%)**. [Results by perturbation](evaluation.md#libero-plus)

## Preparation

- **Simulator.** Install the official LIBERO-Plus fork in your simulator environment and download its additional scene assets. Confirm that the LIBERO configuration points to this checkout and that the extracted objects and textures are in its asset directory. [Simulator installation](https://github.com/sylvestf/LIBERO-plus#%EF%B8%8F-installation)
- **Policy.** Use a CUDA environment with the Motubrain geometry dependencies, Wan VAE, T5Gemma and DA3. Obtain the benchmark-specific student bundle with its architecture configuration, the LIBERO action normalization, and the matching robot profile. [Policy installation](../usage.md#installation) · [Profile and observation format](../usage.md#bring-your-own-data)
- **Rollout adapter.** Supply a LIBERO evaluation loop that passes simulator observations to the policy and executes the decoded actions. The commands below check the Motubrain side of that interface. This repository does not ship a LIBERO-Plus rollout launcher or the benchmark weights.

## 1. Check one observation

Use a synchronized **512 × 512** external image and **512 × 512** right-wrist image. The checkpoint uses view IDs **0** and **2**, respectively. Supply episode-indexed observations for the profile's `causal_5_to_2` history with frame stride 3. Replace the example paths with your local checkpoint, profile and observation. Keep the matching architecture configuration beside the weight file.

```bash
python -m motubrain2.inference \
  --model /path/to/libero-plus/model.safetensors \
  --profile /path/to/libero-plus/profile.json \
  --input /path/to/libero-plus/observation.json \
  --wan Wan-AI/Wan2.2-TI2V-5B-Diffusers --wan-subfolder vae \
  --text-encoder google/t5gemma-9b-9b-prefixlm-it \
  --da3 depth-anything/DA3-LARGE-1.1 --device cuda --bf16 \
  --sampler consistency --steps 4 --video-shift 6 --action-shift 1 \
  --output /path/to/libero-plus/prediction.safetensors
```

Inspect `decoded_action` and `decoded_valid`. Each action step should have seven valid, finite controller coordinates. Check the gripper convention and camera orientation in a single rollout before launching the full suite.

## 2. Run the perturbation suites

Check which suites your simulator environment has registered before starting a rollout:

```bash
python - <<'PYTHON'
from libero.libero import benchmark

suites = benchmark.get_benchmark_dict()
for name in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
    suite = suites[name]()
    print(name, suite.n_tasks, suite.get_task(0).language)
PYTHON
```

1. Start with one variant. Reset the simulator to its supplied initial state, clear the episode's camera history and reset the policy. Pass the variant's instruction and latest observations to the policy. Execute actions in order, refresh the camera history, and request the next chunk until success or timeout.
2. Repeat for the Spatial, Object, Goal and Long suites. Set `num_trials_per_task=1` as specified by LIBERO-Plus. Each variant gets one rollout. Preserve the variant ID and success flag so a resumed run can identify missing or duplicated trials. [Official evaluation instructions](https://github.com/sylvestf/LIBERO-plus#-evaluation)
3. Check coverage across all 40 base tasks and seven perturbations: robot initial state, language, lighting, background, sensor noise, object layout and camera viewpoint. Compute overall success as successful variants divided by **10,030**. Use the benchmark's classification to break the same outcomes down by perturbation.

## Reference checkpoint

The teacher was fine-tuned for 60,000 steps on 1,712 Fast-WAM LIBERO demonstrations. The student was distilled for 3,000 iterations on the same demonstrations. Training used color jitter on both views, random crops on the external view and camera dropout. LIBERO-Plus was reserved for evaluation. The student's 95.1% overall success was the highest among the methods in the report's comparison. [Training data](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) · [Comparison table](evaluation.md#libero-plus)
