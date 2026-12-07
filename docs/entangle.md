# Entangle: Human-Video In-Context World–Action Model

[Blog](https://www.motubrain.com/en/blog/entangle/) · [Paper (arXiv)](https://arxiv.org/abs/2611.28732) · [Checkpoint (Hugging Face)](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill) · [Project website](https://entangle-robotics.github.io/)

Entangle extends the shared `motubrain2` World–Action Model (WAM) backbone to follow **single human demonstration videos in context**, without fine-tuning on the target task or scene.

- **Shared backbone.** Entangle uses the same `WorldActionModel` transformer, Wan 2.2 VAE, and Depth Anything 3 (DA3) geometry encoder as Motubrain 2.0, without affecting existing Motubrain 2.0 inference.
- **Temporal-offset 3D RoPE.** The human reference window (`t ∈ {0, …, F_c − 1}`) and the robot video (`t ∈ {F_c, …, F_c + F_q − 1}`) are placed sequentially along time while sharing local spatial coordinates `(h, w)`. Action tokens anchor dynamically to the start of the robot segment via `π_A(k) = F_c + k / ρ` (`ρ = 8`).
- **Four-step distilled inference.** The released **[`GensPI/Motubrain2.0-ICL-Distill`](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill)** checkpoint runs four-step Consistency Model (`cm`) sampling with a single forward pass per step (`video_shift = 5.0`, `action_shift = 1.0`, 4 total NFEs per round).
- **Adaptive Horizon (AH).** Optional deterministic execution truncation monitors `V → A` reference attention mass and temporal entropy to execute a reliable prefix (`6–24` steps) and advance the human reference window by `h_k / 10` seconds before replanning.

---

## Released checkpoint (`Motubrain2.0-ICL-Distill`)

The distilled Entangle weights are hosted on Hugging Face at [`GensPI/Motubrain2.0-ICL-Distill`](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill) in the same portable bundle format as Motubrain 2.0 (`model.safetensors`, `config.json`, `sampling.json`, `astribot_s1_profile.json`, `astribot_s1_action_stats.json`, and `pad_caption.safetensors`):

| Release | Embodiment | Solver (`sampling.json`) | Steps | Video / Action shift | Forward passes / round |
| --- | --- | --- | ---: | --- | ---: |
| [`GensPI/Motubrain2.0-ICL-Distill`](https://huggingface.co/GensPI/Motubrain2.0-ICL-Distill) | Astribot S1 (zero-shot) | `cm` (consistency) | 4 | `5.0` / `1.0` | 4 |

- **Backbone:** 20B WAM (`depth=24`, `width=4096`, `heads=32`, `bridge_start=6`, `bridge_end=24`, `view_count=3`, `feature_dim=1024`, `feature_layers=(9,11,13,15,17,19,21,23)`).
- **Inputs:** A local human demonstration window (default `13` frames sampled at `5 Hz` over `2.4 s`, or variable windows `13 / 25 / 37` frames encoding to `F_c ∈ {4, 7, 10}`), current robot cameras (`head_camera`, `left_camera`, `right_camera`), 23D robot state (`torso_eef`, `left_eef`, `left_gripper`, `right_eef`, `right_gripper`), and head-camera extrinsics (`4 × 4` base-from-camera).
- **Caption:** Automatically loads the bundled 1-token `<pad>` embedding (`pad_caption.safetensors`) referenced by `astribot_s1_profile.json` — no 9B T5Gemma text encoder is required at inference time.
- **Outputs:** Predicted future robot video latents (`video`), 24-step action chunk in model space (`action`, 29/55 active coordinates), decoded robot controls (`decoded_action`, `decoded_valid`), and the selected execution prefix (`execute_horizon`).

---

## Offline quickstart (tiny random model)

Run a complete distilled Entangle prediction offline on CPU using random tiny weights:

```bash
python -m motubrain2.tools.make_tiny_entangle /tmp/entangle-example

python -m motubrain2.entangle \
  --model /tmp/entangle-example/model \
  --profile /tmp/entangle-example/profile.json \
  --wan /tmp/entangle-example/wan \
  --input /tmp/entangle-example/observation.json \
  --adaptive-horizon \
  --output /tmp/entangle-example/prediction.safetensors
```

Inspect the saved prediction tensors:

```bash
python - <<'PY'
from safetensors.torch import load_file

p = load_file("/tmp/entangle-example/prediction.safetensors")
print("target video tokens:", tuple(p["video"].shape))
print("decoded action:", tuple(p["decoded_action"].shape))
print("execute horizon:", int(p["execute_horizon"]))
print("AH reference mass:", p["ah_reference_mass"].tolist())
PY
```

---

## Running `Motubrain2.0-ICL-Distill` on Astribot S1 observations

Download the checkpoint bundle from Hugging Face:

```bash
hf download GensPI/Motubrain2.0-ICL-Distill \
  --local-dir /tmp/motubrain/Motubrain2.0-ICL-Distill
```

Run four-step distilled inference directly with the bundled profile, action statistics, and pad caption:

```bash
python -m motubrain2.entangle \
  --model /tmp/motubrain/Motubrain2.0-ICL-Distill \
  --profile /tmp/motubrain/Motubrain2.0-ICL-Distill/astribot_s1_profile.json \
  --wan Wan-AI/Wan2.2-TI2V-5B-Diffusers --wan-subfolder vae \
  --da3 depth-anything/DA3-LARGE-1.1 \
  --bf16 \
  --input observation.json \
  --reference-video human_demo.mp4 \
  --reference-start 0.0 \
  --output prediction.safetensors
```

Pass `--adaptive-horizon` to compute `V → A` reference-attention diagnostics and return the truncated execution prefix `execute_horizon` (`6–24` steps).

---

## Observation JSON format

```json
{
  "reference_video": {
    "video": "human_demo.mp4",
    "start_sec": 0.0,
    "num_frames": 13,
    "sample_hz": 5.0
  },
  "cameras": {
    "head_camera": ["head.png"],
    "left_camera": ["left_wrist.png"],
    "right_camera": ["right_wrist.png"]
  },
  "state": [ "...23D robot state in profile wire order..." ],
  "camera_extrinsic": [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
  ]
}
```

`reference_video` also accepts a plain video path string (sampled at `5 Hz` from `--reference-start`), a list of RGB image paths, or an indexed dict `{"video": "human_demo.mp4", "indices": [...]}`. Timestamps past the end of the demonstration repeat the final frame without looping.

---

## Closed-loop Python API (with `ReferenceClock` and Adaptive Horizon)

```python
from pathlib import Path
from motubrain2.entangle import EntanglePolicy, read_reference_window

policy.reset()  # resets RNG seed and reference clock to tau_0 = 0.0 s

for step in range(max_rounds):
    ref_window = read_reference_window(
        "human_demo.mp4",
        Path("."),
        start_sec=policy.clock.cursor_sec,
        num_frames=policy.clock.window_frames,
        sample_hz=policy.clock.sample_hz,
    )
    obs = {
        "reference_video": ref_window,
        "cameras": capture_robot_cameras(),  # dict of [1, H, W, 3] uint8 tensors
        "state": read_robot_state(),
        "camera_extrinsic": head_camera_extrinsic,
    }
    out = policy.predict(obs)
    horizon = int(out["execute_horizon"])
    execute_actions(out["decoded_action"][:horizon])
    policy.advance(horizon)  # tau_{k+1} = tau_k + horizon / 10.0
```

---

## Citation

```bibtex
@misc{xiang2026entanglescalinghumanvideoincontext,
  title={Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts},
  author={Chendong Xiang and Chengwen Zhang and Ruowen Zhao and Zeyuan Wang and Shuhe Huang and Rongxu Cui and Min Zhao and Fan Bao and Hengkai Tan and Jun Zhu},
  year={2026},
  eprint={2611.28732},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2611.28732}
}
```
