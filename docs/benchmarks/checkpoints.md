# Benchmark checkpoints and observations

| Release | Model action width | Robot-specific inputs |
| --- | ---: | --- |
| [RoboTwin 2.0](https://huggingface.co/GensPI/Motubrain2.0-RoboTwin2.0) | 55 | The supplied profile uses three cameras and 16 controller coordinates. Keep it beside the released `rw_n2_q1.json`. Supply current poses and the calibrated camera transform. |
| [RoboCasa365](https://huggingface.co/GensPI/Motubrain2.0-RoboCasa365) | 12 | Use the five-frame history below. Camera order is head, right wrist, side. Supply the matching view preprocessing, 12-channel control mapping and normalization. |
| [RoboDojo](https://huggingface.co/GensPI/Motubrain2.0-RoboDojo) | 55 | Use the nine-frame history below. Camera order is head, left wrist, right wrist. The release supplies action statistics. The released sampler uses four CM steps. See the [RoboDojo guide](robodojo.md) for the controller profile. |

## Run the RoboTwin 2.0 student

Install the policy with the geometry extra on a GPU compute node and activate that environment. Download the complete native four-step student snapshot (about 39 GB). Its published profile and statistics are already colocated. [Policy installation](../usage.md#installation) · [RoboTwin 2.0 model card](https://huggingface.co/GensPI/Motubrain2.0-RoboTwin2.0)

```bash
hf download GensPI/Motubrain2.0-RoboTwin2.0 --revision e3bd9b76c091f9ac204f5b107d134ff218ad2ebf \
  --local-dir /tmp/motubrain-robotwin
```

Save a recorded RoboTwin observation as `/tmp/motubrain-robotwin/observation.json` with the three camera views, current state and camera transform. Keep the profile next to the normalization statistics from the same release. [Observation format](../usage.md#bring-your-own-data)

```bash
python -m motubrain2.inference \
  --model /tmp/motubrain-robotwin --input /tmp/motubrain-robotwin/observation.json \
  --profile /tmp/motubrain-robotwin/profile.json \
  --wan Wan-AI/Wan2.2-TI2V-5B-Diffusers --wan-subfolder vae \
  --text-encoder google/t5gemma-9b-9b-prefixlm-it --da3 depth-anything/DA3-LARGE-1.1 \
  --bf16 --output /tmp/motubrain-robotwin/prediction.safetensors
```

## Sparse episode history

RoboCasa365 and RoboDojo condition the WAM on an episode anchor and earlier observations. The release profiles already specify `sparse_history`. The two profiles below describe the temporal settings published with the weights.

| Policy | Profile setting | Current/future latent window | Observed prefix after Wan encoding |
| --- | --- | --- | --- |
| RoboCasa365 | `"sparse_history": {"encoding":"causal_5_to_2","frame_stride":3}` | `latent_frames: 4` | Two history latents and one current latent |
| RoboDojo | `"sparse_history": {"encoding":"causal_9_to_3","frame_stride":16}` | `latent_frames: 3` | Three history latents and one current latent |

Use `observed_frames: 1` and episode-indexed cameras. For example, `{"video":"episode.mp4","indices":[40]}` uses frame 40 for inference. With the RoboCasa setting the reader also selects frames **0, 28, 31, 34, 37** from that video. Before enough frames have accumulated, preceding indices clamp to frame zero. All cameras must use the same episode grid. An `images` list containing the entire episode can replace `video`. Wan encodes each history clip separately from its current/future clip. Sampling pins the history and current latents, geometry uses the current RGB frames, and the returned video covers the current/future window. These settings do not establish the benchmark-specific action normalization or control conventions. [RoboCasa365 config](https://huggingface.co/GensPI/Motubrain2.0-RoboCasa365/blob/main/config.json) · [RoboDojo config](https://huggingface.co/GensPI/Motubrain2.0-RoboDojo/blob/main/config.json)
