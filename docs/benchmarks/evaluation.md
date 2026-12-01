# Benchmark evaluations

Simulation results from the Motubrain 2.0 technical report draft. [Back to the benchmark summary](../../README.md#benchmarks)

[RoboTwin 2.0](#robotwin-20) · [RoboCasa365](#robocasa365) · [RoboDojo](#robodojo) · [LIBERO-Plus](#libero-plus) · [EBench](#ebench) · [VLABench](#vlabench)

## RoboTwin 2.0

Success rate (%) on 50 bimanual tasks, with 100 rollouts per task in each evaluation setting. All methods trained on clean demonstrations. The two columns show evaluation in clean scenes and in randomized scenes. The mean gives each setting equal weight.

| Method | Training, input | Clean → Clean | Clean → Random | Mean |
| :--- | :--- | ---: | ---: | ---: |
| RDT-1B | Single-task, RGB | 34.50 | 13.72 | 24.11 |
| DP3 | Single-task, depth | 55.24 | 4.96 | 30.10 |
| π₀ | Single-task, RGB | 46.42 | 16.34 | 31.38 |
| Fast-WAM | Multi-task, RGB | 77.76 | 1.92 | 39.84 |
| Xiaomi-Robotics-0 | Multi-task, RGB | 62.86 | 18.22 | 40.54 |
| X-VLA | Multi-task, RGB | 67.96 | 20.95 | 44.46 |
| π₀.₅ | Multi-task, RGB | 70.66 | 46.00 | 58.33 |
| GigaBrain-0.7 | Multi-task, RGB | 66.80 | 67.92 | 67.36 |
| PrismWAM | Multi-task, depth | 87.98 | 53.16 | 70.57 |
| PatchWAM | Multi-task, RGB | 91.56 | 66.72 | 79.14 |
| SLA | Multi-task, RGB | 85.96 | 72.34 | 79.15 |
| PICA-WAM | Multi-task, RGB | 90.68 | 74.70 | 82.69 |
| PrismWAM\* | Multi-task, depth | **91.84** | 75.50 | 83.67 |
| Motubrain 2.0 | Multi-task, RGB | 90.66 | 80.30 | 85.48 |
| **Motubrain 2.0-DMD** | Multi-task, RGB | 91.50 | **83.16** | **87.33** |

Multi-task policies trained jointly on 50 clean demonstrations per task. RGB denotes RGB-only inference. Depth denotes methods that require observed depth or depth-derived point clouds. Motubrain 2.0 uses DiT Cache and averages about four video denoising steps per chunk. Motubrain 2.0-DMD is a four-step student distilled from that teacher. The starred PrismWAM entry follows the report’s designation. Bold values mark the highest rate in each column. Technical report, Table 10. To run the Motubrain 2.0-DMD evaluation yourself, follow the [RoboTwin 2.0 evaluation guide](robotwin.md).

## RoboCasa365

Success rate (%) on 50 simulated kitchen tasks after fine-tuning Motubrain on Human300. Overall weights each task equally. Composite Unseen uses task templates held out from Human300.

| Method | Atomic Seen (18) | Composite Seen (16) | Composite Unseen (16) | Overall |
| :--- | ---: | ---: | ---: | ---: |
| GR00T 2 | **87.4** | **73.6** | 38.2 | **67.2** |
| Awomo-0.5I | 86.5 | 58.8 | **45.2** | 64.4 |
| minionx | 81.8 | 60.0 | 43.6 | 62.6 |
| Awomo-0.5V | 85.0 | 60.4 | 39.4 | 62.5 |
| WorldDreamer v5 | 82.0 | 56.0 | 31.3 | 57.5 |
| Xiaomi-Robotics-1 | 80.2 | 57.1 | 32.1 | 57.4 |
| Meituan-Robotics-0 | 77.3 | 57.8 | 27.1 | 55.0 |
| LoopWAM | 78.0 | 48.3 | 15.4 | 48.5 |
| PatchWAM | 78.7 | 46.4 | 13.8 | 47.6 |
| GR00T N1.6 | 51.1 | 9.4 | 1.7 | 21.9 |
| π₀.₅ | 39.6 | 7.1 | 1.2 | 16.9 |
| Motubrain 2.0-WAM (no WAM pretraining, no DA3) | 76.2 | 35.9 | 8.5 | 41.6 |
| **Motubrain 2.0-WAM** | 81.7 | 71.3 | 39.3 | 64.7 |

Both Motubrain rows report mean success across three evaluation seeds, with 50 rollouts per task per seed. Baselines come from the official multi-task leaderboard and the GR00T 2 report. Bold values mark the highest reported mean in each column. To run this evaluation yourself, follow the [RoboCasa365 evaluation guide](robocasa365.md).

## RoboDojo

Success rate (%) on 42 simulated bimanual tasks. Overall weights the five capability dimensions equally. An episode succeeds when the robot completes the full task. The report also measures partial progress separately.

| Method | Generalization | Memory | Precision | Long-Horizon | Open | Overall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GR00T 2 | **41.2** | 36.0 | **40.0** | **54.1** | 6.3 | **35.52** |
| WALL-OSS-1.0-lite | 37.94 | 56.00 | 29.08 | 32.25 | 19.58 | 34.97 |
| Era0-Preview | 36.06 | 53.89 | 31.83 | 38.42 | 7.42 | 33.52 |
| VPP2 | 29.50 | 55.56 | 35.17 | 37.00 | 4.08 | 32.26 |
| Bagel-Robotics-1 | 28.56 | **56.89** | 35.42 | 35.33 | 3.33 | 31.91 |
| Awomo-0.5 | 23.84 | 41.22 | 33.50 | 26.75 | **22.92** | 29.64 |
| Simate-β | 27.95 | 33.00 | 26.92 | 43.42 | 8.50 | 27.96 |
| Meituan-Robotics-0 | 10.50 | 39.22 | 11.17 | 13.92 | 3.83 | 15.73 |
| Xiaomi-Robotics-1 | 17.00 | 6.56 | 18.83 | 23.67 | 3.58 | 13.93 |
| OpenWAM-α | 14.84 | 9.11 | 9.25 | 25.33 | 1.08 | 11.92 |
| π₀.₅ | 8.17 | 4.67 | 5.50 | 14.67 | 1.67 | 6.93 |
| Fast-WAM | 1.11 | 3.44 | 0.00 | 5.17 | 0.42 | 2.03 |
| GPT-6-Astra (agent) | 30.50 | 38.67 | 4.00 | 8.25 | 31.00 | 22.48 |
| Motubrain 2.0-WAM (without WAM pretraining) | 18.61 | 6.67 | 14.75 | 23.00 | 1.67 | 12.94 |
| **Motubrain 2.0-WAM** | 40.50 | 40.00 | 36.00 | 38.92 | 5.92 | 32.27 |

Both Motubrain rows report mean success across three evaluation seeds, with 50 episodes per task per seed. The ablation uses the same architecture and skips WAM pretraining. Baselines come from the official simulation leaderboard, the GR00T 2 three-layout-bank evaluation, and the GPT-6-Astra agent evaluation. Bold values mark the highest reported non-agent success rate in each column. To run this evaluation yourself, follow the [RoboDojo evaluation guide](robodojo.md).

## LIBERO-Plus

Success rate (%) across 40 manipulation tasks under seven perturbations. Motubrain 2.0 solved **9,538 of 10,030** evaluation variants with four denoising steps. Teacher fine-tuning and student distillation used the same 1,712 demonstrations from the Fast-WAM release of LIBERO. [Evaluation guide](libero-plus.md)

| Method | Robot | Language | Light | BG | Noise | Layout | Camera | Overall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| π₀ | 6.0 | 58.8 | 85.0 | 81.4 | 79.0 | 68.9 | 13.8 | 53.6 |
| OpenVLA-OFT | 31.9 | 79.5 | 88.7 | 93.3 | 75.8 | 74.2 | 56.4 | 69.6 |
| X-VLA | 89.7 | 75.7 | 88.2 | 96.0 | 62.7 | 71.8 | 23.4 | 71.4 |
| π₀.₅ | 73.6 | 80.8 | 96.2 | 94.1 | 89.0 | 84.5 | 78.4 | 84.4 |
| InternVLA-A1.5 | 55.1 | 86.9 | 96.4 | 98.2 | 95.6 | 85.2 | 83.1 | 84.8 |
| Qwen-RobotManip | 83.9 | 86.5 | 98.6 | **99.9** | **97.9** | 87.5 | 89.9 | 91.4 |
| OpenWAM-α | 76.1 | 88.0 | 97.0 | 87.1 | 39.8 | 77.5 | 33.8 | 69.2 |
| LaWAM | **96.5** | 85.2 | 93.6 | 94.0 | 68.3 | 83.5 | 33.8 | 77.7 |
| LingBot-VA | 93.9 | 84.1 | 92.3 | 80.1 | 75.6 | 79.3 | 62.9 | 80.7 |
| ABot-M0.5 | 87.4 | 88.6 | 94.0 | 89.7 | 75.5 | 85.2 | 70.5 | 83.4 |
| InternW0-Δ | 91.1 | 92.9 | 95.8 | 99.4 | 94.0 | 88.4 | 90.6 | 92.8 |
| PICA-WAM | 91.7 | **95.3** | 98.0 | 99.3 | 96.6 | 88.4 | 86.7 | 93.3 |
| **Motubrain 2.0** | 94.2 | 93.4 | **99.8** | 98.3 | 97.3 | **90.2** | **94.5** | **95.1** |

BG means background. Overall is the reported success rate across variants. Bold values mark the highest rate in each column. Technical report, Table 13.

## EBench

Across 510 official episodes, the benchmark evaluates 19 mobile manipulation tasks and 7 dexterous tabletop tasks. SR is the success rate (%) for completing the task. Score measures task progress on a 0–100 scale. Results are averaged over tasks within each family and across all 26 tasks for Overall. [Evaluation guide](ebench.md)

| Method | Mobile SR | Mobile score | Tabletop SR | Tabletop score | Overall SR | Overall score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| X-VLA | 29.3 | 40.2 | 8.6 | 24.1 | 23.7 | 35.8 |
| Fast-WAM | 34.0 | 46.1 | 2.9 | 13.0 | 25.6 | 37.1 |
| Cosmos3-Edge | 33.2 | 46.6 | 18.6 | 31.6 | 29.3 | 42.5 |
| GigaBrain-0.7 | 31.6 | 41.4 | 37.9 | 59.0 | 33.3 | 46.0 |
| π₀ | 34.0 | 46.8 | 32.9 | 49.4 | 33.7 | 47.5 |
| InternVLA-A1.5 | 42.3 | 56.2 | 12.1 | 21.6 | 34.2 | 46.8 |
| π₀.₅ | 45.9 | 57.8 | 29.3 | 45.3 | 41.4 | 54.4 |
| Qwen-RobotManip | 43.9 | 57.6 | 50.0 | 69.7 | 45.6 | 60.8 |
| InternW0-Δ | 55.0 | 70.0 | 33.6 | 55.2 | 49.2 | 66.0 |
| Vela | 51.7 | 66.1 | 44.3 | 64.1 | 49.7 | 65.5 |
| OpenWAM-α | 60.2 | 74.1 | 42.1 | 59.6 | 55.3 | 70.0 |
| PICA-WAM | 67.5 | 78.3 | 45.0 | 66.3 | 61.4 | 74.9 |
| **Motubrain 2.0** | **72.7** | **83.3** | **75.7** | **84.0** | **73.5** | **83.5** |

Motubrain 2.0 uses the 50k-step exponential moving average checkpoint and four camera views. In the camera ablation, the three-view model achieved 70.1% overall SR and an overall score of 80.9. Bold values mark the highest result in each column. Technical report, Tables 14–15.

## VLABench

VLABench tests 10 manipulation tasks in five groups: in-distribution (ID), cross-category (Cat), common sense (CS), semantic instruction (Ins), and unseen texture (Tex). Each checkpoint is evaluated on the same 2,460 scenes. Each task has 50 episodes per group, except cross-category `insert_flower`, which has 10. The five group columns show success rate (%). The final three columns report success rate (SR), progress score (PS), and intention score (IS), averaged first over tasks within each group and then equally over the five groups.

| Method | ID | Cat | CS | Ins | Tex | Avg SR (%) | Avg PS | Avg IS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| π₀ | 47.00 | 21.20 | 29.10 | 17.30 | 32.20 | 29.40 | 44.10 | 55.00 |
| LoHo-Manip | 54.00 | 23.00 | 36.00 | 42.00 | 39.00 | 39.00 | — | — |
| ACoT-VLA | — | — | — | — | — | — | 47.40 | 63.50 |
| π₀.₅ | 65.40 | 38.20 | 43.90 | 48.20 | 44.90 | 48.10 | 62.30 | 64.90 |
| ERVLA | 69.70 | 47.00 | 44.00 | 58.00 | 47.40 | 53.20 | 65.90 | 70.40 |
| Xiaomi-Robotics-1 | 75.60 | **53.00** | 48.40 | 55.80 | 62.60 | 59.10 | 70.30 | 69.90 |
| Bridge-WA | 78.00 | 23.00 | 51.10 | 67.00 | 45.00 | 52.80 | 64.00 | **71.20** |
| OpenWAM-α | **83.40** | 38.10 | 58.00 | 53.80 | 61.40 | 58.90 | 67.20 | 63.50 |
| Motubrain 2.0-WAM (teacher) | 79.60 | 44.40 | 59.20 | 69.20 | 72.80 | 65.04 | 72.03 | 68.80 |
| **Motubrain 2.0-WAM (DMD)** | 80.80 | 45.60 | **60.60** | **70.40** | **78.00** | **67.08** | **72.97** | 68.76 |

The four-step DMD student reached **67.08%** average success, up from **65.04%** for the 30-step teacher. The largest gain was on unseen textures, from **72.80%** to **78.00%**. The teacher was fine-tuned on 5,000 demonstrations. Both policies use head, external, and right-wrist views without observation history. Baseline results are from the OpenWAM VLABench comparison cited in the paper. Dashes indicate unreported values.
