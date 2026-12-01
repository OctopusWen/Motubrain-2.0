# Benchmark guides

Choose the benchmark you want to reproduce. Each guide names the checkpoint, observation format and simulator or evaluation client used for that benchmark.

| Benchmark | Guide | Evaluation scope |
| --- | --- | --- |
| RoboTwin 2.0 | [Run the evaluation](robotwin.md) | 50 bimanual tasks in clean and randomized scenes |
| RoboCasa365 | [Run the evaluation](robocasa365.md) | 50 kitchen tasks across three task groups |
| RoboDojo | [Set up the evaluation](robodojo.md) | Four-step CM inference on 42 bimanual tasks in Isaac Sim. The documented setup still needs an end-to-end run. |
| LIBERO-Plus | [Run the perturbation suites](libero-plus.md) | 10,030 variants of 40 manipulation tasks |
| EBench | [Run and score the evaluation](ebench.md) | 510 episodes across 26 mobile manipulation and dexterous tabletop tasks |
| VLABench | [Read the evaluation protocol and results](evaluation.md#vlabench) | 2,460 fixed scenes across 10 tasks. Only the protocol and results are documented here. |

RoboTwin 2.0, RoboCasa365 and RoboDojo use the RealWorldInference policy server. LIBERO-Plus, EBench and VLABench use native simulator adapters. Each model’s I/O contract identifies its runner and profile.

For recorded-observation checks, see the [benchmark checkpoints and observation settings](checkpoints.md). For reported success rates, baselines and aggregation rules, see the [benchmark evaluations](evaluation.md).
