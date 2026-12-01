"""Run a Motubrain policy on a robot implementing the public LeRobot interface."""

import argparse
import importlib
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from motubrain2.inference.__main__ import add_policy_options
from motubrain2.deployment.policy_worker import load_policy, open_policy_process


def load_robot(controller):
    import draccus
    from lerobot.robots import RobotConfig, make_robot_from_config

    for module in controller.get("driver_modules", []):
        importlib.import_module(module)
    return make_robot_from_config(draccus.decode(RobotConfig, controller["robot"]))


def _wire_names(names, width, available, field):
    if (
        not isinstance(names, list)
        or len(names) != width
        or not all(isinstance(n, str) and n in available for n in names)
        or len(set(names)) != width
    ):
        raise ValueError(
            f"{field} must contain {width} distinct robot feature names in wire order"
        )


def run(robot, policy, controller, instruction, *, rounds, execute_prefix, fps):
    """Reobserve and replan after each command prefix. Return the number of commands."""
    if not instruction.strip() or type(rounds) is not int or rounds < 1:
        raise ValueError("a nonempty instruction and positive round count are required")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    processor = policy.processor
    if processor.sparse_history is not None:
        raise ValueError(
            "live sparse history requires an episode capture buffer at the trained camera cadence"
        )
    if processor.observed_frames != 1:
        raise ValueError(
            "live control supports profiles with one observed frame per camera"
        )
    if (
        type(execute_prefix) is not int
        or not 1 <= execute_prefix <= processor.action_steps
    ):
        raise ValueError("execute_prefix must be within the prediction horizon")
    width = processor.actions.wire_dim
    action_names = controller["action_names"]
    state_names = controller.get("state_names")
    camera_map = controller["camera_map"]
    sources = {view.get("source", view["name"]) for view in processor.views}
    if set(camera_map) != sources or any(
        k not in robot.observation_features for k in camera_map.values()
    ):
        raise ValueError(
            "camera_map must map every profile camera source to a robot observation"
        )
    _wire_names(action_names, width, robot.action_features, "action_names")
    if set(action_names) != set(robot.action_features):
        raise ValueError("action_names must cover every controller command")
    if state_names is not None:
        _wire_names(state_names, width, robot.observation_features, "state_names")
    extrinsic = controller.get("camera_extrinsic")
    if extrinsic is not None:
        extrinsic = torch.as_tensor(extrinsic, dtype=torch.float32)
        if extrinsic.shape != (4, 4) or not extrinsic.isfinite().all():
            raise ValueError(
                "camera_extrinsic must be a finite 4x4 base_from_camera transform"
            )

    commands = 0
    with robot:
        for _ in range(rounds):
            record = robot.get_observation()
            observation = {
                "instruction": instruction,
                "cameras": {
                    source: torch.as_tensor(record[key]).unsqueeze(0)
                    for source, key in camera_map.items()
                },
            }
            if state_names is not None:
                state = torch.tensor(
                    [record[key] for key in state_names], dtype=torch.float32
                )
                if state.shape != (width,) or not state.isfinite().all():
                    raise ValueError("state observations must be finite scalars")
                observation["state"] = state
            if extrinsic is not None:
                observation["camera_extrinsic"] = extrinsic
            prediction = policy.predict(observation)
            values = prediction["decoded_action"]
            valid = prediction["decoded_valid"]
            if (
                values.shape != (processor.action_steps, width)
                or valid.dtype != torch.bool
                or valid.shape != values.shape
                or not valid[:execute_prefix].all()
                or not values[:execute_prefix].isfinite().all()
            ):
                raise ValueError("policy produced an invalid controller action prefix")
            for row in values[:execute_prefix].tolist():
                start = time.monotonic()
                robot.send_action(dict(zip(action_names, row, strict=True)))
                commands += 1
                time.sleep(max(0.0, start + 1.0 / fps - time.monotonic()))
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_options(parser)
    parser.set_defaults(
        device=None
    )  # Select the default in the policy's own environment.
    parser.add_argument(
        "--controller",
        required=True,
        type=Path,
        help="LeRobot driver and wire mapping JSON",
    )
    parser.add_argument(
        "--policy-python",
        type=Path,
        help="Python executable of a separate Motubrain environment on this host",
    )
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--fps", required=True, type=float, help="controller command frequency in Hz"
    )
    parser.add_argument(
        "--rounds", type=int, default=1, help="number of observe/predict rounds"
    )
    parser.add_argument(
        "--execute-prefix",
        type=int,
        default=1,
        help="actions to execute per prediction",
    )
    args = parser.parse_args()
    controller = json.loads(args.controller.read_text())
    robot = load_robot(controller)
    session = (
        open_policy_process(args.policy_python, args)
        if args.policy_python
        else nullcontext(load_policy(args))
    )
    with session as policy:
        run(
            robot,
            policy,
            controller,
            args.instruction,
            rounds=args.rounds,
            fps=args.fps,
            execute_prefix=args.execute_prefix,
        )


if __name__ == "__main__":
    main()
