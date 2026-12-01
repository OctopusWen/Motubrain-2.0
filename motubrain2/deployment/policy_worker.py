"""Serve a persistent local policy across Python environments using JSON and safetensors."""

import json
import subprocess
import sys
from contextlib import contextmanager
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from types import SimpleNamespace

import torch
from safetensors.torch import load, save


def _send_json(pipe, payload):
    pipe.send_bytes(json.dumps(payload, default=str, allow_nan=False).encode())


def _receive(pipe):
    try:
        return pipe.recv_bytes()
    except (EOFError, ConnectionResetError) as exc:
        raise RuntimeError("the policy process exited; see its error output") from exc


class ProcessPolicy:
    def __init__(self, pipe, metadata):
        self.pipe = pipe
        width = metadata.pop("wire_dim")
        self.processor = SimpleNamespace(
            **metadata, actions=SimpleNamespace(wire_dim=width)
        )

    def predict(self, observation):
        # Multiple named views may refer to the same physical camera buffer.
        tensors = {
            f"camera/{k}": v.clone(memory_format=torch.contiguous_format)
            for k, v in observation["cameras"].items()
        }
        for key in ("state", "camera_extrinsic"):
            if key in observation:
                tensors[key] = observation[key].contiguous()
        payload = save(tensors)
        _send_json(self.pipe, {"instruction": observation["instruction"]})
        self.pipe.send_bytes(payload)
        return load(_receive(self.pipe))


@contextmanager
def open_policy_process(python, args):
    """Use an inherited pipe so model or driver log messages cannot alter the protocol."""
    parent, child = Pipe()
    with parent, child:
        proc = subprocess.Popen(
            [str(python), "-m", __spec__.name, str(child.fileno())],
            pass_fds=(child.fileno(),),
        )
        child.close()
        try:
            _send_json(parent, vars(args))
            yield ProcessPolicy(parent, json.loads(_receive(parent)))
        finally:
            parent.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def serve(pipe, make_policy):
    policy = make_policy(SimpleNamespace(**json.loads(pipe.recv_bytes())))
    processor = policy.processor
    _send_json(
        pipe,
        {
            "observed_frames": processor.observed_frames,
            "sparse_history": processor.profile.get("sparse_history"),
            "views": processor.views,
            "action_steps": processor.action_steps,
            "wire_dim": processor.actions.wire_dim,
        },
    )
    while True:
        try:
            instruction = json.loads(pipe.recv_bytes())["instruction"]
        except EOFError:
            return
        tensors = load(pipe.recv_bytes())
        observation = {
            "instruction": instruction,
            "cameras": {
                k.removeprefix("camera/"): v
                for k, v in tensors.items()
                if k.startswith("camera/")
            },
            **{k: tensors[k] for k in ("state", "camera_extrinsic") if k in tensors},
        }
        results = policy.predict(observation)
        pipe.send_bytes(
            save(
                {
                    k: results[k].contiguous()
                    for k in ("decoded_action", "decoded_valid")
                }
            )
        )


def load_policy(args):
    from motubrain2.inference.policy import RawPolicy

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return RawPolicy.from_options(args)


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        serve(channel, load_policy)
