"""Single-process or torchrun multi-GPU setup. One process per GPU; the global batch is split across ranks."""

import os

import torch
import torch.distributed as dist


def setup(require_gpus=None):
    """Return (rank, world_size, device). Initialises NCCL when launched under torchrun with several ranks."""
    need = require_gpus if require_gpus is not None else int(os.environ.get("REQUIRE_GPUS", "0"))
    if need and torch.cuda.device_count() < need:
        raise RuntimeError(
            f"REQUIRE_GPUS={need} but only {torch.cuda.device_count()} CUDA device(s) visible. "
            "Set the Kaggle accelerator to the two-GPU T4 option before running."
        )
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            dist.init_process_group("nccl")
            return rank, world, torch.device("cuda", local)
        dist.init_process_group("gloo")
        return rank, world, torch.device("cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, device


def is_main(rank):
    return rank == 0


def broadcast_bool(flag, device, world):
    if world == 1:
        return bool(flag)
    t = torch.tensor([1 if flag else 0], device=device)
    dist.broadcast(t, src=0)
    return bool(t.item())


def all_sum(values, device, world):
    if world == 1:
        return values
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return t.tolist()


def barrier(world):
    if world > 1:
        dist.barrier()


def cleanup(world):
    if world > 1:
        dist.destroy_process_group()
