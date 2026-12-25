# Copyright 2026 The verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single-node NCCL microbenchmark. Run on idle GPUs in a torch-only environment.

python tests/special_distributed/bench_comm_suspend.py --case single --output single.json
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Allow comparing wheels in clean venvs without installing the Ray training stack.
sys.path.append(str(Path(__file__).resolve().parents[2] / "verl/utils/distributed"))
from comm_suspend import TorchTransferGroup, TrainingCommCoordinator, nccl_handle  # noqa: E402

MIB = 2**20
TIMEOUT = timedelta(seconds=120)


class Platform:
    device_module = torch.cuda
    current_device = staticmethod(torch.cuda.current_device)
    synchronize = staticmethod(torch.cuda.synchronize)

    @staticmethod
    def get_comm_suspend_handle(pg):
        return nccl_handle(pg, torch.device("cuda", torch.cuda.current_device()))


def rss():
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / MIB


def sample(fn):
    start = time.perf_counter()
    cpu = time.process_time()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000, (time.process_time() - cpu) * 1000


def check_group(group):
    buf = torch.ones(1, device="cuda")
    dist.all_reduce(buf, group=group)
    assert buf.item() == dist.get_world_size(group)


def run(rank, port, args):
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    n = args.gpus
    half = n // 2
    separate = args.case in ("single", "multi")
    side = rank // half if separate else 0
    size = half if separate else n
    store = dist.TCPStore("127.0.0.1", port, n + 1, False, TIMEOUT)
    dist.init_process_group(
        "nccl", store=dist.PrefixStore(f"world{side}", store), rank=rank % size, world_size=size, timeout=TIMEOUT
    )
    world = dist.group.WORLD
    other = dist.new_group(backend="nccl")
    check_group(world)
    check_group(other)
    participants = [0, *range(half, n)] if args.case == "single" else list(range(n))
    groups = [world]
    if args.case == "mesh":
        # Two orthogonal subgroup families, analogous to TP / DP or a 2D mesh.
        groups = []
        for ranks in [list(range(half)), list(range(half, n)), *([i, i + half] for i in range(half))]:
            pg = dist.new_group(ranks=ranks, backend="nccl")
            if rank in ranks:
                groups.append(pg)
    if args.case == "many":
        groups = [dist.new_group(backend="nccl") for _ in range(6)]
    buffer = torch.empty(args.mib * MIB, device="cuda", dtype=torch.uint8)
    expected = torch.empty_like(buffer)
    results = []
    transfer = None
    controller = None if separate else TrainingCommCoordinator(Platform)
    active = rank in participants

    def create(version):
        nonlocal transfer
        transfer = TorchTransferGroup(
            dist.PrefixStore(f"tx{version}", store), participants.index(rank), len(participants), Platform
        )

    def communicate():
        if separate:
            transfer.broadcast(buffer)
        else:
            for group in groups:
                dist.broadcast(buffer, src=dist.get_process_group_ranks(group)[0], group=group)

    def switch(suspend, mode, version):
        nonlocal transfer
        if mode == "suspend":
            if separate:
                transfer.transition(suspend)
                assert bool(transfer.held) == suspend
            else:
                controller.transition(suspend, groups)
                assert len(controller.held) == (len(groups) if suspend else 0)
        elif mode == "rebuild":
            if suspend:
                transfer.close()
                transfer = None
            else:
                create(version)

    def fill(i):
        # All group roots must be valid broadcasters, including the second mesh dimension.
        expected.fill_(i % 251)
        root = rank == 0 if separate else any(rank == dist.get_process_group_ranks(g)[0] for g in groups)
        buffer.copy_(expected) if root else buffer.zero_()
        torch.cuda.synchronize()

    def barrier(i):
        key = f"gate{i}"
        if store.add(key, 1) == n:
            store.set(f"go{i}", "1")
        store.wait([f"go{i}"])

    cold = 0
    native = None
    if active:
        fill(1)
        if separate:
            create(-1)
        cold = sample(communicate)[0]
        assert torch.equal(buffer, expected)
        backends = [transfer.backend] if separate else [pg._get_backend(buffer.device) for pg in groups]
        handles = [nccl_handle(b) for b in backends]
        if all(handles):
            native = sum(b.memory_stats()["suspend"] for b in handles) / MIB
        del handles, backends
        store.set(f"cap{rank}", str(int(native is not None)))
    modes = ["keep"]
    if all(v == b"1" for v in store.multi_get([f"cap{p}" for p in participants])):
        modes.append("suspend")
    if separate and not args.no_rebuild:
        modes.append("rebuild")
    i = 1
    for mode in modes:
        for step in range(-2, args.rounds):
            i += 1
            fill(i)
            barrier(i)
            if active:
                before = torch.cuda.mem_get_info()[0]
                host = rss()
                down, cpu_down = sample(partial(switch, True, mode, i))
                released = (torch.cuda.mem_get_info()[0] - before) / MIB
                host_delta = rss() - host
            # The two independent WORLDs (or the other colocated group) remain live.
            if separate:
                check_group(world)
            check_group(other)
            barrier(-i)
            if active:
                up, cpu_up = sample(partial(switch, False, mode, i))
                message, cpu_message = sample(communicate)
                assert torch.equal(buffer, expected)
                if step >= 0:
                    results.append(
                        dict(
                            mode=mode,
                            step=step,
                            down=down,
                            up=up,
                            message=message,
                            cycle=down + up + message,
                            cpu=cpu_down + cpu_up,
                            cpu_message=cpu_message,
                            free=round(released, 3),
                            rss=host_delta,
                            native=native,
                            drift=(torch.cuda.mem_get_info()[0] - before) / MIB,
                            cold=cold,
                        )
                    )
    if transfer is not None:
        transfer.close()
    store.set(f"results{rank}", json.dumps(results))
    barrier("done")
    dist.destroy_process_group()


def summary(data):
    rows = [row for rank in data["ranks"] for row in rank]
    for mode in dict.fromkeys(row["mode"] for row in rows):
        subset = [row for row in rows if row["mode"] == mode]
        out = {}
        for field in ("down", "up", "message", "cycle", "cpu", "cpu_message", "cold"):
            times = sorted(max(row[field] for row in subset if row["step"] == step) for step in range(data["rounds"]))
            out[field] = [round(statistics.median(times), 3), round(times[math.ceil(0.95 * len(times)) - 1], 3)]
        for field in ("free", "native", "rss", "drift"):
            values = [row[field] for row in subset if row[field] is not None]
            out[field] = round(statistics.median(values), 3) if values else None
        out["GiB_s"] = round(
            data["mib"]
            * (6 if data["case"] == "many" else 2 if data["case"] == "mesh" else 1)
            / 1.024
            / out["message"][0],
            2,
        )
        print(data["case"], mode, json.dumps(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["world", "mesh", "many", "single", "multi"], required=True)
    parser.add_argument("--gpus", type=int, choices=[4, 8], default=4)
    parser.add_argument("--mib", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--no-rebuild", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    server = dist.TCPStore("127.0.0.1", 0, args.gpus + 1, True, TIMEOUT, wait_for_workers=False)
    data = dict(
        torch=torch.__version__,
        nccl=torch.cuda.nccl.version(),
        case=args.case,
        gpus=args.gpus,
        rounds=args.rounds,
        mib=args.mib,
        cumem=os.getenv("NCCL_CUMEM_ENABLE"),
    )
    print(data, flush=True)
    mp.spawn(run, (server.port, args), nprocs=args.gpus)
    data["ranks"] = [json.loads(server.get(f"results{rank}")) for rank in range(args.gpus)]
    args.output.write_text(json.dumps(data, indent=2))
    summary(data)
