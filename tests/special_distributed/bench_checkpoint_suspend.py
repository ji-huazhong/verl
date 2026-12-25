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
"""Compare three policies using only PyTorch buffers and NCCL on four idle GPUs.

PYTHONPATH=. python tests/special_distributed/bench_checkpoint_suspend.py --output checkpoint.json
"""

import argparse
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import psutil
import ray
import torch

from verl.checkpoint_engine import CheckpointEngineRegistry

MIB = 2**20


@ray.remote(num_gpus=1, num_cpus=1)
class Endpoint:
    def __init__(self, rank, mode, multi):
        self.rank = rank
        self.mode = mode
        assert importlib.util.find_spec("cupy") is None
        self.engine = CheckpointEngineRegistry.new(
            "nccl",
            int(os.getenv("BUCKET_MIB", "16")) * MIB,
            group_name=f"checkpoint_{mode}_{multi}",
            is_master=rank == 0,
            multi_sender=multi,
            rebuild_group=mode == "rebuild",
        )
        self.weight = torch.empty(int(os.getenv("PAYLOAD_MIB", "64")) * MIB // 4, dtype=torch.float32, device="cuda")
        self.process = psutil.Process()

    def prepare(self, step):
        self.cpu = time.process_time()
        self.weight.fill_(step)
        meta = self.engine.prepare(suspend_transfer=self.mode == "suspend")
        assert isinstance(self.engine.send_buf, torch.Tensor) and isinstance(self.engine.recv_buf, torch.Tensor)
        settings = torch.cuda.memory._snapshot()["allocator_settings"]
        assert settings["expandable_segments"] == os.environ["PYTORCH_CUDA_ALLOC_CONF"].endswith("True"), settings
        return meta

    def initialize(self, kwargs):
        self.engine.init_process_group(**kwargs)
        if self.engine.rank >= 0:
            assert self.engine._transfer is not None and self.engine._transfer.held is None

    async def exchange(self):
        if self.rank < 2:
            await self.engine.send_weights(iter([("weight", self.weight)]))
        else:
            names = []
            async for name, tensor in self.engine.receive_weights():
                assert torch.equal(tensor, self.weight)
                names.append(name)
            assert names == ["weight"]

        torch.cuda.synchronize()

    def finalize(self):
        active = self.engine.rank >= 0
        before = torch.cuda.mem_get_info()[0]
        rss = self.process.memory_info().rss
        self.engine.finalize()
        torch.cuda.synchronize()
        if active and self.mode == "suspend":
            assert self.engine._transfer.held is not None
        if self.mode == "rebuild":
            assert self.engine._transfer is None
        return {
            "active": active,
            "cpu_ms": (time.process_time() - self.cpu) * 1000,
            "free_mib": (torch.cuda.mem_get_info()[0] - before) / MIB,
            "rss_mib": (self.process.memory_info().rss - rss) / MIB,
        }

    def close(self):
        self.engine.close_transfer()


def measure(mode, multi, rounds):
    workers = [Endpoint.remote(rank, mode, multi) for rank in range(4)]
    rows = []
    try:
        for step in range(rounds + 2):
            start = time.perf_counter()
            meta = ray.get([worker.prepare.remote(step) for worker in workers])
            topology = CheckpointEngineRegistry.get("nccl").build_topology(2, 2, meta)
            ray.get(
                [
                    worker.initialize.remote({k: v[i % 2] for k, v in topology[i // 2].items()})
                    for i, worker in enumerate(workers)
                ]
            )
            ready = time.perf_counter()
            ray.get([worker.exchange.remote() for worker in workers])
            sent = time.perf_counter()
            ranks = ray.get([worker.finalize.remote() for worker in workers])
            end = time.perf_counter()
            if step >= 2:
                rows.append(
                    dict(
                        setup_ms=(ready - start) * 1000,
                        exchange_ms=(sent - ready) * 1000,
                        finalize_ms=(end - sent) * 1000,
                        cycle_ms=(end - start) * 1000,
                        ranks=ranks,
                    )
                )
        ray.get([worker.close.remote() for worker in workers])
    finally:
        for worker in workers:
            ray.kill(worker)
    stats = {key: statistics.median(row[key] for row in rows) for key in rows[0] if key != "ranks"}
    stats["cpu_ms"] = statistics.median(max(r["cpu_ms"] for r in row["ranks"]) for row in rows)
    for key in ("free_mib", "rss_mib"):
        stats[key] = statistics.median(r[key] for row in rows for r in row["ranks"] if r["active"])
    print("RESULT", mode, multi, {k: round(v, 2) for k, v in stats.items()}, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    modes = ["keep", "suspend", "rebuild"]
    parser.add_argument("--modes", nargs="+", default=modes, choices=modes)
    args = parser.parse_args()
    ray.init(address="local", num_cpus=8, num_gpus=4, include_dashboard=False, object_store_memory=512 * MIB)
    results = {"torch": torch.__version__, "ray": ray.__version__, "nccl": torch.cuda.nccl.version()}
    results["alloc"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    print("ENV", results, flush=True)
    try:
        for multiple in (False, True):
            for policy in args.modes:
                results[f"{policy}_{multiple}"] = measure(policy, multiple, args.rounds)
                args.output.write_text(json.dumps(results, indent=2))
    finally:
        ray.shutdown()
