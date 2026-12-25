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
"""Four-GPU smoke test of the verl checkpoint transport and real FSDP2 optimizer steps.

Run with PYTHONPATH=. python tests/special_distributed/check_comm_suspend.py.
Requires torch>=2.12, a suspend-capable NCCL build and the verl training dependencies.
"""

import asyncio
import json
import statistics
import time
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard

from verl.checkpoint_engine.nccl_checkpoint_engine import MasterMetadata, NCCLCheckpointEngine, WorkerMetadata
from verl.plugin.platform import get_platform
from verl.utils.distributed.comm_suspend import TrainingCommCoordinator, iter_groups


def barrier(store, key):
    if store.add(key, 1) == 4:
        store.set(key + "/ready", "yes")
    store.wait([key + "/ready"])


async def exercise_transport(store, rank, multi):
    with patch("ray.util.get_node_ip_address", return_value="127.0.0.1"):
        engine = NCCLCheckpointEngine(4 * 2**20, is_master=rank == 0, multi_sender=multi)
    engine.get_node_id = lambda: "local"
    # Two DP ranks train a linear layer while two TP ranks use the last published version.
    model = torch.nn.Linear(16, 16, bias=False, device="cuda")
    torch.nn.init.constant_(model.weight, 1 / 8)
    optimizer = torch.optim.SGD(model.parameters(), lr=1 / 8)
    inputs = torch.ones(1, 16, device="cuda")
    world = dist.group.WORLD
    for step in range(4):
        key = f"{multi}/{step}"
        meta = engine.prepare(suspend_transfer=True)
        store.set(f"{key}/{rank}", json.dumps(vars(meta), default=vars))
        inventory = []
        for i in range(4):
            item = json.loads(store.get(f"{key}/{i}"))
            if item["master"]:
                item["master"] = MasterMetadata(**item["master"])
            if item["previous_member"]:
                item["previous_member"] = tuple(item["previous_member"])
            inventory.append(WorkerMetadata(**item))
        trainer, rollout = engine.build_topology(2, 2, inventory)
        setup = trainer if rank < 2 else rollout
        engine.init_process_group(**{k: v[rank % 2] for k, v in setup.items()})
        assert engine.rank == (rank if multi else (0, -1, 1, 2)[rank])
        expected_weight = 1 / 8 - step * 3 / 256
        weights = {
            "small": torch.full((256,), 3 + step, device="cuda"),
            "large": torch.arange(3 * 2**20, device="cuda", dtype=torch.float32) + step,
            "tail": torch.full((257,), -step, device="cuda"),
        }
        if rank < 2:

            def generate(weights):
                yield "linear", model.weight.detach()
                for name, weight in weights.items():
                    dist.all_reduce(weight)
                    yield name, weight

            await engine.send_weights(generate(weights))
        else:
            received = []
            async for name, value in engine.receive_weights():
                if name == "linear":
                    assert torch.all(value == expected_weight), (rank, step)
                    with torch.no_grad():
                        model.weight.copy_(value)
                else:
                    assert torch.equal(value, weights[name] * 2), (rank, step, name)
                received.append(name)
            assert received == ["linear", *weights]
        barrier(store, key + "/commit")
        engine.finalize()
        if engine.rank >= 0:
            assert engine._transfer.held is not None
        else:
            assert engine._transfer is None
        assert dist.group.WORLD is world and dist.get_rank() == rank % 2 and dist.get_world_size() == 2
        if rank < 2:
            # Each gradient is (rank + 1) / 16, so the averaged SGD step subtracts 3 / 256.
            optimizer.zero_grad()
            model(inputs * ((rank + 1) / 16)).sum().backward()
            dist.all_reduce(model.weight.grad)
            model.weight.grad.div_(2)
            optimizer.step()
            assert torch.all(model.weight == expected_weight - 3 / 256)
        else:
            with torch.inference_mode():
                part = slice(0, 8) if rank == 2 else slice(8, 16)
                result = torch.nn.functional.linear(inputs[:, part], model.weight[:, part])
                dist.all_reduce(result)
                assert torch.all(result == 16 * expected_weight)
        probe = torch.ones(1, device="cuda")
        dist.all_reduce(probe)
        assert probe.item() == 2
    engine.close_transfer()
    if rank == 0:
        print(f"PASS multi_sender={multi}, four versions, buckets, DP SGD and TP forward verified", flush=True)


def exercise_fsdp(rank):
    mesh = dist.init_device_mesh("cuda", (2,))
    torch.manual_seed(1)
    model = torch.nn.Linear(128, 128, device="cuda")
    reference = torch.nn.Linear(128, 128, device="cuda")
    reference.load_state_dict(model.state_dict())
    fully_shard(model, mesh=mesh)
    opts = [torch.optim.SGD(m.parameters(), lr=0.1) for m in (model, reference)]
    ctrl = TrainingCommCoordinator(get_platform())
    other = dist.new_group(backend="nccl")
    probe = torch.zeros(1, device="cuda")
    dist.all_reduce(probe, group=other)
    elapsed = []
    for step in range(6):
        batch = torch.randn(64, 128, device="cuda")
        for m, opt in zip((model, reference), opts, strict=True):
            opt.zero_grad()
            m(batch).square().mean().backward()
            opt.step()
        for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(param.full_tensor(), ref)
        torch.cuda.synchronize()
        start = time.perf_counter()
        before = torch.cuda.mem_get_info()[0]
        ctrl.transition(True, iter_groups((mesh, mesh)))
        freed = (torch.cuda.mem_get_info()[0] - before) / 2**20
        assert len(ctrl.held) == 1
        probe.fill_(1)
        dist.all_reduce(probe, group=other)
        assert probe.item() == 2
        ctrl.transition(False)
        elapsed.append((time.perf_counter() - start) * 1000)
    if rank == 0:
        print(
            f"PASS FSDP2 six SGD steps, last free={freed} MiB, rank0 median={statistics.median(elapsed[1:]):.2f} ms",
            flush=True,
        )


def worker(rank, port, side_ports):
    torch.cuda.set_device(rank)
    store = dist.TCPStore("127.0.0.1", port, 5, False, timedelta(seconds=120))
    side_store = dist.TCPStore("127.0.0.1", side_ports[rank // 2], 3, False, timedelta(seconds=120))
    dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        store=side_store,
        rank=rank % 2,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    for multi in (False, True):
        asyncio.run(exercise_transport(store, rank, multi))
        barrier(store, f"finish{multi}")
    exercise_fsdp(rank)
    dist.destroy_process_group()


if __name__ == "__main__":
    server = dist.TCPStore("127.0.0.1", 0, 5, True, wait_for_workers=False)
    sides = [dist.TCPStore("127.0.0.1", 0, 3, True, timedelta(seconds=120), wait_for_workers=False) for _ in range(2)]
    torch.multiprocessing.spawn(worker, (server.port, [s.port for s in sides]), nprocs=4)
