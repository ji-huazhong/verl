# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl.plugin.platform.platform_base import PlatformBase
from verl.utils.distributed.comm_suspend import CommSuspendRegistry, TrainingCommCoordinator, iter_groups


class _GlooPlatform:
    device_name = "cpu"

    def get_comm_suspend_handle(self, pg):
        from verl.utils.distributed.comm_suspend.reloadable import ReloadableCommSuspendHandle

        return ReloadableCommSuspendHandle.from_process_group(pg, self.device_name)

    def synchronize(self):
        pass


def _check_collectives(pg, rank, step):
    shard = torch.tensor([rank + step])
    full = torch.empty(2, dtype=shard.dtype)
    dist.all_gather_into_tensor(full, shard, group=pg, async_op=True).wait()
    assert full.tolist() == [step, step + 1]
    dist.reduce_scatter_tensor(shard, full, group=pg, async_op=True).wait()
    assert shard.item() == 2 * (rank + step)


def _worker(rank, rendezvous):
    platform = _GlooPlatform()
    backend = CommSuspendRegistry.get("reloadable").register_backend("gloo", "cpu")
    timeout = timedelta(seconds=45)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=2, timeout=timeout)
    try:
        coordinator = TrainingCommCoordinator(platform)
        assert platform.get_comm_suspend_handle(coordinator.control) is None
        mesh = dist.init_device_mesh("cpu", (2,))
        world = dist.group.WORLD
        shared, partial, p2p = (dist.new_group(timeout=timeout) for _ in range(3))
        assert platform.get_comm_suspend_handle(shared) is None
        message = torch.tensor([rank])
        if rank == 0:
            dist.isend(message, dst=1, group=p2p).wait()
        else:
            dist.irecv(message, src=0, group=p2p).wait()
            assert message.item() == 0
        assert platform.get_comm_suspend_handle(p2p) is None

        # Actor and ref share two distinct groups with the same ranks. Only rank 0 reports partial.
        groups = list(iter_groups({"actor": (mesh, shared), "ref": (world, shared)}))
        if rank == 0:
            groups.append(partial)
        for pg in (world, shared, partial):
            _check_collectives(pg, rank, 1)
        assert PlatformBase.get_comm_suspend_handle(platform, world) is None
        keys = {pg: platform.get_comm_suspend_handle(pg).handle_key for pg in (world, shared)}
        for step in (2, 3):
            coordinator.suspend(groups)
            assert len(coordinator.held) == 2
            for pg in (world, shared):
                with pytest.raises(RuntimeError, match="suspend"):
                    dist.all_reduce(torch.ones(1), group=pg)
            dist.barrier(group=coordinator.control)
            _check_collectives(partial, rank, step)
            coordinator.resume()
            assert mesh.get_group() is world
            for pg in (world, shared):
                assert platform.get_comm_suspend_handle(pg).handle_key == keys[pg]
                _check_collectives(pg, rank, step)
    finally:
        dist.destroy_process_group()


def test_reloadable_world_and_subgroups(tmp_path):
    from verl.utils.distributed.comm_suspend.reloadable import ReloadableCommSuspendHandle

    if not ReloadableCommSuspendHandle.is_supported("gloo"):
        pytest.skip("Requires PyTorch 2.14+")
    mp.spawn(_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
