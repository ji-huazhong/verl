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

from copy import copy
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from verl.utils.distributed import comm_suspend as comm
from verl.utils.distributed.comm_suspend.coordinator import _disjoint_batches


class Backend:
    def __init__(self):
        self.calls = []
        self.handle_key = object()

    def stats(self):
        return comm.CommSuspendStats(suspended=bool(len(self.calls) % 2))

    def suspend(self):
        self.calls.append("suspend")

    def resume(self):
        self.calls.append("resume")


@pytest.fixture
def coordinator(monkeypatch):
    monkeypatch.setattr(dist, "new_group", lambda **kwargs: object())
    # Use global ranks distinct from report indices in the Gloo control group.
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda pg: [4, 7])
    ctrl = comm.TrainingCommCoordinator(
        SimpleNamespace(synchronize=lambda: None, get_comm_suspend_handle=lambda pg: copy(pg.backend))
    )
    ctrl._gather = lambda value: [value, value]
    return ctrl


def group(name, backend):
    return SimpleNamespace(group_name=name, size=lambda: 2, backend=backend)


def test_megatron_discovers_extension_groups_without_scanning_timeout_registry():
    tp, extra, unrelated = (dist.ProcessGroup(0, 1) for _ in range(3))
    mpu = SimpleNamespace(
        _TENSOR_MODEL_PARALLEL_GROUP=tp,
        _EXTRA_PARALLEL={"shard": [extra]},
        _DATA_PARALLEL_GROUP_GLOO=unrelated,
        _global_process_group_list=[None, tp, unrelated],
    )
    assert list(comm.iter_megatron_groups(mpu)) == [tp, extra]


def test_veomni_partial_initialization_and_legacy_mesh():
    assert not list(comm.iter_veomni_groups(None))
    assert not list(comm.iter_veomni_groups(SimpleNamespace(device_mesh=None)))
    shard = dist.ProcessGroup(0, 1)
    state = SimpleNamespace(
        device_mesh=SimpleNamespace(get_group={"dp_shard_sp": shard}.__getitem__),
        fsdp_enabled=False,
        dp_size=1,
        dp_shard_enabled=True,
        sp_enabled=False,
    )
    assert list(comm.iter_veomni_groups(state)) == [shard]


def test_disjoint_batches_are_independent_of_group_discovery_order():
    a = ("a", (0, 1))
    b = ("b", (1, 2))
    c = ("c", (2, 3))
    d = ("d", (0, 3))
    world = ("world", (0, 1, 2, 3))
    expected = [[a, c], [b, d], [world]]
    assert list(_disjoint_batches([a, b, c, d, world])) == expected
    assert list(_disjoint_batches([world, d, c, b, a])) == expected


def test_same_members_distinct_groups_and_aliases(coordinator):
    a, b = Backend(), Backend()
    coordinator.suspend([group("actor", a), group("ref", a), group("other", b)])
    coordinator.suspend([])
    assert len(coordinator.held) == 2
    coordinator.resume()
    coordinator.resume()
    assert a.calls == b.calls == ["suspend", "resume"]


def test_missing_member_skips_entire_group(coordinator):
    pg = group("actor", Backend())
    coordinator._gather = lambda v: [v, (True, [], None)] if isinstance(v, tuple) else [v, v]
    coordinator.suspend([pg])
    assert not pg.backend.calls


def test_cold_group_is_rechecked_after_first_weight_export(coordinator):
    pg = group("actor", None)
    coordinator.suspend([pg])
    assert coordinator.idle and not coordinator.held
    coordinator.resume()
    pg.backend = Backend()
    coordinator.suspend([pg])
    coordinator.resume()
    assert pg.backend.calls == ["suspend", "resume"]


def test_failed_resume_poisoned(coordinator):
    class BrokenBackend(Backend):
        def resume(self):
            raise RuntimeError("lost device")

    pg = group("actor", BrokenBackend())
    coordinator.suspend([pg])
    with pytest.raises(RuntimeError, match="lost device"):
        coordinator.resume()
    with pytest.raises(RuntimeError, match="failed communication"):
        coordinator.suspend([pg])
    assert coordinator.held


def test_remote_failure_stops_before_next_group(coordinator):
    first, second = group("1", Backend()), group("2", Backend())
    coordinator._gather = lambda value: [value, value] if isinstance(value, tuple) else [value, "peer OOM"]
    with pytest.raises(RuntimeError, match="peer OOM"):
        coordinator.suspend([second, first])
    assert first.backend.calls == ["suspend"]
    assert not second.backend.calls
    with pytest.raises(RuntimeError, match="Restart"):
        coordinator.resume()
