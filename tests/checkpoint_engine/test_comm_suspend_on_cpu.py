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

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.checkpoint_engine.nccl_checkpoint_engine import MasterMetadata, NCCLCheckpointEngine, WorkerMetadata
from verl.plugin import platform
from verl.utils.distributed import comm_suspend as comm
from verl.workers.config import CheckpointEngineConfig
from verl.workers.rollout import llm_server


def config():
    rollout = dict(name="vllm", free_cache_engine=True, engine_kwargs={"vllm": {}}, checkpoint_engine={})
    return OmegaConf.create(dict(trainer={"enable_comm_suspend": True}, actor_rollout_ref={"rollout": rollout}))


@pytest.mark.parametrize("vendor", ["nvidia", "amd", "huawei", "other"])
def test_pool_scope(monkeypatch, vendor):
    monkeypatch.setattr(platform, "get_platform", lambda: SimpleNamespace(vendor_name=vendor))
    cfg = config()
    supported = vendor in ("amd", "nvidia")
    hybrid = comm.CommSuspendPlan(training=supported, rollout=supported)
    for backend in ("naive", "vllm_ipc"):
        assert comm.resolve_comm_suspend_plan(cfg, pool="hybrid", backend=backend) == hybrid
    rollout = cfg.actor_rollout_ref.rollout
    rollout.enable_sleep_mode = False
    assert comm.resolve_comm_suspend_plan(cfg, pool="hybrid", backend="naive") == comm.CommSuspendPlan()
    rollout.name = "sglang"
    assert comm.resolve_comm_suspend_plan(cfg, pool="hybrid", backend="naive") == comm.CommSuspendPlan(
        training=supported
    )
    rollout.free_cache_engine = False
    assert comm.resolve_comm_suspend_plan(cfg, pool="hybrid", backend="naive") == comm.CommSuspendPlan()
    assert comm.resolve_comm_suspend_plan(cfg, pool="standalone", backend="nccl") == comm.CommSuspendPlan(
        transfer=supported
    )
    assert comm.resolve_comm_suspend_plan(cfg, pool="standalone", backend="vllm_nccl") == comm.CommSuspendPlan()
    rollout.checkpoint_engine.engine_kwargs = {"nccl": {"rebuild_group": True}}
    assert comm.resolve_comm_suspend_plan(cfg, pool="standalone", backend="nccl") == comm.CommSuspendPlan()


def test_disabled_skips_platform_probe(monkeypatch):
    monkeypatch.setattr(platform, "get_platform", Mock(side_effect=AssertionError))
    for cfg in ({}, {"trainer": {"enable_comm_suspend": False}}):
        assert comm.resolve_comm_suspend_plan(cfg, pool="hybrid", backend="naive") == comm.CommSuspendPlan()


def test_sglang_delta_transport(monkeypatch):
    from verl.checkpoint_engine import CheckpointEngineRegistry, DeltaShardedCheckpointEngine
    from verl.utils.distributed.device import is_torch_npu_available

    if not is_torch_npu_available(check_device=False):
        assert CheckpointEngineRegistry.get("delta_sharded") is DeltaShardedCheckpointEngine
    monkeypatch.setattr(platform, "get_platform", lambda: SimpleNamespace(vendor_name="nvidia"))
    cfg = config()
    rollout = cfg.actor_rollout_ref.rollout

    def plan():
        return comm.resolve_comm_suspend_plan(cfg, pool="standalone", backend="delta_sharded")

    assert not plan().transfer
    rollout.name = "sglang"
    rollout.checkpoint_engine.engine_kwargs = {"nccl": {"rebuild_group": True}}
    assert plan() == comm.CommSuspendPlan(transfer=True)
    rollout.checkpoint_engine.engine_kwargs.delta_sharded = {"rebuild_group": True}
    assert not plan().transfer
    engine = DeltaShardedCheckpointEngine(16384, multi_sender=True)
    engine.get_node_id = lambda: "host"
    meta = engine.prepare(suspend_transfer=True)
    assert meta.supports_torch and getattr(engine, "send_buf", None) is None
    engine._transfer = Mock()
    engine._transfer.held = object()
    engine.socket = Mock()
    engine._publisher = ("host", 80)
    engine.rank, engine.world_size = 1, 3
    engine.init_process_group(1, 3, MasterMetadata("host", 80, False, 81, True), 1)
    engine.socket.recv_pyobj.return_value = {"terminal_empty": True}
    assert not list(engine.receive_weights())
    engine._transfer.transition.assert_not_called()
    engine._transfer.broadcast.assert_not_called()
    engine._bcast_recv("payload")
    engine._transfer.transition.assert_called_once_with(False)
    engine._transfer.broadcast.assert_called_once_with("payload")


def test_npu_registration_preserves_hccl_delta(monkeypatch):
    import runpy
    import sys

    from verl.checkpoint_engine import CheckpointEngineRegistry
    from verl.checkpoint_engine.delta_checkpoint_engine import HCCLDeltaMasterMetadata, HCCLDeltaShardedCheckpointEngine
    from verl.utils.distributed import device

    # Exercise the package's conditional registration without loading an NPU runtime.
    monkeypatch.setattr(CheckpointEngineRegistry, "_registry", CheckpointEngineRegistry._registry.copy())
    monkeypatch.setattr(CheckpointEngineRegistry, "_import_errors", {})
    monkeypatch.setattr(device, "is_torch_npu_available", lambda check_device: True)
    monkeypatch.setitem(
        sys.modules, "verl.checkpoint_engine.hccl_checkpoint_engine", SimpleNamespace(HCCLCheckpointEngine=Mock())
    )
    runpy.run_module("verl.checkpoint_engine.__init__")
    cls = CheckpointEngineRegistry.get("delta_sharded")
    assert cls is HCCLDeltaShardedCheckpointEngine
    assert not cls.uses_torch_transfer
    master = HCCLDeltaMasterMetadata("host", 80, False, dist_ip="host", dist_port=81)
    metadata = [WorkerMetadata("host", master), WorkerMetadata("host")]
    _, rollout = cls.build_topology(1, 1, metadata)
    assert rollout["master_metadata"] == [master]
    assert not master.suspend and master.torch_port is None


def test_vllm_only_changes_hybrid_copy(monkeypatch):
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    monkeypatch.delenv("NCCL_DISABLE_MEM_MANAGER", raising=False)
    rollout = config().actor_rollout_ref.rollout
    OmegaConf.set_struct(rollout, True)
    monkeypatch.setattr(llm_server, "get_vendor", lambda: "nvidia")
    inject = llm_server.LLMServerManager._with_comm_suspend
    monkeypatch.setattr(llm_server, "version", lambda _: "0.29.0")
    assert inject(rollout) is rollout
    monkeypatch.setattr(llm_server, "version", lambda _: "0.35.0")
    assert inject(rollout).engine_kwargs.vllm.enable_nccl_comm_suspend
    assert not rollout.engine_kwargs.vllm
    for key in ("enable_nccl_comm_suspend", "enable-nccl-comm-suspend"):
        rollout.engine_kwargs.vllm = {key: False}
        assert inject(rollout) is rollout


@pytest.mark.parametrize("key", ["enable-nccl-comm-suspend", "enable_nccl_comm_suspend"])
def test_cumem_only_overrides_hybrid_default(monkeypatch, key):
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    assert comm.vllm_suspend_env(False, {key: True}) == {}
    assert comm.vllm_suspend_env(True, {key: False}) == {}
    assert comm.vllm_suspend_env(True, {key: True}) == {"NCCL_CUMEM_ENABLE": "1"}
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "0")
    assert comm.vllm_suspend_env(True, {key: True}) == {"NCCL_CUMEM_ENABLE": "0"}
    monkeypatch.setattr(llm_server, "get_vendor", lambda: "nvidia")
    monkeypatch.setattr(llm_server, "version", lambda _: "0.35.0")
    rollout = config().actor_rollout_ref.rollout
    assert llm_server.LLMServerManager._with_comm_suspend(rollout) is rollout
    monkeypatch.setattr(comm.dist, "ProcessGroupNCCL", Backend, raising=False)
    assert not comm.nccl_suspend_available()


class Backend:
    def __init__(self, ptr=1):
        self.ptr = ptr
        self.calls = []

    def _comm_ptr(self):
        return self.ptr

    def memory_stats(self):
        return {"suspend": 1024, "suspended": len(self.calls) % 2}

    def suspend(self):
        self.calls.append("suspend")

    def resume(self):
        self.calls.append("resume")


def test_probe_does_not_initialize_or_steal_groups(monkeypatch):
    monkeypatch.setattr(comm.dist, "ProcessGroupNCCL", Backend, raising=False)
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    monkeypatch.delenv("NCCL_DISABLE_MEM_MANAGER", raising=False)
    assert comm.nccl_handle(Backend(0)) is None
    backend = Backend()
    assert comm.nccl_handle(backend) is backend
    backend.suspend()
    with pytest.raises(RuntimeError, match="another owner"):
        comm.nccl_handle(backend)
    monkeypatch.setenv("NCCL_DISABLE_MEM_MANAGER", "1")
    assert comm.nccl_handle(backend) is None


@pytest.fixture
def coordinator(monkeypatch):
    monkeypatch.setattr(comm.dist, "new_group", lambda **kwargs: object())
    monkeypatch.setattr(comm.dist, "get_process_group_ranks", lambda pg: [0, 1])
    ctrl = comm.TrainingCommCoordinator(
        SimpleNamespace(synchronize=lambda: None, get_comm_suspend_handle=lambda pg: pg)
    )
    ctrl._gather = lambda value: [value, value]
    return ctrl


def group(ptr=1):
    pg = Backend(ptr)
    pg.size = lambda: 2
    pg.group_name = str(ptr)
    return pg


def test_same_members_distinct_groups_and_aliases(coordinator):
    a, b = group(1), group(2)
    coordinator.transition(True, [a, b, a])
    coordinator.transition(True)
    assert len(coordinator.held) == 2
    coordinator.transition(False)
    coordinator.transition(False)
    assert a.calls == b.calls == ["suspend", "resume"]


def test_missing_member_skips_entire_group(coordinator):
    pg = group()
    coordinator._gather = lambda v: [v, (True, [], None)] if isinstance(v, tuple) else [v, v]
    coordinator.transition(True, [pg])
    assert not pg.calls


def test_failed_resume_poisoned(coordinator):
    pg = group()
    coordinator.transition(True, [pg])
    pg.resume = Mock(side_effect=RuntimeError("lost device"))
    with pytest.raises(RuntimeError, match="lost device"):
        coordinator.transition(False)
    with pytest.raises(RuntimeError, match="failed communication"):
        coordinator.transition(True, [pg])
    assert coordinator.held


def test_transport_agreement_and_membership_change():
    meta = [WorkerMetadata("node", supports_torch=True, can_suspend=True) for _ in range(4)]
    meta[0].master = MasterMetadata("localhost", 123, False, 234)
    actor, rollout = NCCLCheckpointEngine.build_topology(2, 2, meta)
    assert actor["rank"] == [0, -1] and rollout["rank"] == [1, 2]
    assert rollout["master_metadata"][0].torch_port == 234
    assert rollout["master_metadata"][0].suspend
    meta[1].can_suspend = False  # trainer rank 1 only participates in export
    _, rollout = NCCLCheckpointEngine.build_topology(2, 2, meta)
    assert rollout["master_metadata"][0].suspend
    meta[-1].can_suspend = False
    actor, rollout = NCCLCheckpointEngine.build_topology(2, 2, meta)
    assert actor["master_metadata"][0].torch_port == 234
    assert not rollout["master_metadata"][0].suspend
    meta[-1].supports_torch = False
    with pytest.raises(RuntimeError, match="Incompatible transfer protocols"):
        NCCLCheckpointEngine.build_topology(2, 2, meta)
    meta[-1].supports_torch = True
    meta[0].previous_member = (235, 0, 3)
    with pytest.raises(RuntimeError, match="membership changed"):
        NCCLCheckpointEngine.build_topology(2, 2, meta)


def test_transfer_group_votes_and_close(monkeypatch):
    backend = Backend()
    backend.shutdown = Mock()
    monkeypatch.setattr(comm.dist, "ProcessGroupNCCL", lambda *args: backend, raising=False)
    mock_platform = SimpleNamespace(
        current_device=lambda: 0, synchronize=lambda device: None, get_comm_suspend_handle=lambda b: b
    )
    group = comm.TorchTransferGroup(comm.dist.HashStore(), 0, 1, mock_platform)
    group.transition(True)
    group.transition(True)
    with pytest.raises(RuntimeError, match="not active"):
        group.broadcast(None)
    group.close()
    assert backend.calls == ["suspend", "resume"]
    backend.shutdown.assert_called_once()


@pytest.mark.parametrize("enabled", [False, True])
def test_final_drain_before_transfer_close(monkeypatch, enabled):
    from verl.checkpoint_engine import base
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    events = []
    monkeypatch.setattr(base.ray, "get", lambda refs: refs)

    def workers(master):
        def execute(method, **kwargs):
            if method == ["prepare"]:
                assert kwargs == ({"suspend_transfer": [True]} if enabled else {})
                return [WorkerMetadata("host", master, supports_torch=True, can_suspend=master is not None)]
            if method == ["init_process_group"]:
                assert not kwargs["master_metadata"][0].suspend  # receiver cannot suspend
            else:
                assert method == ["close_transfer"]
                events.append("sender" if master else "receiver")
            return [None]

        return SimpleNamespace(world_size=1, execute_checkpoint_engine=execute)

    manager = CheckpointEngineManager(
        CheckpointEngineConfig(backend="nccl"),
        workers(MasterMetadata("localhost", 123, False, 234)),
        replicas=[],
        comm_plan=comm.CommSuspendPlan(transfer=enabled),
    )
    try:
        manager.build_process_group(workers(None))
        manager._update_ticket = SimpleNamespace(wait_committed=AsyncMock(side_effect=lambda: events.append("drain")))
        trainer = SimpleNamespace(config=config(), standalone_checkpoint_manager=manager, checkpoint_manager=None)
        trainer.config.trainer.enable_comm_suspend = enabled
        assert not PPOTrainer._finish_comm_suspend(trainer, final=False)
        assert not events
        assert not PPOTrainer._finish_comm_suspend(trainer)
        manager.close_transfer()
        assert events == ["drain", "sender", "receiver"]
    finally:
        manager.close()


def test_delta_reset_restarts_seed_and_verification_schedule():
    from verl.checkpoint_engine import DeltaShardedCheckpointEngine

    engine = DeltaShardedCheckpointEngine(1024, verify_every=2)
    engine._shard_seeded = True
    assert not engine._verify_due()
    engine.reset_delta_baseline()
    assert not engine._shard_seeded
    assert not engine._verify_due()
    assert engine._verify_due()


@pytest.mark.asyncio
async def test_failed_finalize_blocks_generation_even_when_suspend_disabled():
    manager = CheckpointEngineManager(CheckpointEngineConfig(backend="nccl"), Mock(world_size=1), replicas=[])
    manager.actor_wg.execute_checkpoint_engine.return_value = [AsyncMock(return_value=None)()]
    rollout = Mock(world_size=1)
    rollout.update_weights.return_value = [AsyncMock(return_value=None)()]
    rollout.execute_checkpoint_engine.return_value = [AsyncMock(side_effect=RuntimeError("shutdown failed"))()]
    try:
        with pytest.raises(RuntimeError, match="shutdown failed"):
            await manager._commit_update(rollout, [AsyncMock(return_value=None)()], global_steps=3)
        assert manager._applied_global_steps is None
        with pytest.raises(RuntimeError, match="mixed"):
            await manager.resume_generation_replicas()
    finally:
        manager.close()


def test_hybrid_sleep_before_resume():
    events = []
    actor = SimpleNamespace(
        update_weights=lambda **kw: [AsyncMock(side_effect=lambda: events.append(kw["suspend_training"]))()],
        set_training_comms_idle=lambda idle: [AsyncMock(side_effect=lambda: events.append(idle))()],
    )
    replica = SimpleNamespace(sleep=AsyncMock(side_effect=lambda: events.append("sleep")))
    mgr = CheckpointEngineManager(
        CheckpointEngineConfig(backend="naive"),
        actor,
        replicas=[replica],
        comm_plan=comm.CommSuspendPlan(training=True),
    )
    try:
        mgr.update_weights()
        with pytest.raises(RuntimeError, match="Sleep the hybrid pool"):
            mgr.update_weights()
        mgr.sleep_replicas()
        mgr.resume_training_comms()
        assert events == [True, "sleep", False]
    finally:
        mgr.close()
