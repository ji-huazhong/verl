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

import asyncio
import threading
from types import SimpleNamespace

import pytest

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.utils.distributed.comm_suspend import CommSuspendPlan
from verl.workers.config import CheckpointEngineConfig


def test_worker_switch_keeps_event_loop_responsive_and_binds_device(monkeypatch):
    from verl.workers import engine_workers

    device = threading.local()
    device.index = 3
    platform = SimpleNamespace(current_device=lambda: device.index, set_device=lambda i: setattr(device, "index", i))
    monkeypatch.setattr(engine_workers, "get_platform", lambda: platform)
    worker = object.__new__(engine_workers.ActorRolloutRefWorker)
    worker._training_comms_lock = threading.Lock()
    worker.actor = worker.ref = None

    async def run():
        loop = asyncio.get_running_loop()
        ready = threading.Event()

        def suspend(groups):
            assert device.index == 3
            loop.call_soon_threadsafe(ready.set)
            assert ready.wait(timeout=5), "worker event loop was blocked"

        worker._training_comms = SimpleNamespace(suspend=suspend)
        await worker.set_training_comms_idle(True)

    asyncio.run(run())


def test_hybrid_sleep_before_resume():
    events = []

    async def record(event):
        events.append(event)

    actor = SimpleNamespace(
        update_weights=lambda **kw: [record(kw["suspend_training_comms"])],
        set_training_comms_idle=lambda idle: [record(idle)],
    )
    replica = SimpleNamespace(sleep=lambda: record("sleep"))
    mgr = CheckpointEngineManager(
        CheckpointEngineConfig(backend="naive"),
        actor,
        replicas=[replica],
        comm_plan=CommSuspendPlan(training="native"),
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


def test_naive_wake_failure_blocks_weight_export_and_unsafe_resume():
    events = []

    async def update_weights(**kwargs):
        assert kwargs["suspend_training_comms"]
        events.append("suspend")
        raise RuntimeError("KV cache wake failed")

    async def sleep():
        events.append("sleep")

    actor = SimpleNamespace(update_weights=lambda **kw: [update_weights(**kw)])
    mgr = CheckpointEngineManager(
        CheckpointEngineConfig(backend="naive"),
        actor,
        replicas=[SimpleNamespace(sleep=sleep)],
        comm_plan=CommSuspendPlan(training="native"),
    )
    try:
        with pytest.raises(RuntimeError, match="KV cache wake failed"):
            mgr.update_weights()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.sleep_replicas()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.update_weights()
        assert events == ["suspend", "sleep"]
    finally:
        mgr.close()


def test_failed_resume_cannot_be_retried():
    async def resume(idle):
        assert idle is False
        raise RuntimeError("resume failed")

    actor = SimpleNamespace(update_weights=lambda **kw: [], set_training_comms_idle=lambda idle: [resume(idle)])
    mgr = CheckpointEngineManager(
        CheckpointEngineConfig(backend="naive"),
        actor,
        replicas=[],
        comm_plan=CommSuspendPlan(training="native"),
    )
    try:
        mgr.update_weights()
        assert mgr.training_idle
        with pytest.raises(RuntimeError, match="resume failed"):
            mgr.resume_training_comms()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.resume_training_comms()
        with pytest.raises(RuntimeError, match="Restart all workers"):
            mgr.update_weights()
    finally:
        mgr.close()


def test_profiling_restores_training_groups_only_after_success(monkeypatch):
    from verl.trainer.ppo.v1 import trainer_base

    events = []
    workers = SimpleNamespace(set_training_comms_idle=lambda idle: [idle])
    monkeypatch.setattr(trainer_base.ray, "get", events.extend)
    with trainer_base._profile_with_idle_training(workers, enabled=True):
        events.append("sleep")
    assert events == [True, "sleep", False]

    events.clear()
    with pytest.raises(ValueError, match="engine initialization"):
        with trainer_base._profile_with_idle_training(workers, enabled=True):
            raise ValueError("engine initialization")
    assert events == [True]
