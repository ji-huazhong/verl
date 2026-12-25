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
"""Manage idle NCCL communicators. Never use a suspended group for coordination."""

import logging
import os
from dataclasses import dataclass
from datetime import timedelta

import torch.distributed as dist

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CommSuspendPlan:
    training: bool = False
    rollout: bool = False
    transfer: bool = False


def resolve_comm_suspend_plan(config, *, pool: str, backend: str) -> CommSuspendPlan:
    if not config.get("trainer", {}).get("enable_comm_suspend", False):
        return CommSuspendPlan()
    from verl.plugin.platform import get_platform

    if get_platform().vendor_name not in ("nvidia", "amd"):
        return CommSuspendPlan()
    rollout = config.actor_rollout_ref.rollout
    if pool == "standalone":
        eligible = backend == dist.Backend.NCCL or (backend == "delta_sharded" and rollout.name == "sglang")
        kwargs = rollout.checkpoint_engine.get("engine_kwargs", {}).get(backend) or {}
        return CommSuspendPlan(transfer=eligible and not kwargs.get("rebuild_group", False))
    if pool != "hybrid" or backend not in ("naive", "vllm_ipc") or not rollout.free_cache_engine:
        return CommSuspendPlan()
    vllm = rollout.name == "vllm"
    if vllm and not rollout.get("enable_sleep_mode", True):
        return CommSuspendPlan()
    return CommSuspendPlan(training=True, rollout=vllm)


def vllm_suspend_env(enabled, options):
    """Override verl's legacy cuMem default only for opted-in NVIDIA hybrid replicas."""
    if not enabled:
        return {}
    if not options.get("enable_nccl_comm_suspend", options.get("enable-nccl-comm-suspend", False)):
        return {}
    return {"NCCL_CUMEM_ENABLE": os.getenv("NCCL_CUMEM_ENABLE", "1")}


def iter_groups(value):
    """Read existing process groups without constructing or warming any new groups."""
    if isinstance(value, dist.ProcessGroup):
        yield value
    elif isinstance(value, dict):
        yield from iter_groups(tuple(value.values()))
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from iter_groups(item)
    elif isinstance(value, dist.DeviceMesh):
        yield from value.get_all_groups()


def nccl_suspend_available():
    cls = getattr(dist, "ProcessGroupNCCL", None)
    if os.getenv("NCCL_DISABLE_MEM_MANAGER") == "1" or os.getenv("NCCL_CUMEM_ENABLE") == "0":
        return False
    return all(hasattr(cls, name) for name in ("suspend", "resume", "memory_stats", "_comm_ptr"))


def nccl_handle(pg, device=None):
    """Return only a live collective backend on the current device. No ctypes or implicit init."""
    if not nccl_suspend_available():
        return None
    if isinstance(pg, dist.ProcessGroupNCCL):
        backend = pg
    else:
        if not isinstance(pg, dist.ProcessGroup) or device is None:
            return None
        if not any(d.type == device.type for d in pg._device_types):
            return None
        getter = getattr(pg, "get_backend", None) or pg._get_backend
        backend = getter(device)
    if not isinstance(backend, dist.ProcessGroupNCCL) or not backend._comm_ptr():
        return None
    try:
        stats = backend.memory_stats()
    except RuntimeError as exc:
        if "requires NCCL" in str(exc) or "MemStats not supported" in str(exc):
            return None
        raise
    if stats["suspended"]:
        raise RuntimeError("An idle communicator is already suspended by another owner")
    return backend if stats["suspend"] > 0 else None


def _switch(backend, suspend):
    if suspend:
        backend.suspend()
    else:
        backend.resume()
    if bool(backend.memory_stats()["suspended"]) != suspend:
        raise RuntimeError(f"NCCL did not reach requested suspended={suspend}")


class TrainingCommCoordinator:
    """Serial actor RPCs switch only groups whose members unanimously report a live backend."""

    def __init__(self, platform):
        self.platform = platform
        self.control = dist.new_group(backend="gloo", timeout=timedelta(seconds=120))
        self.held = {}
        self.idle = False
        self.failed = False

    def _gather(self, value):
        result = [None] * dist.get_world_size(self.control)
        dist.all_gather_object(result, value, group=self.control)
        return result

    def _candidates(self, groups):
        seen, candidates = set(), {}
        for pg in groups:
            if pg.size() <= 1:
                continue
            backend = self.platform.get_comm_suspend_handle(pg)
            if backend is None:
                continue
            ptr = backend._comm_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            key = (pg.group_name, tuple(dist.get_process_group_ranks(pg)))
            candidates[key] = backend
        return candidates

    def transition(self, suspend, groups=()):
        if self.failed:
            raise RuntimeError("Cannot reuse a failed communication group. Restart all workers.")
        if self.idle == suspend:
            return
        self.failed = True
        candidates, error = {}, None
        try:
            self.platform.synchronize()
            candidates = self._candidates(groups) if suspend else self.held.copy()
        except Exception as exc:
            error = repr(exc)
        reports = self._gather((suspend, list(candidates), error))
        if any(direction != suspend or err for direction, _, err in reports):
            raise RuntimeError(f"Training communication preflight failed: {reports}")
        # Every rank validates the same plan before anyone calls into NCCL.
        members = {}
        for rank, (_, keys, _) in enumerate(reports):
            for key in keys:
                members.setdefault(key, set()).add(rank)
        incomplete = {key for key, ready in members.items() if ready != set(key[1])}
        if incomplete and not suspend:
            raise RuntimeError(f"Inconsistent resume set for {incomplete}")
        local_plan = sorted(candidates.keys() - incomplete)
        try:
            for key in local_plan:
                backend = candidates[key]
                _switch(backend, suspend)
                if suspend:
                    self.held[key] = backend
                else:
                    del self.held[key]
            self.platform.synchronize()
        except Exception as exc:
            error = f"groups={local_plan}: {exc!r}"
        errors = self._gather(error)
        if any(errors):
            raise RuntimeError(f"Training communication transition failed: {errors}")
        self.idle = suspend
        self.failed = False
        logger.info("Training groups suspended=%s, local count=%d", suspend, len(local_plan))


class TorchTransferGroup:
    """An unregistered NCCL backend spanning independent training and rollout WORLDs."""

    def __init__(self, store, rank, size, platform):
        self.store = store
        self.rank = rank
        self.size = size
        self.platform = platform
        self.device = platform.current_device()
        self.backend = dist.ProcessGroupNCCL(
            dist.PrefixStore(dist.Backend.NCCL, store), rank, size, timedelta(seconds=120)
        )
        self.held = None
        self.round = 0
        self.failed = False

    def broadcast(self, tensor):
        if self.failed or self.held is not None:
            raise RuntimeError("Weight transfer group is not active")
        # BroadcastOperation can run on an executor thread with a different current device.
        with self.platform.device_module.device(self.device):
            self.backend.broadcast(tensor, 0).wait()

    def _votes(self, vote):
        keys = [f"switch/{self.round}/{rank}" for rank in range(self.size)]
        self.store.set(keys[self.rank], vote)
        result = [v.decode() for v in self.store.multi_get(keys)]
        # All members have finished reading the preceding round at this point.
        if self.round:
            self.store.delete_key(f"switch/{self.round - 1}/{self.rank}")
        self.round += 1
        return result

    def transition(self, suspend):
        if self.failed:
            raise RuntimeError("Cannot reuse a failed transfer group")
        if (self.held is not None) == suspend:
            return
        self.failed = True
        try:
            self.platform.synchronize(self.device)
            handle = self.platform.get_comm_suspend_handle(self.backend) if suspend else self.held
            vote = "suspend" if suspend else "resume"
            if handle is None:
                vote = "skip"
        except Exception as exc:
            vote = repr(exc)
        votes = self._votes(vote)
        allowed = ("suspend", "skip") if suspend else ("resume",)
        if any(v not in allowed for v in votes):
            raise RuntimeError(f"Transfer preflight failed: {votes}")
        if "skip" in votes:
            if self.rank == 0 and self.round == 1:
                logger.warning(
                    "Keeping transfer group active, ranks without suspendable handles: %s",
                    [i for i, value in enumerate(votes) if value == "skip"],
                )
            self.failed = False
            return
        try:
            _switch(handle, suspend)
            self.held = handle if suspend else None
            self.platform.synchronize(self.device)
            vote = "done"
        except Exception as exc:
            vote = repr(exc)
        votes = self._votes(vote)
        if any(v != "done" for v in votes):
            raise RuntimeError(f"Transfer transition failed: {votes}")
        self.failed = False

    def close(self):
        self.transition(False)
        self.backend.shutdown()
