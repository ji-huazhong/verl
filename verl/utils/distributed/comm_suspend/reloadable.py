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
"""Rebuild only the device backend of a training PG, preserving the PG and its CPU backend.

PyTorch 2.14's PyBackend wraps Work and forwards wait/get_future. Callers that poll
Work.is_completed(), cache device handles or capture collectives cannot use this path.
"""

import logging
import weakref
from functools import cache

import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d as c10d

from .base import CommSuspendHandle, CommSuspendRegistry, CommSuspendStats

logger = logging.getLogger(__name__)


@CommSuspendRegistry.register("reloadable")
class ReloadableCommSuspendHandle(dist._Backend, CommSuspendHandle):
    """Keep a process group alive while its device backend is released and rebuilt."""

    # Split children retain their parent's communicator across generations.
    supports_splitting = False
    supports_shrinking = False
    supports_reconfigure = False
    supports_window = False
    supports_time_estimate = False

    def __init__(self, opts, factory, device):
        super().__init__(opts.group_rank, opts.group_size)
        self._pg = weakref.ref(opts.process_group)
        self._store = opts.store
        self._members = opts.global_ranks_in_group
        self._group_id = opts.group_id
        self._timeout = opts.timeout
        self._factory = factory
        self._device = device
        self.generation = 0
        self._collective_used = False
        self._coalescing = False
        self._inner = self._create(opts.process_group)
        self._name = self._inner.name()

    @staticmethod
    def is_supported(backend: str) -> bool:
        """Check PyBackend and the device's extended c10d factory before creating WORLD."""
        if not (
            dist.is_gloo_available()
            # DETAIL wraps the Python backend in a C++ wrapper that cannot dispatch its collectives.
            and dist.get_debug_level() != dist.DebugLevel.DETAIL
            and hasattr(dist.Backend, "_ensure_backend_registered")
            and hasattr(getattr(c10d, "_DistributedBackendOptions", None), "process_group")
            and not getattr(c10d, "_use_torchcomms_enabled", lambda: False)()
        ):
            return False
        dist.Backend._ensure_backend_registered(backend)
        plugin = dist.Backend._plugins.get(backend.upper())
        return plugin is not None and plugin.extended_api

    @classmethod
    @cache
    def register_backend(cls, backend: str, device: str) -> str:
        """Return a c10d alias so PyTorch creates the proxy when it builds WORLD and its default subgroups."""
        if not cls.is_supported(backend):
            raise RuntimeError(f"Reloading {backend} requires PyTorch 2.14+, Gloo and an extended c10d factory")
        plugin = dist.Backend._plugins[backend.upper()]

        def create(opts, backend_options):
            if opts.split_from is not None or opts.enable_reconfigure or backend_options is not None:
                # Never discard options or recreate a group that depends on its parent.
                logger.debug("Leaving group %s with custom options or split parent unmanaged", opts.group_id)
                return plugin.creator_fn(opts, backend_options)
            return cls(opts, plugin.creator_fn, device)

        alias = f"verl_reloadable_{backend}"
        dist.Backend.register_backend(alias, create, extended_api=True, devices=[device])
        return alias

    @classmethod
    def from_process_group(cls, pg: dist.ProcessGroup | None, device: str) -> "ReloadableCommSuspendHandle | None":
        """Look up an existing collective backend, skipping lazy and P2P-only groups."""
        if pg is None:
            return None
        config = dist.get_backend_config(pg).split(",")
        if not any(entry.startswith(f"{device}:verl_reloadable_") for entry in config):
            logger.debug("Skipping group %s without a managed %s backend", pg.group_name, device)
            return None
        backend = dist.get_backend_impl(pg, device=torch.device(device))
        if not isinstance(backend, cls) or not backend._collective_used:
            logger.debug("Skipping unmanaged, unused or P2P-only group %s", pg.group_name)
            return None
        if backend._coalescing or backend.stats().suspended:
            raise RuntimeError(f"Group {pg.group_name} is coalescing or already suspended")
        return backend

    def _create(self, pg):
        # Reuse the original group/device store, including WORLD's empty rank list.
        # Replaying dist.new_group here would require participation from non-members.
        opts = c10d._DistributedBackendOptions()
        opts.store = dist.PrefixStore(f"generation/{self.generation}/", self._store)
        opts.group_rank, opts.group_size = self.rank(), self.size()
        opts.group_id = self._group_id
        opts.global_ranks_in_group = self._members
        opts.timeout = self._timeout
        opts.process_group = pg
        opts.split_from = None
        opts.enable_reconfigure = False
        backend = self._factory(opts, None)
        backend._set_group_uid(self._group_id)
        return backend

    @property
    def handle_key(self):
        return self

    def stats(self):
        return CommSuspendStats(suspended=self._inner is None)

    def suspend(self):
        if self._coalescing:
            raise RuntimeError("Cannot suspend an open coalescing region")
        self.shutdown()

    def resume(self):
        if self._inner is not None:
            return
        pg = self._pg()
        if pg is None:
            raise RuntimeError("Training process group was destroyed while suspended")
        self.generation += 1
        self._inner = self._create(pg)
        # Force lazy rendezvous before reporting completion.
        probe = torch.ones(1, device=self._device, dtype=torch.float32)
        dist.all_reduce(probe, group=pg)
        if probe.item() != self.size():
            raise RuntimeError("Training communicator failed its resume check")

    def shutdown(self):
        inner, self._inner = self._inner, None
        if inner is not None:
            inner.shutdown()

    def abort(self):
        inner, self._inner = self._inner, None
        if inner is not None:
            inner.abort()

    def _active(self):
        if self._inner is None:
            raise RuntimeError("Training communicator is suspended")
        return self._inner

    def __getattr__(self, name):
        # Some device plugins dispatch Python-only extensions directly to the backend.
        # Forward only communication operations, never expose raw communicator handles.
        extensions = (
            "batch_isend_irecv",
            "reduce_scatter_tensor_uneven",
            "all_gather_into_tensor_uneven",
            "alltoallvc",
        )
        if name not in extensions or not hasattr(self._active(), name):
            raise AttributeError(name)
        # A cached method must follow the proxy across generations.
        return _forward(name, collective=name != "batch_isend_irecv").__get__(self)

    def getBackendName(self):
        return self._name

    @property
    def options(self):
        return self._active().options

    @property
    def supports_coalescing(self):
        return self._active().supports_coalescing

    def start_coalescing(self):
        self._active()._start_coalescing()
        self._coalescing = True

    def end_coalescing(self):
        work = self._active()._end_coalescing()
        self._coalescing = False
        return work

    def set_timeout(self, timeout):
        self._active().set_timeout(timeout)
        self._timeout = timeout


# PyBackend looks up virtual overrides on the class, so __getattr__ alone cannot
# forward collectives. Keep their Work objects asynchronous, including coalesced ops.
def _forward(name, *, collective):
    def call(self, *args, **kwargs):
        result = getattr(self._active(), name)(*args, **kwargs)
        if collective:
            self._collective_used = True
        return result

    return call


for _op in (
    "allreduce",
    "allreduce_sparse",
    "allreduce_coalesced",
    "reduce",
    "broadcast",
    "barrier",
    "allgather",
    "allgather_coalesced",
    "all_gather_single",
    "all_gather_single_coalesced",
    "reduce_scatter",
    "reduce_scatter_single",
    "reduce_scatter_single_coalesced",
    "all_to_all_single",
    "alltoall",
    "gather",
    "scatter",
):
    setattr(ReloadableCommSuspendHandle, _op, _forward(_op, collective=True))

for _op in (
    "send",
    "recv",
    "recv_anysource",
    "get_error",
    "_get_sequence_number_for_group",
    "_set_sequence_number_for_group",
    "_wait_for_pending_works",
    "eager_connect_single_device",
):
    setattr(ReloadableCommSuspendHandle, _op, _forward(_op, collective=False))
