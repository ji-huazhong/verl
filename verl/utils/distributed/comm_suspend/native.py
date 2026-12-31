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
"""Suspend an existing device backend through its native PyTorch API."""

from .base import CommSuspendHandle, CommSuspendRegistry, CommSuspendStats

try:
    from torch.distributed import get_backend_impl
except ImportError:
    # PyTorch 2.12 exposes native suspension before the public backend lookup.
    def get_backend_impl(pg, *, device):
        return pg._get_backend(device)


@CommSuspendRegistry.register("native")
class NativeCommSuspendHandle(CommSuspendHandle):
    """Use a device backend's native suspend, resume and memory_stats methods."""

    def __init__(self, backend):
        self._backend = backend

    @classmethod
    def register_backend(cls, backend: str, device: str) -> None:
        """Native suspension uses the existing device backend and needs no registration."""
        return None

    @staticmethod
    def is_supported(backend_type: type | None) -> bool:
        """Check the backend API without initializing a device."""
        return all(callable(getattr(backend_type, name, None)) for name in ("suspend", "resume", "memory_stats"))

    @classmethod
    def from_process_group(cls, pg, device, *, backend_type: type) -> "NativeCommSuspendHandle | None":
        """Look up a live collective without initializing a new communicator."""
        if pg is None:
            return None
        backend = get_backend_impl(pg, device=device)
        if not isinstance(backend, backend_type):
            return None
        handle = cls(backend)
        stats = handle.stats()
        if stats.suspended:
            raise RuntimeError("An idle communicator is already suspended by another owner")
        return handle if stats.suspendable_bytes else None

    @property
    def handle_key(self):
        return self._backend

    def suspend(self) -> None:
        self._backend.suspend()

    def resume(self) -> None:
        self._backend.resume()

    def stats(self) -> CommSuspendStats:
        stats = self._backend.memory_stats()
        return CommSuspendStats(suspended=bool(stats["suspended"]), suspendable_bytes=stats["suspend"])
