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
"""Shared types for native and reloadable training communicators."""

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Literal, Protocol

TrainingCommMode = Literal["native", "reloadable"]


@dataclass(frozen=True)
class CommSuspendStats:
    """Current communicator state. Some backends cannot report buffer sizes."""

    suspended: bool
    suspendable_bytes: int | None = None


class CommSuspendHandle(Protocol):
    """An initialized collective that can release and restore its buffers."""

    @property
    def handle_key(self) -> Hashable:
        """Stable process-local identity shared by all aliases of this communicator."""
        ...

    def suspend(self) -> None: ...
    def resume(self) -> None: ...
    def stats(self) -> CommSuspendStats: ...


@dataclass(frozen=True, kw_only=True)
class CommSuspendPlan:
    """Which engines may suspend idle communicators for a rollout pool."""

    training: TrainingCommMode | None = None
    rollout: bool = False
