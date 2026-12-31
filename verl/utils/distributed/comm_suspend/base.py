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

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from importlib import import_module
from typing import Literal, TypeVar, get_args

TrainingCommMode = Literal["native", "reloadable"]


@dataclass(frozen=True)
class CommSuspendStats:
    """Current communicator state. Some backends cannot report buffer sizes."""

    suspended: bool
    suspendable_bytes: int | None = None


class CommSuspendHandle:
    """A training communicator that can release and restore its buffers.

    A plain base class avoids metaclass conflicts with PyTorch's pybind11 Backend.
    """

    @classmethod
    def register_backend(cls, backend: str, device: str) -> str | None:
        """Return the c10d alias for WORLD, or None to keep the default initialization path."""
        raise NotImplementedError

    @property
    def handle_key(self) -> Hashable:
        """Stable process-local identity shared by all aliases of this communicator."""
        raise NotImplementedError

    def suspend(self) -> None:
        raise NotImplementedError

    def resume(self) -> None:
        raise NotImplementedError

    def stats(self) -> CommSuspendStats:
        raise NotImplementedError


_Handle = TypeVar("_Handle", bound=CommSuspendHandle)


class CommSuspendRegistry:
    """Map each training communication mode to its handle implementation."""

    _handles: dict[TrainingCommMode, type[CommSuspendHandle]] = {}

    @classmethod
    def register(cls, mode: TrainingCommMode) -> Callable[[type[_Handle]], type[_Handle]]:
        """Register a handle class in verl without changing PyTorch's backend registry."""

        def decorator(handle_cls: type[_Handle]) -> type[_Handle]:
            if not issubclass(handle_cls, CommSuspendHandle):
                raise TypeError(f"{handle_cls.__name__} must inherit from CommSuspendHandle")
            if mode in cls._handles:
                raise ValueError(f"Duplicate training communication mode: {mode}")
            cls._handles[mode] = handle_cls
            return handle_cls

        return decorator

    @classmethod
    def get(cls, mode: TrainingCommMode) -> type[CommSuspendHandle]:
        """Load the selected module on first use so native suspension needs no PyBackend."""
        if mode not in cls._handles:
            if mode not in get_args(TrainingCommMode):
                raise ValueError(f"Unsupported training communication mode: {mode}")
            import_module(f".{mode}", __package__)
        return cls._handles[mode]


@dataclass(frozen=True, kw_only=True)
class CommSuspendPlan:
    """Which engines may suspend idle communicators for a rollout pool."""

    training: TrainingCommMode | None = None
    rollout: bool = False
