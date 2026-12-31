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
"""Plan and coordinate communication suspension across training and rollout."""

from .base import CommSuspendHandle, CommSuspendPlan, CommSuspendRegistry, CommSuspendStats, TrainingCommMode
from .coordinator import (
    TrainingCommCoordinator,
    iter_groups,
    iter_megatron_groups,
    iter_veomni_groups,
    resolve_comm_suspend_plan,
)

__all__ = [
    "CommSuspendHandle",
    "CommSuspendPlan",
    "CommSuspendRegistry",
    "CommSuspendStats",
    "TrainingCommCoordinator",
    "TrainingCommMode",
    "iter_groups",
    "iter_megatron_groups",
    "iter_veomni_groups",
    "resolve_comm_suspend_plan",
]
