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
"""Test-only Python 3.12 return-event observer. Never replaces a training or NCCL method."""

import os
import sys
import time


def observe(code, offset, result):
    name = code.co_qualname
    if name not in {
        "TrainingCommCoordinator.transition",
        "TorchTransferGroup.transition",
        "TorchTransferGroup.close",
        "PyNcclCommunicator.suspend",
        "PyNcclCommunicator.resume",
        "PPOTrainerSeparateAsync.switch_to_rollout",
        "PPOTrainerSeparateAsync.switch_to_trainer",
        "vLLMHttpServer.generate",
        "SGLangHttpServer.generate",
        "FSDPEngine.optimizer_step",
        "CheckpointEngineManager._commit_update",
    }:
        return sys.monitoring.DISABLE
    obj = sys._getframe(1).f_locals["self"]
    if name.startswith("TrainingCommCoordinator"):
        info = f"training {int(obj.idle)} {len(obj.held)}"
    elif name.startswith("TorchTransferGroup"):
        if name.endswith(".close"):
            info = f"closed {obj.rank}"
        else:
            state = (obj.round, obj.held is not None)
            if last.get(id(obj)) == state:
                return
            last[id(obj)] = state
            info = f"transfer {int(state[1])} {obj.rank} {obj.size} {obj.round}"
    elif name.startswith("PyNccl"):
        if obj.disabled:
            return
        info = f"inference {int(obj._suspended)} {id(obj)}"
    elif name.endswith("generate"):
        info = f"generate {obj.rollout_mode.name} {obj.global_steps}"
    elif name.endswith("optimizer_step"):
        info = f"gradient {result}"
    elif name.endswith("_commit_update"):
        info = f"commit {obj._applied_global_steps}"
    else:
        info = f"{name.split('.')[-1]} {obj.global_steps}"
    with open(os.environ["VERL_COMM_TRACE"], "a") as out:
        out.write(f"{time.monotonic_ns()} {os.getpid()} {info}\n")


last = {}
if os.environ.get("VERL_COMM_TRACE"):
    monitor = sys.monitoring
    tool_id = 3
    monitor.use_tool_id(tool_id, "verl_comm_smoke")
    monitor.register_callback(tool_id, monitor.events.PY_RETURN, observe)
    monitor.set_events(tool_id, monitor.events.PY_RETURN)
