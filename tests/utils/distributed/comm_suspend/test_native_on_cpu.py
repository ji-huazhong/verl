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

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from verl.utils.distributed.comm_suspend import CommSuspendRegistry


def test_native_handle_uses_the_registered_device_backend():
    class NativeGloo(dist.ProcessGroupGloo):
        suspended = False
        nbytes = 0

        def memory_stats(self):
            return {"suspended": self.suspended, "suspend": self.nbytes}

        def suspend(self):
            self.suspended = True

        def resume(self):
            self.suspended = False

    # Exercise lazy registration before importing the concrete class.
    handle_cls = CommSuspendRegistry.get("native")
    from verl.utils.distributed.comm_suspend.native import NativeCommSuspendHandle

    assert handle_cls is NativeCommSuspendHandle
    assert handle_cls.register_backend("gloo", "cpu") is None
    assert NativeCommSuspendHandle.is_supported(NativeGloo)
    device = torch.device("cpu")
    pg = dist.ProcessGroup(0, 1)
    backend = NativeGloo(dist.HashStore(), 0, 1, timedelta(seconds=10))
    pg._register_backend(device, dist.ProcessGroup.BackendType.GLOO, backend)

    def lookup():
        return NativeCommSuspendHandle.from_process_group(pg, device, backend_type=NativeGloo)

    assert lookup() is None
    backend.nbytes = 4096
    handle = lookup()
    assert handle.stats().suspendable_bytes == 4096
    handle.suspend()
    with pytest.raises(RuntimeError, match="already suspended"):
        lookup()
    handle.resume()
    assert lookup().handle_key is backend
