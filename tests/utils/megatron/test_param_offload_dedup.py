# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Run with pytest on four GPUs. EP=2 makes the dense and expert replica groups different."""

import pytest
import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig

from verl.workers.engine.megatron.utils.megatron_utils import MegatronParamOffload


class _Model(MegatronModule):
    def __init__(self, config):
        super().__init__(config)
        values = torch.arange(256, device="cuda", dtype=torch.bfloat16)
        self.dense = torch.nn.Parameter(values.clone())
        self.expert = torch.nn.Parameter(values + 256 * mpu.get_expert_model_parallel_rank())
        self.expert.allreduce = False
        self.frozen = torch.nn.Parameter(values[:15].clone().view(3, 5).T, requires_grad=False)
        self.tied = torch.nn.Parameter(self.frozen.detach(), requires_grad=False)
        self.scalar = torch.nn.Parameter(values[1:2].clone(), requires_grad=False)


def _round_trip(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", init_method=rendezvous, world_size=4, rank=rank)
    mpu.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        config = TransformerConfig(
            num_layers=1, hidden_size=64, num_attention_heads=4, num_moe_experts=4, expert_model_parallel_size=2
        )
        for reference in (False, True):
            model = _Model(config)
            chunk = model
            if not reference:
                chunk = DDP(config, DistributedDataParallelConfig(use_distributed_optimizer=True), model)
            manager = MegatronParamOffload([chunk], forward_only=reference)
            expected = [p.detach().clone() for p in model.parameters()]
            manager.offload()
            manager.offload()
            assert all(p.untyped_storage().nbytes() == 0 for p in model.parameters())
            snapshot = manager.snapshot()
            assert all(s.is_pinned() for s in snapshot if s.numel())
            if reference:
                assert [s.numel() for s in snapshot[:2]] == [256 // 4, 256 // 2]
            else:
                assert len(manager.read_only) == 2
                assert snapshot[0].numel() == chunk.buffers[0].param_data.numel() // 4
                assert snapshot[1].numel() == chunk.expert_parallel_buffers[0].param_data.numel() // 2
                manager.reload(load_grad=False, load_frozen_params=False)
                assert model.frozen.untyped_storage().nbytes() == 0
                assert chunk.buffers[0].grad_data.untyped_storage().nbytes() == 0
                assert torch.equal(model.expert, expected[1])

            manager.reload()
            assert all(torch.equal(p, e) for p, e in zip(model.parameters(), expected, strict=True))
            if not reference:
                assert chunk.buffers[0].grad_data.count_nonzero().item() == 0
            # The read-only backup is not rewritten on repeated switches.
            versions = [s.host._version for s in manager.read_only]
            manager.offload()
            assert [s.host._version for s in manager.read_only] == versions
            manager.reload()
            manager.invalidate_read_only()
            for p in model.parameters():
                p.detach().add_(8)
            changed = manager.snapshot()
            manager.offload()
            manager.restore(snapshot)
            manager.reload()
            assert all(torch.equal(p, e) for p, e in zip(model.parameters(), expected, strict=True))
            manager.restore(changed)
            assert model.frozen.data_ptr() == model.tied.data_ptr()
            assert torch.equal(model.frozen, expected[2] + 16)
            manager.offload()
            manager.reload()
            assert torch.equal(model.dense, expected[0] + 8)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires DP=4 with EP=2")
def test_megatron_dedup_round_trip(tmp_path):
    torch.multiprocessing.spawn(_round_trip, args=((tmp_path / "init").as_uri(),), nprocs=4)
