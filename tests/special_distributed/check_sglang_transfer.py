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
"""Four-GPU FSDP2 -> Ray checkpoint workers -> SGLang HTTP TP2 integration test.

Run from the repo root with PYTHONPATH=. and four idle GPUs in CUDA_VISIBLE_DEVICES.
Requires verl trainer dependencies, SGLang 1.0.0, torch 2.14 and suspend-capable NCCL.
Exercises the separate-async trainer's update hooks with a tiny SGD loop and a single
local replica. No external model, dataset, PPO sampler, or running Ray cluster required.
"""

import asyncio
import importlib.util
import inspect
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import ray
import requests
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

HOST = "127.0.0.1"
PROMPT = [1, 55, 94, 37, 109]
# Llama's HTTP reader reconstructs these row-parallel weights across TP ranks.
READBACK = ("model.layers.0.self_attn.o_proj.weight", "model.layers.1.mlp.down_proj.weight", "model.norm.weight")


def serve(path, port):
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import ServerArgs

    from verl.workers.rollout.sglang.utils.delta_loader import LOADER_FQN

    launch_server(
        ServerArgs(
            model_path=path,
            host=HOST,
            port=port,
            api_key=os.environ["TEST_SGLANG_KEY"],
            admin_api_key=os.environ["TEST_SGLANG_ADMIN"],
            tp_size=2,
            dtype="bfloat16",
            skip_tokenizer_init=True,
            skip_server_warmup=True,
            custom_weight_loader=[LOADER_FQN],
            disable_cuda_graph=True,
            disable_custom_all_reduce=True,
            enable_memory_saver=True,
            attention_backend="triton",
            sampling_backend="pytorch",
            context_length=128,
            max_running_requests=4,
            max_total_tokens=2048,
            mem_fraction_static=0.25,
            log_level="warning",
        )
    )


@ray.remote(num_cpus=0)
class Version:
    def __init__(self):
        self.step = None

    def set_global_steps(self, step):
        self.step = step

    def read(self):
        return self.step


class Replica:
    """Single-node replica using real SGLang admin endpoints and KV eviction."""

    def __init__(self, port, key, admin):
        self.config = SimpleNamespace(external_kv_cache_invalidation="salt")
        self.url = f"http://{HOST}:{port}"
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers["Authorization"] = f"Bearer {key}"
        self.admin_headers = {"Authorization": f"Bearer {admin}"}
        self.paused = self.released = False
        self.workers = []

    def wait(self, process):
        deadline = time.monotonic() + 240
        while process.poll() is None and time.monotonic() < deadline:
            try:
                if self.session.get(self.url + "/health", timeout=3).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise RuntimeError(f"SGLang failed to start, exit={process.poll()}")

    def request(self, endpoint, **payload):
        headers = None if endpoint == "generate" else self.admin_headers
        response = self.session.post(self.url + "/" + endpoint, headers=headers, json=payload, timeout=90)
        response.raise_for_status()
        result = (response.json() or {}) if "application/json" in response.headers.get("Content-Type", "") else {}
        assert result.get("success", True), result
        return result

    def check_weights(self, expected):
        for name, tensor in expected.items():
            response = self.session.post(
                self.url + "/get_weights_by_name",
                headers=self.admin_headers,
                json={"name": name, "truncate_size": tensor.size(0)},
                timeout=30,
            )
            response.raise_for_status()
            actual = torch.tensor(response.json(), dtype=torch.float32)
            torch.testing.assert_close(actual, tensor, rtol=0, atol=0, msg=lambda msg, name=name: f"{name}: {msg}")

    async def abort_all_requests(self, reject_request=False):
        assert not self.paused
        self.request("pause_generation", mode="abort")
        self.paused = True

    async def release_kv_cache(self):
        assert self.paused and not self.released
        self.request("release_memory_occupation", tags=["kv_cache"])
        self.released = True

    async def resume_kv_cache(self):
        assert self.paused and self.released
        self.request("resume_memory_occupation", tags=["kv_cache"])
        self.released = False

    async def resume_generation(self):
        assert self.paused and not self.released
        self.request("continue_generation")
        self.paused = False

    def generate(self):
        assert not self.paused and not self.released
        result = self.request(
            "generate", input_ids=PROMPT, sampling_params={"temperature": 0, "max_new_tokens": 5, "ignore_eos": True}
        )
        assert len(result["output_ids"]) == 5
        return result["output_ids"]


@ray.remote(num_cpus=1)
class Node:
    def __init__(self, rank, port, path, endpoint=None):
        import torch
        import torch.distributed as dist

        self.rank = rank
        assert importlib.util.find_spec("cupy") is None
        torch.cuda.set_device(rank % 2 if endpoint else 0)
        dist.init_process_group(
            "gloo" if endpoint else "nccl", init_method=f"tcp://{HOST}:{port}", rank=rank % 2, world_size=2
        )
        self._rollout_layout_sent = False
        if endpoint:
            self.init_receiver(path, *endpoint)
        else:
            self.init_sender(path)

    def init_sender(self, path):
        from torch.distributed.fsdp import fully_shard
        from transformers import LlamaForCausalLM

        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        model = LlamaForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").cuda()
        fully_shard(model)
        self.initial = [p.to_local().detach().clone() for p in model.parameters()]
        engine = object.__new__(FSDPEngineWithLMHead)
        engine.module = model
        engine._is_lora = engine._is_offload_param = engine._uses_fsdp2_cpu_offload_policy = False
        engine.model_config = SimpleNamespace(lora={}, hf_config=model.config)
        engine.set_rollout_weight_quantizer(None)
        self.actor = SimpleNamespace(engine=engine)

    def init_receiver(self, path, port, admin, version):
        from torch.distributed.device_mesh import init_device_mesh

        from verl.workers.rollout.sglang.http_server_engine import AsyncHttpServerAdapter
        from verl.workers.rollout.sglang.sglang_rollout import ServerAdapter

        class Client(AsyncHttpServerAdapter):
            reject = False
            calls = 0

            async def update_weights_from_tensor(self, req):
                self.calls += 1
                if self.reject and self.calls == 2:
                    self.reject = False
                    raise RuntimeError("injected second flush failure")
                return await super().update_weights_from_tensor(req)

        adapter = object.__new__(ServerAdapter)
        adapter._pd_role = None
        adapter._has_server = False
        adapter.server_actor = version
        adapter.device_mesh = init_device_mesh("cpu", (1, 2, 1), mesh_dim_names=["dp", "infer_tp", "infer_pp"])
        adapter.config = SimpleNamespace(checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1))
        adapter.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="llama"))
        adapter._engine = None
        if self.rank == 2:
            adapter._engine = Client(
                model_path=path, port=port, host=HOST, admin_api_key=admin, launch_server=False, max_attempts=1
            )
        self.server_adapter = adapter

    def expandable_segments(self):
        return torch.cuda.memory._snapshot()["allocator_settings"]["expandable_segments"]

    def create(self, backend, mode):
        from verl.checkpoint_engine import CheckpointEngineRegistry

        if self.rank < 2:
            model = self.actor.engine.module
            with torch.no_grad():
                for param, initial in zip(model.parameters(), self.initial, strict=True):
                    param.to_local().copy_(initial)
            self.optim = torch.optim.SGD(model.parameters(), lr=0.05)
        if self.rank == 3:
            os.environ["NCCL_CUMEM_ENABLE"] = "0" if mode == "fallback" else "1"
        kwargs = {"verify_every": 3} if backend == "delta_sharded" else {"multi_sender": True}
        self.checkpoint_engine = CheckpointEngineRegistry.new(
            backend, 512 << 10, is_master=self.rank == 0, rebuild_group=mode == "rebuild", **kwargs
        )
        return type(self.checkpoint_engine).__name__

    def train(self, iteration):
        model = self.actor.engine.module
        self.optim.zero_grad(set_to_none=True)
        inputs = torch.tensor([PROMPT], device="cuda")
        logits = model(input_ids=inputs, use_cache=False).logits[:, -1, :].float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([20 + iteration], device="cuda"))
        loss.backward()
        self.optim.step()
        assert torch.isfinite(loss)
        return loss.item()

    def weights(self):
        # Read the training model directly, independently of the checkpoint engine's exporter.
        model = self.actor.engine.module
        values = {name: model.get_parameter(name).detach().full_tensor().float().cpu() for name in READBACK}
        return values if self.rank == 0 else None

    def fetch_rollout_layout(self):
        from verl.checkpoint_engine.base import CheckpointEngineWorker

        asyncio.run(CheckpointEngineWorker.fetch_rollout_layout(self))

    def execute_checkpoint_engine(self, method, **kwargs):
        return getattr(self.checkpoint_engine, method)(**kwargs)

    def update_weights(self, global_steps, mode=None):
        from verl.checkpoint_engine.base import CheckpointEngineWorker
        from verl.workers.engine_workers import ActorRolloutRefWorker

        if mode:
            return asyncio.run(inspect.unwrap(ActorRolloutRefWorker.update_weights)(self, global_steps, mode))
        if self.rank == 2:
            self.server_adapter._engine.calls = 0
        asyncio.run(CheckpointEngineWorker.update_weights(self, global_steps))

    def inject(self):
        self.server_adapter._engine.reject = True

    def state(self):
        group = self.checkpoint_engine._transfer
        if group is None:
            return None
        assert bool(group.backend.memory_stats()["suspended"]) == (group.held is not None)
        return group.round, group.held is not None

    def close(self):
        dist.destroy_process_group()


def run_case(backend, mode, group, nodes, replica, version, reference):
    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
    from verl.utils.distributed.comm_suspend import resolve_comm_suspend_plan

    cfg = OmegaConf.load("verl/trainer/config/_generated_ppo_trainer.yaml")
    cfg.trainer.v1.trainer_mode = "separate_async"
    cfg.trainer.enable_comm_suspend = mode != "keep"
    rollout = cfg.actor_rollout_ref.rollout
    rollout.name, rollout.nnodes, rollout.n_gpus_per_node = "sglang", 1, 2
    rollout.checkpoint_engine.backend = backend
    rollout.checkpoint_engine.engine_kwargs = {backend: {"rebuild_group": mode == "rebuild"}}
    trainer = PPOTrainerSeparateAsync(cfg)
    trainer.checkpoint_manager = None
    trainer.curr_step_profile, trainer.timing_raw = False, {}
    trainer.actor_rollout_wg = group
    print("CASE", backend, mode, ray.get([n.create.remote(backend, mode) for n in nodes]), flush=True)
    plan = resolve_comm_suspend_plan(cfg, pool="standalone", backend=backend)
    assert plan.transfer == (mode in ("suspend", "fallback"))
    manager = CheckpointEngineManager(rollout.checkpoint_engine, group, replicas=[replica], comm_plan=plan)
    trainer.standalone_checkpoint_manager = manager
    delta = backend == "delta_sharded"
    previous = None
    try:
        iterations = [0, 1, 1, 1, 1, 1, 2, 2, 3, 3] if delta and mode == "suspend" else [0, 1, 2, 3]
        for step, iteration in enumerate(iterations):
            trainer.global_steps = step
            if iteration and iteration != iterations[step - 1]:
                loss = ray.get([n.train.remote(iteration) for n in nodes[:2]], timeout=90)
                assert loss[0] == loss[1]
            if step == 6:
                ray.get(nodes[2].inject.remote())
                try:
                    trainer.on_step_end()
                except Exception as exc:
                    assert "injected second flush failure" in str(exc), exc
                else:
                    raise AssertionError("failed update was committed")
                assert manager._weights_dirty and manager._applied_global_steps == step - 1
                assert replica.paused and replica.released and ray.get(version.read.remote()) == step - 1
                try:
                    manager.resume_generation_replicas()
                except RuntimeError as exc:
                    assert "mixed" in str(exc)
                else:
                    raise AssertionError("generation resumed on partial weights")
            if step == 0:
                trainer.on_init_end()
            else:
                trainer.on_step_end()
            if step == 6:
                assert trainer._pending_sync_metrics["checkpoint_engine/changed_ratio"] == 1
                print("PASS blocked partial update and re-seeded", flush=True)
            assert manager._applied_global_steps == ray.get(version.read.remote()) == step
            states = ray.get([n.state.remote() for n in nodes])
            for rank, state in enumerate(states):
                if mode == "rebuild" or (delta and rank == 1):
                    assert state is None, states
                else:
                    assert state[1] == (mode == "suspend"), states
            if delta and mode == "suspend" and step:
                assert (states == previous) == (step in (2, 4, 5, 7)), states
            previous = states
            expected, _ = ray.get([n.weights.remote() for n in nodes[:2]], timeout=90)
            replica.check_weights(expected)
            ids = replica.generate()
            assert reference.setdefault(iteration, ids) == ids, (reference, iteration, ids)
            print("CHECK", backend, mode, step, iteration, states, ids, flush=True)
        trainer.on_train_end()
        trainer._finish_comm_suspend()
        assert ray.get([n.state.remote() for n in nodes]) == [None] * 4
        print("CLOSED", backend, mode, flush=True)
    finally:
        manager.close()


def run(path, devices):
    from transformers import LlamaConfig, LlamaForCausalLM

    from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
    from verl.utils.distributed.net_utils import get_free_port
    from verl.workers.engine_workers import ActorRolloutRefWorker

    torch.manual_seed(237)
    config = LlamaConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).bfloat16().save_pretrained(path)
    port, train_port, recv_port = [get_free_port(HOST)[0] for _ in range(3)]
    assert len({port, train_port, recv_port}) == 3
    key, admin = secrets.token_urlsafe(), secrets.token_urlsafe()
    replica = Replica(port, key, admin)
    # TorchMemorySaver needs expandable segments off in SGLang. Leave the Ray processes unchanged.
    server_env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, TEST_SGLANG_KEY=key, TEST_SGLANG_ADMIN=admin)
    server_env.pop("PYTORCH_ALLOC_CONF", None)
    server_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    server = subprocess.Popen(
        [sys.executable, __file__, "serve", path, str(port)],
        env=server_env,
        start_new_session=True,
    )
    try:
        version = Version.remote()
        senders = [Node.options(num_gpus=1).remote(i, train_port, path) for i in range(2)]
        env = {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": devices}
        receivers = Node.options(runtime_env={"env_vars": env})
        replica.workers = [receivers.remote(i + 2, recv_port, path, (port, admin, version)) for i in range(2)]
        nodes = senders + replica.workers
        group = RayWorkerGroup(
            worker_handles=senders, ray_cls_with_init=RayClassWithInitArgs(cls=ray.remote(ActorRolloutRefWorker))
        )
        replica.wait(server)
        print("EXPANDABLE", ray.get([node.expandable_segments.remote() for node in nodes]), flush=True)
        reference = {0: replica.generate()}
        print("READY", reference, flush=True)
        for backend, mode in [
            ("nccl", "keep"),
            ("nccl", "suspend"),
            ("nccl", "fallback"),
            ("nccl", "rebuild"),
            ("delta_sharded", "keep"),
            ("delta_sharded", "suspend"),
            ("delta_sharded", "fallback"),
            ("delta_sharded", "rebuild"),
        ]:
            run_case(backend, mode, group, nodes, replica, version, reference)
        assert len(set(map(tuple, reference.values()))) >= 3
        ray.get([n.close.remote() for n in nodes])
        print("PASS HTTP", reference, flush=True)
    finally:
        replica.session.close()
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def main():
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices)) == len(devices) == 4
    # Let the finally blocks stop the separate HTTP server process group on a test timeout.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices[2:])
    os.environ["NCCL_CUMEM_ENABLE"] = "1"
    ray.init(address="local", num_gpus=2, num_cpus=10, include_dashboard=False, object_store_memory=512 << 20)
    try:
        with tempfile.TemporaryDirectory() as folder:
            run(folder, ",".join(devices[:2]))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2], int(sys.argv[3]))
    else:
        main()
