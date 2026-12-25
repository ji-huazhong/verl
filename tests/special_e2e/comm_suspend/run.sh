#!/usr/bin/env bash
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

# Set MODEL_PATH to the local, unquantized Qwen/Qwen3.5-4B checkpoint.
# Run from the repo root with Python 3.12, the GPU trainer dependencies and two
# (sync, colocate_async) or four (separate_async, borrow) idle visible GPUs.
# Serialize vLLM jobs on each host. Separate Ray clusters can reuse job IDs in IPC socket paths.
set -euo pipefail
scenario=${1:?select sync, colocate_async, separate_async or borrow}
policy=${2:-both}
backend=${3:-auto}
out=${4:?supply a fresh output directory}
engine=${5:-vllm}
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python}
model=$(cd "${MODEL_PATH:?set MODEL_PATH to Qwen3.5-4B}" && pwd)
if [[ $engine != vllm && ( $engine != sglang || $policy == train || $policy == infer ) ]]; then
    echo "train/infer overrides apply only to vLLM. Supported engines are vllm and sglang." >&2
    exit 2
fi
if [[ $engine == vllm ]]; then
    # Keep the lock in the driver only. Ray workers may outlive the driver on error.
    if [[ -z ${VERL_SMOKE_LOCKED:-} ]]; then
        exec flock -n -o -E 75 "/tmp/verl-comm-vllm-$UID.lock" env VERL_SMOKE_LOCKED=1 bash "$0" "$@"
    fi
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# cuDNN loads its sublibraries at runtime. Prefer the wheels in this interpreter's environment.
nvidia=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
for lib in "$nvidia"/*/lib; do
    if [[ -d $lib ]]; then export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
done
export NCCL_CUMEM_ENABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAY_DEDUP_LOGS=0
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 NCCL_DEBUG=WARN HYDRA_FULL_ERROR=1 RAY_ADDRESS=local
export PYTORCH_NVML_BASED_CUDA_CHECK=1 TOKENIZERS_PARALLELISM=false VERL_LOGGING_LEVEL=INFO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
unset PYTORCH_ALLOC_CONF
extra=()
mode=$scenario
case $scenario in
    sync|colocate_async)
        if [[ $backend == auto ]]; then backend=naive; fi
        ;;
    separate_async|borrow)
        mode=separate_async
        if [[ $backend == auto ]]; then backend=nccl; fi
        extra+=(actor_rollout_ref.rollout.nnodes=1 actor_rollout_ref.rollout.n_gpus_per_node=2
            trainer.v1.separate_async.parameter_sync_step=1 trainer.v1.separate_async.watermark_batches=1
            trainer.v1.separate_async.max_outstanding_batches=1)
        if [[ $scenario == borrow ]]; then
            extra+=(trainer.v1.separate_async.hybrid_rollout.enable_switch=True
                trainer.v1.separate_async.hybrid_rollout.switch_threshold_ratio=1.0
                trainer.v1.separate_async.hybrid_rollout.adaptive_switch_threshold=False
                trainer.v1.sampler.max_off_policy_threshold=1)
        fi
        ;;
    *) exit 2 ;;
esac
case $policy in
    both) enabled=True ;;
    off) enabled=False ;;
    train) enabled=True; extra+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.enable_nccl_comm_suspend=False) ;;
    infer) enabled=False; extra+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.enable_nccl_comm_suspend=True) ;;
    *) exit 2 ;;
esac
if [[ $engine == vllm ]]; then
    extra+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True)
else
    export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
    extra+=(+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton
        +actor_rollout_ref.rollout.engine_kwargs.sglang.sampling_backend=pytorch)
fi
"$py" "$here/fixture.py" "$model" "$out"
printf '%s\n' "$scenario $policy $backend $engine" >"$out/case"
mkdir "$out/observe"
cp "$here/observe.py" "$out/observe/sitecustomize.py"
export PYTHONPATH="$out/observe:$PYTHONPATH" VERL_COMM_TRACE="$out/events"
exec "$py" -u -m verl.trainer.main_ppo \
    trainer.v1.trainer_mode="$mode" trainer.enable_comm_suspend="$enabled" \
    trainer.total_epochs=1 trainer.total_training_steps=3 trainer.nnodes=1 trainer.n_gpus_per_node=2 \
    trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 trainer.resume_mode=disable \
    trainer.default_local_dir="$out/save" trainer.logger='[console]' trainer.experiment_name="$scenario-$policy" \
    hydra.run.dir="$out/hydra" transfer_queue.enable=True transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
    +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init.object_store_memory=1073741824 \
    ray_kwargs.ray_init.num_cpus=32 ray_kwargs.ray_init.runtime_env.py_executable=null \
    data.train_files="$out/prompts.parquet" data.val_files="$out/prompts.parquet" data.return_raw_chat=True \
    data.train_batch_size=4 data.gen_batch_size=1 data.dataloader_num_workers=1 data.shuffle=False data.seed=42 \
    data.max_prompt_length=128 data.max_response_length=32 +data.apply_chat_template_kwargs.enable_thinking=False algorithm.adv_estimator=grpo \
    reward.num_workers=1 reward.custom_reward_function.path="$here/fixture.py" \
    actor_rollout_ref.model.path="$model" actor_rollout_ref.model.use_fused_kernels=False \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.enable_gradient_checkpointing=False actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=2 actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.use_dynamic_bsz=False actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name="$engine" actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.25 actor_rollout_ref.rollout.max_num_seqs=16 \
    actor_rollout_ref.rollout.max_model_len=256 actor_rollout_ref.rollout.max_num_batched_tokens=512 actor_rollout_ref.rollout.agent.num_workers=2 \
    actor_rollout_ref.rollout.ignore_eos=True actor_rollout_ref.rollout.checkpoint_engine.backend="$backend" \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256 \
    "${extra[@]}" "${@:6}"
