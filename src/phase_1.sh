#!/usr/bin/env bash
# Fixed Phase 1 (Generator: text -> mol) GRPO training script.
# Fixes: typo `yEXPERIMENT_NAME`, hardcoded Paratera paths, VERL 0.4.0.dev0 model_merger CLI,
# multi-fingerprint reward via custom_reward_function, and parameterized GPU/path settings.
# For full automated multi-round closed-loop training, use `bash src/run_roundtrip.sh`.

set -euo pipefail

ROUND="${1:?Usage: bash src/phase_1.sh <round_idx>}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VERL_ROOT="${VERL_ROOT:?Set VERL_ROOT to your verl repository path}"
RTMOL_SRC="${RTMOL_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WORK_DIR="${WORK_DIR:?Set WORK_DIR to your experiment output directory}"
BASE_HF_MODEL="${BASE_HF_MODEL:?Set BASE_HF_MODEL to the aligned base HF model dir}"
CURRENT_MODEL="${CURRENT_MODEL:-${WORK_DIR}/hf_models_v2/current_hf}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/data_v2}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-chemdfm_rtmol_v2}"
N_GPUS="${N_GPUS:-2}"

export PYTHONPATH="${VERL_ROOT}:${RTMOL_SRC}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0
export VLLM_USE_RMSNORM_KERNEL=0
unset ROCR_VISIBLE_DEVICES || true

RUN_CKPT="${WORK_DIR}/checkpoints_v2/r${ROUND}_phase1"
mkdir -p "${RUN_CKPT}" "${WORK_DIR}/results_v2"

echo "=== [Phase 1 | Round ${ROUND}] text -> mol GRPO Training ==="
"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${DATA_DIR}/phase1_round${ROUND}.parquet" \
    data.val_files="${DATA_DIR}/chebi_val_100.parquet" \
    data.train_batch_size=64 \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${CURRENT_MODEL}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.005 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.50 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=batch \
    custom_reward_function.path="${RTMOL_SRC}/reward/rtmol_reward.py" \
    custom_reward_function.name=compute_scores \
    trainer.critic_warmup=0 \
    trainer.logger='[console]' \
    trainer.project_name=rtmol_v2 \
    trainer.experiment_name="${EXPERIMENT_NAME}_r${ROUND}_p1" \
    trainer.default_local_dir="${RUN_CKPT}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes=1 \
    trainer.save_freq=1000 \
    trainer.test_freq=20 \
    trainer.val_before_train=False \
    trainer.total_epochs=1

LATEST_STEP=$(ls -d "${RUN_CKPT}"/global_step_*/actor 2>/dev/null | sed -E 's|.*/global_step_([0-9]+)/actor|\1|' | sort -nr | head -n1)
if [[ -z "${LATEST_STEP}" ]]; then
    echo "Error: no global_step_*/actor checkpoint found in ${RUN_CKPT}"
    exit 1
fi

"${PYTHON_BIN}" "${VERL_ROOT}/scripts/model_merger.py" \
    --backend fsdp \
    --hf_model_path "${BASE_HF_MODEL}" \
    --local_dir "${RUN_CKPT}/global_step_${LATEST_STEP}/actor" \
    --target_dir "${CURRENT_MODEL}"
for tf in tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json; do
    [[ -e "${BASE_HF_MODEL}/${tf}" ]] && cp -fL "${BASE_HF_MODEL}/${tf}" "${CURRENT_MODEL}/${tf}"
done
echo "Done Phase 1 Round ${ROUND} -> ${CURRENT_MODEL}"
