#!/usr/bin/env bash
# Unified, reproducible, bug-free RTMol v2 Round-Trip GRPO Training & Evaluation Orchestrator.
#
# Architecture (2x H200 / 2x H100+):
#   - Phase 1 (Generator GRPO): Uses GPUs 0,1 (n_gpus_per_node=2, TP=1) with RDKit multi-fingerprint reward.
#   - Phase 2 (Joint Round-Trip Captioner + 25% Generator Replay GRPO):
#       * GPU 1 runs a persistent frozen Generator vLLM OpenAI HTTP server (temperature=0.0, zero OOM).
#       * GPU 0 runs VERL GRPO with Anti-SMILES-Leakage Guard + multi-fingerprint reward.
#   - Clean FSDP -> HF checkpoint merging between every phase using VERL 0.4.0.dev0 model_merger.py.
#   - Evaluates on ChEBI-100 after Base, R1-P1, R1-P2, R2-P1, R2-P2 (and ChEBI-val-500 at Base & Final).

set -euo pipefail

# === Configurable paths & hyperparameters ===
PYTHON_BIN="${PYTHON_BIN:-python3}"
VERL_ROOT="${VERL_ROOT:?Set VERL_ROOT to your VERL repository path}"
RTMOL_SRC="${RTMOL_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WORK_DIR="${WORK_DIR:?Set WORK_DIR to a writable experiment directory}"
BASE_MODEL_RAW="${BASE_MODEL_RAW:?Set BASE_MODEL_RAW to your base HF model path (e.g., ChemDFM-v1.5-8B or Qwen3-8B)}"
TRAIN_TSV="${TRAIN_TSV:?Set TRAIN_TSV to ChEBI-20 train.txt}"
VAL_TSV="${VAL_TSV:?Set VAL_TSV to ChEBI-20 validation.txt}"
TEST_TSV="${TEST_TSV:?Set TEST_TSV to ChEBI-100 test TSV}"
NLTK_DATA_DIR="${NLTK_DATA_DIR:-${WORK_DIR}/nltk_data}"

ROUNDS="${ROUNDS:-2}"
PHASE1_SIZE="${PHASE1_SIZE:-1920}"   # 30 steps @ batch 64
PHASE2_SIZE="${PHASE2_SIZE:-2560}"   # 40 steps @ batch 64
REPLAY_RATIO="${REPLAY_RATIO:-0.35}"
TRAIN_BS="${TRAIN_BS:-64}"
MINI_BS="${MINI_BS:-32}"
ROLLOUT_N="${ROLLOUT_N:-16}"
LR="${LR:-1e-6}"
KL_COEF="${KL_COEF:-0.005}"
SEED="${SEED:-42}"
GEN_PORT="${GEN_PORT:-8001}"
PROMPT_MODE="${PROMPT_MODE:-human_assistant}"   # human_assistant (ChemDFM) | qwen3_nothink (Qwen3)
RTMOL_REWARD_TYPE="${RTMOL_REWARD_TYPE:-chem}"  # chem (RTMol) | text (Table 4 text. with RT) | unidirectional (Table 4 without RT)
SKIP_VAL500="${SKIP_VAL500:-0}"
EVAL_INTERMEDIATE="${EVAL_INTERMEDIATE:-0}"     # Keep test set untouched until training completes
export RTMOL_REWARD_TYPE

export PYTHONPATH="${VERL_ROOT}:${RTMOL_SRC}:${PYTHONPATH:-}"
export NLTK_DATA="${NLTK_DATA_DIR}"
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0
export VLLM_USE_RMSNORM_KERNEL=0
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
unset ROCR_VISIBLE_DEVICES || true

DATA_DIR="${WORK_DIR}/data_v2"
CKPT_DIR="${WORK_DIR}/checkpoints_v2"
HF_DIR="${WORK_DIR}/hf_models_v2"
RES_DIR="${WORK_DIR}/results_v2"
LOG_DIR="${WORK_DIR}/logs_v2"
mkdir -p "${DATA_DIR}" "${CKPT_DIR}" "${HF_DIR}" "${RES_DIR}" "${LOG_DIR}"
cd "${WORK_DIR}"

GEN_PIDS=()
cleanup_gen_server() {
    for pid in "${GEN_PIDS[@]:-}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            echo ">>> Stopping frozen Generator vLLM server (PID=${pid})..."
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    GEN_PIDS=()
}
trap cleanup_gen_server EXIT

start_gen_servers() {
    local model_path="$1"
    local log_prefix="$2"
    shift 2
    local gpu_ids=("$@")
    cleanup_gen_server

    local endpoints=()
    local idx=0
    for gpu_id in "${gpu_ids[@]}"; do
        local port=$((GEN_PORT + idx))
        local log_file="${log_prefix}_gpu${gpu_id}.log"
        echo ">>> Starting frozen Generator vLLM server on GPU ${gpu_id} (port ${port}) with ${model_path} (sleep_mode=${RTMOL_GEN_SLEEP_MODE:-0})..."
        local sleep_flags=()
        if [[ "${RTMOL_GEN_SLEEP_MODE:-0}" == "1" ]]; then
            sleep_flags+=(--enable-sleep-mode)
        fi
        VLLM_SERVER_DEV_MODE=1 CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server \
            --model "${model_path}" \
            --served-model-name generator \
            --host 127.0.0.1 \
            --port "${port}" \
            --tensor-parallel-size 1 \
            --gpu-memory-utilization "${GEN_VLLM_MEM}" \
            --max-model-len 1024 \
            --enforce-eager \
            --trust-remote-code \
            --disable-log-requests \
            "${sleep_flags[@]}" \
            > "${log_file}" 2>&1 &
        GEN_PIDS+=("$!")
        endpoints+=("http://127.0.0.1:${port}")
        idx=$((idx + 1))
    done

    for idx in "${!gpu_ids[@]}"; do
        local port=$((GEN_PORT + idx))
        local pid="${GEN_PIDS[$idx]}"
        local log_file="${log_prefix}_gpu${gpu_ids[$idx]}.log"
        local ready=0
        for attempt in $(seq 1 90); do
            if ! kill -0 "${pid}" 2>/dev/null; then
                echo "❌ Generator vLLM server on port ${port} exited! Last 40 lines:"
                tail -n 40 "${log_file}" || true
                exit 1
            fi
            if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
                echo "✅ Frozen Generator vLLM server ready on port ${port} (${attempt}x2s)"
                if [[ "${RTMOL_GEN_SLEEP_MODE:-0}" == "1" ]]; then
                    curl -sf -X POST "http://127.0.0.1:${port}/sleep?level=1" >/dev/null 2>&1 && \
                        echo "💤 Put Frozen Generator server on port ${port} to sleep until reward step"
                fi
                ready=1
                break
            fi
            sleep 2
        done
        if [[ "${ready}" -ne 1 ]]; then
            echo "❌ Timed out waiting for Generator vLLM server on port ${port}!"
            tail -n 40 "${log_file}" || true
            exit 1
        fi
    done

    local IFS=","
    export RTMOL_GEN_ENDPOINTS="${endpoints[*]}"
    echo "✅ Active Generator endpoints: ${RTMOL_GEN_ENDPOINTS}"
}

merge_latest_fsdp() {
    local run_ckpt_dir="$1"
    local ref_hf_dir="$2"
    local target_hf_dir="$3"

    local latest_step
    latest_step=$(ls -d "${run_ckpt_dir}"/global_step_*/actor 2>/dev/null | \
        sed -E 's|.*/global_step_([0-9]+)/actor|\1|' | sort -nr | awk 'NR==1{print $1}')
    if [[ -z "${latest_step}" ]]; then
        echo "❌ No global_step_*/actor found under ${run_ckpt_dir}"
        exit 1
    fi
    local actor_dir="${run_ckpt_dir}/global_step_${latest_step}/actor"
    echo ">>> Merging FSDP checkpoint ${actor_dir} -> ${target_hf_dir}..."
    rm -rf "${target_hf_dir}"
    mkdir -p "${target_hf_dir}"
    "${PYTHON_BIN}" "${VERL_ROOT}/scripts/model_merger.py" \
        --backend fsdp \
        --hf_model_path "${ref_hf_dir}" \
        --local_dir "${actor_dir}" \
        --target_dir "${target_hf_dir}"
    # Copy all tokenizer & generation config files (VERL 0.4.0.dev0 model_merger only writes weights+config)
    for tf in tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json; do
        if [[ -e "${ref_hf_dir}/${tf}" ]]; then
            cp -fL "${ref_hf_dir}/${tf}" "${target_hf_dir}/${tf}"
        fi
    done
    # Clean heavy FSDP optimizer states after successful HF merge to save disk space
    rm -rf "${run_ckpt_dir}"
    echo "✅ Merged and cleaned FSDP ckpt -> ${target_hf_dir}"
}

eval_checkpoint() {
    local tag="$1"
    local model_path="$2"
    local eval_tsv="$3"
    echo ">>> Evaluating [${tag}] on ${eval_tsv}..."
    CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" "${RTMOL_SRC}/valid_final.py" \
        --model_path "${model_path}" \
        --test_tsv "${eval_tsv}" \
        --output_file "${RES_DIR}/${tag}.xlsx" \
        --summary_json "${RES_DIR}/${tag}.json" \
        --prompt_mode "${PROMPT_MODE}" \
        --tp 1 \
        --gpu_mem 0.85 \
        --nltk_data "${NLTK_DATA_DIR}"
}

# === Step 0: Prepare Zero-Leakage Data & Aligned Base Model ===
ALIGNED_BASE="${HF_DIR}/round0_base_aligned"
echo ">>> [Step 0] Preparing zero-leakage datasets and ${PROMPT_MODE}-aligned base model (reward=${RTMOL_REWARD_TYPE})..."
"${PYTHON_BIN}" "${RTMOL_SRC}/data_preprocess/prepare_rtmol_data.py" \
    --train_tsv "${TRAIN_TSV}" \
    --val_tsv "${VAL_TSV}" \
    --test_tsv "${TEST_TSV}" \
    --out_dir "${DATA_DIR}" \
    --rounds "${ROUNDS}" \
    --phase1_size "${PHASE1_SIZE}" \
    --phase2_size "${PHASE2_SIZE}" \
    --replay_ratio "${REPLAY_RATIO}" \
    --seed "${SEED}" \
    --prompt_mode "${PROMPT_MODE}" \
    --align_chemdfm_src "${BASE_MODEL_RAW}" \
    --align_chemdfm_dst "${ALIGNED_BASE}"

# Evaluate Round 0 Base (skip if already computed)
CURRENT_MODEL="${ALIGNED_BASE}"
[[ -f "${RES_DIR}/round0_base_chebi100.json" ]] || eval_checkpoint "round0_base_chebi100" "${CURRENT_MODEL}" "${TEST_TSV}"
if [[ "${SKIP_VAL500}" != "1" ]]; then
    [[ -f "${RES_DIR}/round0_base_val500.json" ]] || eval_checkpoint "round0_base_val500" "${CURRENT_MODEL}" "${DATA_DIR}/chebi_val_500.tsv"
fi

# Auto-detect GPU topology & VRAM (supports 2x H100 80GB with sleep-mode, 2x H200 141GB, or 4+ GPUs)
TOTAL_GPUS=$(nvidia-smi --list-gpus | wc -l | tr -d ' ')
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR==1{print $1}')
echo ">>> Detected ${TOTAL_GPUS} GPUs (${GPU_MEM_MB} MiB/GPU) on host"
if [[ "${TOTAL_GPUS}" -ge 4 ]]; then
    P1_CUDA_DEVS="0,1,2,3"
    P1_NGPUS=4
    P2_CUDA_DEVS="0,1"
    P2_NGPUS=2
    P2_GEN_GPUS=(2 3)
    GEN_VLLM_MEM="0.80"
    P2_PARAM_OFFLOAD="False"
    P2_VLLM_MEM="0.45"
    export RTMOL_GEN_SLEEP_MODE=0
elif [[ "${GPU_MEM_MB}" -ge 100000 ]]; then
    # 2x H200 (141GB): plenty of VRAM headroom to run 2-GPU VERL + persistent Generator simultaneously
    P1_CUDA_DEVS="0,1"
    P1_NGPUS=2
    P2_CUDA_DEVS="0,1"
    P2_NGPUS=2
    P2_GEN_GPUS=(1)
    GEN_VLLM_MEM="0.22"
    P2_PARAM_OFFLOAD="False"
    P2_VLLM_MEM="0.35"
    export RTMOL_GEN_SLEEP_MODE=0
else
    # 2x H100/A800 (80GB): use vLLM sleep-mode on Frozen Generator so VERL gets 100% of GPU 1 during FSDP backward!
    P1_CUDA_DEVS="0,1"
    P1_NGPUS=2
    P2_CUDA_DEVS="0,1"
    P2_NGPUS=2
    P2_GEN_GPUS=(1)
    GEN_VLLM_MEM="0.23"
    P2_PARAM_OFFLOAD="True"
    P2_VLLM_MEM="0.35"
    export RTMOL_GEN_SLEEP_MODE=1
fi

# === Multi-Round Closed-Loop RTMol v2 Training ===
for r in $(seq 1 "${ROUNDS}"); do
    echo -e "\n======================================================="
    echo "  RTMol v2 — ROUND ${r} / ${ROUNDS}"
    echo "======================================================="

    # --- Phase 1: Generator GRPO (text -> mol) ---
    P1_CKPT="${CKPT_DIR}/r${r}_phase1"
    P1_HF="${HF_DIR}/r${r}_phase1_hf"
    if [[ -f "${P1_HF}/model.safetensors.index.json" || -f "${P1_HF}/model.safetensors" ]]; then
        echo ">>> [Round ${r} | Phase 1] Resuming from existing merged HF checkpoint: ${P1_HF}"
    else
        rm -rf "${P1_CKPT}"
        echo ">>> [Round ${r} | Phase 1] Generator GRPO (${P1_NGPUS} GPUs: ${P1_CUDA_DEVS}) starting from ${CURRENT_MODEL}..."
        CUDA_VISIBLE_DEVICES="${P1_CUDA_DEVS}" "${PYTHON_BIN}" -m verl.trainer.main_ppo \
            hydra.output_subdir=null \
            algorithm.adv_estimator=grpo \
            data.train_files="${DATA_DIR}/phase1_round${r}.parquet" \
            data.val_files="${DATA_DIR}/chebi_dev_100.parquet" \
            data.train_batch_size="${TRAIN_BS}" \
            data.max_prompt_length=512 \
            data.max_response_length=256 \
            data.filter_overlong_prompts=True \
            data.truncation=error \
            actor_rollout_ref.model.path="${CURRENT_MODEL}" \
            actor_rollout_ref.actor.optim.lr="${LR}" \
            actor_rollout_ref.model.use_remove_padding=True \
            actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BS}" \
            actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
            actor_rollout_ref.actor.use_kl_loss=True \
            actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
            actor_rollout_ref.actor.kl_loss_type=low_var_kl \
            actor_rollout_ref.actor.entropy_coeff=0 \
            actor_rollout_ref.model.enable_gradient_checkpointing=True \
            actor_rollout_ref.actor.fsdp_config.param_offload=False \
            actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
            actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
            actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
            actor_rollout_ref.rollout.name=vllm \
            actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
            actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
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
            trainer.experiment_name="r${r}_phase1" \
            trainer.default_local_dir="${P1_CKPT}" \
            trainer.n_gpus_per_node="${P1_NGPUS}" \
            trainer.nnodes=1 \
            trainer.save_freq=1000 \
            trainer.test_freq=15 \
            trainer.val_before_train=False \
            trainer.total_epochs=1

        merge_latest_fsdp "${P1_CKPT}" "${ALIGNED_BASE}" "${P1_HF}"
    fi
    CURRENT_MODEL="${P1_HF}"
    if [[ "${EVAL_INTERMEDIATE}" == "1" ]]; then
        [[ -f "${RES_DIR}/round${r}_phase1_chebi100.json" ]] || eval_checkpoint "round${r}_phase1_chebi100" "${CURRENT_MODEL}" "${TEST_TSV}"
    fi

    # --- Phase 2: Joint Round-Trip Captioner + Replay GRPO ---
    P2_CKPT="${CKPT_DIR}/r${r}_phase2"
    P2_HF="${HF_DIR}/r${r}_phase2_hf"
    if [[ -f "${P2_HF}/model.safetensors.index.json" || -f "${P2_HF}/model.safetensors" ]]; then
        echo ">>> [Round ${r} | Phase 2] Resuming from existing merged HF checkpoint: ${P2_HF}"
    else
        rm -rf "${P2_CKPT}"

        if [[ "${RTMOL_REWARD_TYPE}" != "unidirectional" ]]; then
            start_gen_servers "${CURRENT_MODEL}" "${LOG_DIR}/gen_server_r${r}" "${P2_GEN_GPUS[@]}"
        else
            echo ">>> [Round ${r} | Phase 2] Unidirectional ablation ('without RT'): skipping frozen Generator server."
        fi

        export RTMOL_GEN_MODEL="generator"
        export RTMOL_GEN_PROMPT_MODE="${PROMPT_MODE}"
        export RTMOL_GEN_MAX_TOKENS="256"

        echo ">>> [Round ${r} | Phase 2] Joint Round-Trip Captioner + Replay GRPO (Train GPUs=${P2_CUDA_DEVS}, Frozen Gen GPUs=${P2_GEN_GPUS[*]})..."
        CUDA_VISIBLE_DEVICES="${P2_CUDA_DEVS}" "${PYTHON_BIN}" -m verl.trainer.main_ppo \
            hydra.output_subdir=null \
            algorithm.adv_estimator=grpo \
            data.train_files="${DATA_DIR}/phase2_round${r}.parquet" \
            data.val_files="${DATA_DIR}/molcap_dev_100.parquet" \
            data.train_batch_size="${TRAIN_BS}" \
            data.max_prompt_length=512 \
            data.max_response_length=256 \
            data.filter_overlong_prompts=True \
            data.truncation=error \
            actor_rollout_ref.model.path="${CURRENT_MODEL}" \
            actor_rollout_ref.actor.optim.lr="${LR}" \
            actor_rollout_ref.model.use_remove_padding=True \
            actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BS}" \
            actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
            actor_rollout_ref.actor.use_kl_loss=True \
            actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
            actor_rollout_ref.actor.kl_loss_type=low_var_kl \
            actor_rollout_ref.actor.entropy_coeff=0 \
            actor_rollout_ref.model.enable_gradient_checkpointing=True \
            actor_rollout_ref.actor.fsdp_config.param_offload="${P2_PARAM_OFFLOAD}" \
            actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
            actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
            actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
            actor_rollout_ref.rollout.name=vllm \
            actor_rollout_ref.rollout.gpu_memory_utilization="${P2_VLLM_MEM}" \
            actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
            actor_rollout_ref.rollout.enforce_eager=True \
            actor_rollout_ref.rollout.free_cache_engine=True \
            actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
            actor_rollout_ref.ref.fsdp_config.param_offload=True \
            algorithm.use_kl_in_reward=False \
            reward_model.reward_manager=batch \
            custom_reward_function.path="${RTMOL_SRC}/reward/rtmol_reward.py" \
            custom_reward_function.name=compute_scores \
            trainer.critic_warmup=0 \
            trainer.logger='[console]' \
            trainer.project_name=rtmol_v2 \
            trainer.experiment_name="r${r}_phase2" \
            trainer.default_local_dir="${P2_CKPT}" \
            trainer.n_gpus_per_node="${P2_NGPUS}" \
            trainer.nnodes=1 \
            trainer.save_freq=1000 \
            trainer.test_freq=20 \
            trainer.val_before_train=False \
            trainer.total_epochs=1

        cleanup_gen_server
        merge_latest_fsdp "${P2_CKPT}" "${ALIGNED_BASE}" "${P2_HF}"
    fi
    CURRENT_MODEL="${P2_HF}"
    if [[ "${EVAL_INTERMEDIATE}" == "1" || "${r}" == "${ROUNDS}" ]]; then
        [[ -f "${RES_DIR}/round${r}_phase2_chebi100.json" ]] || eval_checkpoint "round${r}_phase2_chebi100" "${CURRENT_MODEL}" "${TEST_TSV}"
    fi
done

# Final held-out ChEBI-val-500 evaluation
if [[ "${SKIP_VAL500}" != "1" ]]; then
    [[ -f "${RES_DIR}/final_val500.json" ]] || eval_checkpoint "final_val500" "${CURRENT_MODEL}" "${DATA_DIR}/chebi_val_500.tsv"
fi
echo -e "\n✅ RTMol v2 full multi-round training & evaluation complete! Results in ${RES_DIR}"
