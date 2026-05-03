#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Parallel OSWorld evaluation on N local Docker containers.
# ============================================================

# ---- CONFIG -------------------------------------------------
NUM_PARALLEL="${NUM_PARALLEL:-4}"
DOCKER_IMAGE="${DOCKER_IMAGE:-webtop-kde:osworld}"
PROXY_CONFIG="${PROXY_CONFIG:-/home/hansin/projects/CUA/OSWorld/evaluation_examples/settings/proxy/dataimpulse.json}"
# To disable the proxy injection, export PROXY_CONFIG="" before running.

DOMAIN="${DOMAIN:-all}"
TEST_META="${TEST_META:-/home/hansin/projects/CUA/Agent-S/osworld_setup/s3/test_diverse10_no_thunderbird.json}"

MODEL_PROVIDER="${MODEL_PROVIDER:-vllm}"
MODEL="${MODEL:-cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit}"
MODEL_URL="${MODEL_URL:-http://100.115.234.7:8001/v1}"
MODEL_API_KEY="${MODEL_API_KEY:-dummy}"

GROUND_PROVIDER="${GROUND_PROVIDER:-vllm}"
GROUND_MODEL="${GROUND_MODEL:-ByteDance-Seed/UI-TARS-1.5-7B}"
GROUND_URL="${GROUND_URL:-http://100.115.234.7:8000/v1}"
GROUND_API_KEY="${GROUND_API_KEY:-dummy}"
GROUNDING_WIDTH="${GROUNDING_WIDTH:-1024}"
GROUNDING_HEIGHT="${GROUNDING_HEIGHT:-768}"

MAX_STEPS="${MAX_STEPS:-15}"
MAX_TRAJECTORY_LENGTH="${MAX_TRAJECTORY_LENGTH:-8}"
OBSERVATION_TYPE="${OBSERVATION_TYPE:-screenshot_a11y_tree}"
SCREEN_WIDTH="${SCREEN_WIDTH:-1024}"
SCREEN_HEIGHT="${SCREEN_HEIGHT:-768}"
# ---- END CONFIG ---------------------------------------------

OSWORLD_DIR="/home/hansin/projects/CUA/OSWorld"
AGENT_S_DIR="/home/hansin/projects/CUA/Agent-S"
RUNNER="${AGENT_S_DIR}/osworld_setup/s3/run_parallel_docker.py"

TS=$(date +%Y%m%d_%H%M%S)
PREFIX="${AGENT_S_DIR}/results/osworld_docker_${NUM_PARALLEL}p_${TS}"

echo "=========================================="
echo "  OSWorld Docker parallel run starting"
echo "  Parallel:  ${NUM_PARALLEL}"
echo "  Image:     ${DOCKER_IMAGE}"
echo "  Domain:    ${DOMAIN}"
echo "  Tasks:     ${TEST_META}"
echo "  Model:     ${MODEL}"
echo "  Prefix:    ${PREFIX}"
echo "=========================================="

EXTRA_ENV=("OSWORLD_DOCKER_IMAGE=${DOCKER_IMAGE}")
if [ -n "${PROXY_CONFIG}" ]; then
    EXTRA_ENV+=("PROXY_CONFIG_FILE=${PROXY_CONFIG}")
fi

env "${EXTRA_ENV[@]}" \
  PYTHONPATH="${OSWORLD_DIR}:${AGENT_S_DIR}" \
  "${OSWORLD_DIR}/.venv/bin/python" -u "${RUNNER}" \
    --num_parallel "${NUM_PARALLEL}" \
    --result_dir_prefix "${PREFIX}" \
    --test_all_meta_path "${TEST_META}" \
    --test_config_base_dir "${OSWORLD_DIR}/evaluation_examples" \
    --domain "${DOMAIN}" \
    --headless \
    --action_space pyautogui \
    --observation_type "${OBSERVATION_TYPE}" \
    --screen_width "${SCREEN_WIDTH}" \
    --screen_height "${SCREEN_HEIGHT}" \
    --max_steps "${MAX_STEPS}" \
    --max_trajectory_length "${MAX_TRAJECTORY_LENGTH}" \
    --model_provider "${MODEL_PROVIDER}" \
    --model "${MODEL}" \
    --model_url "${MODEL_URL}" \
    --model_api_key "${MODEL_API_KEY}" \
    --ground_provider "${GROUND_PROVIDER}" \
    --ground_url "${GROUND_URL}" \
    --ground_api_key "${GROUND_API_KEY}" \
    --ground_model "${GROUND_MODEL}" \
    --grounding_width "${GROUNDING_WIDTH}" \
    --grounding_height "${GROUNDING_HEIGHT}"

echo "RUN_FINISHED_PREFIX=${PREFIX}"
