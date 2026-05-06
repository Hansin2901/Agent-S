#!/usr/bin/env bash
set -euo pipefail

# Single-task ParallelOrchestrator + KVM run. Beam-search-style branch fan-out.
#
# Required env vars (export before running):
#   MODEL_URL, MODEL, GROUND_URL, GROUND_MODEL  (defaults from run_docker_webtop.sh)
#   TEST_META, DOMAIN
#   N_BRANCHES, DEPTH, MAX_STEPS

MODEL_URL="${MODEL_URL:-http://100.115.234.7:8001/v1}"
MODEL="${MODEL:-cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit}"
GROUND_URL="${GROUND_URL:-$MODEL_URL}"
GROUND_MODEL="${GROUND_MODEL:-$MODEL}"

TEST_META="${TEST_META:-/home/hansin/projects/CUA/Agent-S/osworld_setup/s3/test_single.json}"
DOMAIN="${DOMAIN:-multi_apps}"

N_BRANCHES="${N_BRANCHES:-2}"
DEPTH="${DEPTH:-2}"
MAX_STEPS="${MAX_STEPS:-4}"
MAX_TRAJ_LEN="${MAX_TRAJ_LEN:-8}"

KVM_BASE_QCOW2="${KVM_BASE_QCOW2:-/home/hansin/projects/CUA/OSWorld/vmware_vm_data/Ubuntu0.qcow2}"
KVM_OVERLAY_DIR="${KVM_OVERLAY_DIR:-/home/hansin/projects/CUA/OSWorld/kvm_vm_data/s3_parallel}"
KVM_SOURCE_TEMPLATE="${KVM_SOURCE_TEMPLATE:-Ubuntu0}"

TS=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="/home/hansin/projects/CUA/Agent-S/results/osworld_kvm_parallel_${TS}"
mkdir -p "$RESULT_DIR"
echo "RESULT_DIR=$RESULT_DIR"

cd /home/hansin/projects/CUA/Agent-S

exec sg libvirt -c "
PYTHONPATH=/home/hansin/projects/CUA/Agent-S:/home/hansin/projects/CUA/OSWorld \
/home/hansin/projects/CUA/OSWorld/.venv/bin/python -u \
  /home/hansin/projects/CUA/Agent-S/osworld_setup/s3_parallel/run_parallel_kvm.py \
  --n_branches '$N_BRANCHES' \
  --depth '$DEPTH' \
  --max_steps '$MAX_STEPS' \
  --max_trajectory_length '$MAX_TRAJ_LEN' \
  --test_all_meta_path '$TEST_META' \
  --test_config_base_dir /home/hansin/projects/CUA/OSWorld/evaluation_examples \
  --domain '$DOMAIN' \
  --kvm_base_qcow2 '$KVM_BASE_QCOW2' \
  --kvm_overlay_dir '$KVM_OVERLAY_DIR' \
  --kvm_libvirt_uri qemu:///system \
  --kvm_source_template_domain '$KVM_SOURCE_TEMPLATE' \
  --screen_width 1920 \
  --screen_height 1080 \
  --require_a11y_tree \
  --result_dir '$RESULT_DIR' \
  --model_provider vllm \
  --model '$MODEL' \
  --model_url '$MODEL_URL' \
  --model_api_key dummy \
  --ground_provider vllm \
  --ground_url '$GROUND_URL' \
  --ground_api_key dummy \
  --ground_model '$GROUND_MODEL' \
  --grounding_width 1920 \
  --grounding_height 1080
"
