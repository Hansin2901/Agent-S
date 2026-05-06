#!/usr/bin/env bash
set -euo pipefail

# Single-task OSWorld evaluation against the local KVM provider.
# Uses the Ubuntu1 domain provisioned by KVMVMManager during provider
# verification. Modeled on run_docker_webtop.sh.
#
# Required env vars (export before running):
#   MODEL_URL       vllm endpoint for the agent model      (default: http://100.115.234.7:8001/v1)
#   MODEL           agent model name                       (default: cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit)
#   GROUND_URL      vllm endpoint for the grounding model  (default: same as MODEL_URL)
#   GROUND_MODEL    grounding model name                   (default: same as MODEL)
#   TEST_META       path to task meta JSON                 (default: test_single.json)
#   DOMAIN          OSWorld domain                         (default: multi_apps, matches test_single.json)
#   MAX_STEPS       max steps                              (default: 10)
#   PATH_TO_VM      libvirt domain XML path                (default: kvm_vm_data/Ubuntu1/Ubuntu1.xml)

MODEL_URL="${MODEL_URL:-http://100.115.234.7:8001/v1}"
MODEL="${MODEL:-cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit}"
GROUND_URL="${GROUND_URL:-$MODEL_URL}"
GROUND_MODEL="${GROUND_MODEL:-$MODEL}"

TEST_META="${TEST_META:-/home/hansin/projects/CUA/Agent-S/osworld_setup/s3/test_single.json}"
DOMAIN="${DOMAIN:-multi_apps}"
MAX_STEPS="${MAX_STEPS:-10}"
MAX_TRAJ_LEN="${MAX_TRAJ_LEN:-8}"
PATH_TO_VM="${PATH_TO_VM:-/home/hansin/projects/CUA/OSWorld/kvm_vm_data/Ubuntu1/Ubuntu1.xml}"

TS=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="/home/hansin/projects/CUA/Agent-S/results/osworld_kvm_single_${TS}"
mkdir -p "$RESULT_DIR"
echo "RESULT_DIR=$RESULT_DIR"

cd /home/hansin/projects/CUA/Agent-S

# `sg libvirt -c` so the runner has libvirt-group access for virsh.
exec sg libvirt -c "
PYTHONPATH=/home/hansin/projects/CUA/Agent-S:/home/hansin/projects/CUA/Agent-S/osworld_setup/s3:/home/hansin/projects/CUA/OSWorld \
KVM_LIBVIRT_URI=qemu:///system \
/home/hansin/projects/CUA/OSWorld/.venv/bin/python -u \
  /home/hansin/projects/CUA/Agent-S/osworld_setup/s3/run_local.py \
  --provider_name kvm \
  --path_to_vm '$PATH_TO_VM' \
  --headless \
  --action_space pyautogui \
  --observation_type screenshot_a11y_tree \
  --screen_width 1920 \
  --screen_height 1080 \
  --max_steps '$MAX_STEPS' \
  --max_trajectory_length '$MAX_TRAJ_LEN' \
  --domain '$DOMAIN' \
  --test_all_meta_path '$TEST_META' \
  --test_config_base_dir /home/hansin/projects/CUA/OSWorld/evaluation_examples \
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

echo "RUN_FINISHED_DIR=$RESULT_DIR"
