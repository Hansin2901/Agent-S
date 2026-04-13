#!/usr/bin/env bash
set -euo pipefail

cd /home/hansin/projects/CUA/Agent-S

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "GEMINI_API_KEY is not set in this shell"
  echo "Export it first, then rerun this script."
  exit 1
fi

echo "GEMINI_API_KEY ready"

running=$(vmrun -T ws list | tail -n +2 || true)
if [[ -n "$running" ]]; then
  echo "Stopping running VMs before launch"
  while IFS= read -r vmx; do
    [[ -z "$vmx" ]] && continue
    vmrun -T ws stop "$vmx" hard || true
  done <<< "$running"
fi

echo "VM state before launch:"
vmrun -T ws list

TS=$(date +%Y%m%d_%H%M%S)
PREFIX="/home/hansin/projects/CUA/Agent-S/results_no_browser_10vm_3tasks_${TS}"
echo "RESULT_PREFIX=$PREFIX"

GEMINI_ENDPOINT_URL="https://generativelanguage.googleapis.com/v1beta/openai/" \
PYTHONPATH=/home/hansin/projects/CUA/Agent-S:/home/hansin/projects/CUA/OSWorld \
/home/hansin/projects/CUA/OSWorld/.venv/bin/python osworld_setup/s3/run_parallel.py \
  --vm_paths /mnt/vms/Ubuntu0/Ubuntu0.vmx,/mnt/vms/Ubuntu1/Ubuntu1.vmx,/mnt/vms/Ubuntu2/Ubuntu2.vmx,/mnt/vms/Ubuntu3/Ubuntu3.vmx,/mnt/vms/Ubuntu4/Ubuntu4.vmx,/mnt/vms/Ubuntu5/Ubuntu5.vmx,/mnt/vms/Ubuntu6/Ubuntu6.vmx,/mnt/vms/Ubuntu7/Ubuntu7.vmx,/mnt/vms/Ubuntu8/Ubuntu8.vmx,/mnt/vms/Ubuntu9/Ubuntu9.vmx \
  --result_dir_prefix "$PREFIX" \
  --test_all_meta_path /home/hansin/projects/CUA/Agent-S/osworld_setup/s3/test_three_no_browser.json \
  --test_config_base_dir /home/hansin/projects/CUA/OSWorld/evaluation_examples \
  --headless \
  --max_steps 2 \
  --max_trajectory_length 3 \
  --model gemini-3.1-pro-preview \
  --model_provider gemini \
  --model_url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --model_api_key "$GEMINI_API_KEY" \
  --ground_provider gemini \
  --ground_url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --ground_api_key "$GEMINI_API_KEY" \
  --ground_model gemini-3-flash-preview \
  --grounding_width 1920 \
  --grounding_height 1080 \
  --enable_memory_profiling \
  --memory_sample_interval_sec 5.0

echo "RUN_FINISHED_PREFIX=$PREFIX"
