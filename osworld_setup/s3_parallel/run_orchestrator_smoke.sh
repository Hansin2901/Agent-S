#!/usr/bin/env bash
# End-to-end smoke for ParallelOrchestrator + KVMVMInterface.
#
# Adopts the running Ubuntu0 domain as round-0 source (Ubuntu0 stays
# alive after the test). Runs a tiny `n_branches=2, depth=2, max_steps=4`
# rollout against a simple OS-domain task. Validates the full
# spawn -> clone -> step -> get_observation -> shutdown loop.
#
# Run as root (libvirt + bridge ops, same as smoke_kvm_image_manager.py):
#   sudo -E ./osworld_setup/s3_parallel/run_orchestrator_smoke.sh
#
# Env knobs (defaults below):
#   SOURCE_DOMAIN  libvirt domain to adopt as round-0 source (Ubuntu0)
#   OVERLAY_DIR    overlay+memdump dir              (/mnt/kvm_spike_mem)
#   MODEL_URL/MODEL/GROUND_*  same env as run_osworld.sh
#   N_BRANCHES     fan-out width per round           (2)
#   DEPTH          steps per round                   (2)
#   MAX_STEPS      total step budget                 (4)
#   TEST_META      meta JSON                          (test_diverse10_no_thunderbird.json)
#   DOMAIN         meta-key to pick first task from   (os)

set -euo pipefail

SOURCE_DOMAIN="${SOURCE_DOMAIN:-Ubuntu0}"
OVERLAY_DIR="${OVERLAY_DIR:-/mnt/kvm_spike_mem}"

# Defaults to OpenAI for both worker and grounding (uses OPENAI_API_KEY
# from env). Override MODEL_PROVIDER/GROUND_PROVIDER + URLs to swap to a
# local vllm or anthropic etc.
MODEL_PROVIDER="${MODEL_PROVIDER:-openai}"
MODEL="${MODEL:-gpt-5-mini}"
MODEL_URL="${MODEL_URL:-}"

# No real visual grounder available — using the same OpenAI vision model
# for grounding too. Quality is poor compared to UI-TARS but adequate
# for end-to-end loop validation.
GROUND_PROVIDER="${GROUND_PROVIDER:-openai}"
GROUND_MODEL="${GROUND_MODEL:-gpt-5-mini}"
GROUND_URL="${GROUND_URL:-}"

# DO NOT pass the API key via argv — Linux exposes argv globally via
# /proc/<pid>/cmdline, so a key on the command line ends up in `ps -ef`.
# The OpenAI engine reads OPENAI_API_KEY from env when the CLI api-key is
# empty. We just propagate the env var through sudo and pass empty
# strings for the CLI args.
MODEL_API_KEY=""
GROUND_API_KEY=""

GROUNDING_WIDTH="${GROUNDING_WIDTH:-1024}"
GROUNDING_HEIGHT="${GROUNDING_HEIGHT:-768}"
SCREEN_WIDTH="${SCREEN_WIDTH:-1024}"
SCREEN_HEIGHT="${SCREEN_HEIGHT:-768}"

# Fail fast if MODEL_PROVIDER=openai but OPENAI_API_KEY isn't in env.
# `sudo -E` alone often strips OPENAI_API_KEY (sudoers env_keep doesn't
# whitelist it on most distros) — easiest fix is to pass it explicitly:
#   sudo OPENAI_API_KEY="$OPENAI_API_KEY" -E ./run_orchestrator_smoke.sh
if [[ "$MODEL_PROVIDER" == "openai" && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: MODEL_PROVIDER=openai but OPENAI_API_KEY is empty in env." >&2
  echo "       Re-run as:" >&2
  echo "         sudo OPENAI_API_KEY=\"\$OPENAI_API_KEY\" -E $0" >&2
  exit 2
fi

N_BRANCHES="${N_BRANCHES:-2}"
DEPTH="${DEPTH:-1}"
MAX_STEPS="${MAX_STEPS:-10}"

# gpt-5 family rejects custom temperature (only default=1 allowed).
# Defaulting to 1 keeps both gpt-5 and gpt-4 happy.
MODEL_TEMPERATURE="${MODEL_TEMPERATURE:-1}"

AGENT_S_DIR="/home/hansin/projects/CUA/Agent-S"
OSWORLD_DIR="/home/hansin/projects/CUA/OSWorld"
TEST_META="${TEST_META:-${AGENT_S_DIR}/osworld_setup/s3/test_one_no_browser.json}"
DOMAIN_KEY="${DOMAIN:-os}"
TEST_BASE_DIR="${OSWORLD_DIR}/evaluation_examples"

TS=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="${AGENT_S_DIR}/results/orchestrator_smoke_${TS}"
mkdir -p "$RESULT_DIR"
echo "RESULT_DIR=$RESULT_DIR"

RUN_LOG="${RESULT_DIR}/run.log"
echo "RUN_LOG=$RUN_LOG"

PYTHONPATH="${OSWORLD_DIR}:${AGENT_S_DIR}" \
KVM_LIBVIRT_URI=qemu:///system \
"${OSWORLD_DIR}/.venv/bin/python" -u \
  "${AGENT_S_DIR}/osworld_setup/s3_parallel/run_parallel_kvm.py" \
  --n_branches "$N_BRANCHES" \
  --depth "$DEPTH" \
  --max_steps "$MAX_STEPS" \
  --max_trajectory_length 8 \
  --test_all_meta_path "$TEST_META" \
  --test_config_base_dir "$TEST_BASE_DIR" \
  --domain "$DOMAIN_KEY" \
  --kvm_overlay_dir "$OVERLAY_DIR" \
  --kvm_libvirt_uri qemu:///system \
  --kvm_source_template_domain "$SOURCE_DOMAIN" \
  --adopt_existing_source "$SOURCE_DOMAIN" \
  --screen_width "$SCREEN_WIDTH" \
  --screen_height "$SCREEN_HEIGHT" \
  --model_provider "$MODEL_PROVIDER" \
  --model "$MODEL" \
  --model_url "$MODEL_URL" \
  --model_api_key "$MODEL_API_KEY" \
  --model_temperature "$MODEL_TEMPERATURE" \
  --ground_provider "$GROUND_PROVIDER" \
  --ground_url "$GROUND_URL" \
  --ground_api_key "$GROUND_API_KEY" \
  --ground_model "$GROUND_MODEL" \
  --grounding_width "$GROUNDING_WIDTH" \
  --grounding_height "$GROUNDING_HEIGHT" \
  --result_dir "$RESULT_DIR" \
  --enable_memory_profiling \
  --memory_sample_interval_sec 5 \
  2>&1 | tee "$RUN_LOG"

echo "RUN_FINISHED_DIR=$RESULT_DIR"
