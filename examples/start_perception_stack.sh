#!/usr/bin/env bash
# Launch the optional RGB-only shared perception stack (SAM 3.1 + DA3-GIANT + GraspGenX)
# used natively by RPent, ENPIRE, ASPIRE, RoboRSI, and SEEK.
#
# All perception outputs are computed strictly from permitted RGB camera streams and
# their inference latency is counted inside episode wall-clock time.

set -euo pipefail

GPU_ID="${RUA_PERCEPTION_GPU:-0}"
PERC_PYTHON="${RUA_PERCEPTION_PYTHON:-python3}"
MODELS_ROOT="${RUA_MODELS_ROOT:-./models}"

SAM3_PORT="${RUA_SAM3_PORT:-18114}"
DA3_PORT="${RUA_DA3_PORT:-18115}"
GRASP_PORT="${RUA_GRASP_PORT:-18116}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PERC_DIR="${SCRIPT_DIR}/../rua_arena/perception"

echo "[RUA-Arena] Starting RGB-only perception stack on GPU ${GPU_ID}..."
echo "  DA3-GIANT   -> http://127.0.0.1:${DA3_PORT}"
echo "  GraspGenX   -> http://127.0.0.1:${GRASP_PORT}"
echo "  SAM 3.1 API -> http://127.0.0.1:${SAM3_PORT}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PERC_PYTHON}" "${PERC_DIR}/da3_depth_server.py" \
  --port "${DA3_PORT}" \
  --ckpt "${RUA_DA3_CKPT:-${MODELS_ROOT}/DA3-GIANT}" &
PID_DA3=$!

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PERC_PYTHON}" "${PERC_DIR}/graspgenx_server.py" \
  --port "${GRASP_PORT}" \
  --ckpt-dir "${RUA_GRASPGENX_CKPT:-${MODELS_ROOT}/GraspGenXModel}" \
  --gripper-cfg-dir "${RUA_GRIPPER_CFG_DIR:-${MODELS_ROOT}/GraspGenXModel/gripper_models}" &
PID_GRASP=$!

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PERC_PYTHON}" "${PERC_DIR}/perception_stack_server.py" \
  --port "${SAM3_PORT}" \
  --sam3-ckpt "${RUA_SAM3_CKPT:-${MODELS_ROOT}/sam3.1/sam3.1_multiplex.pt}" \
  --da3-url "http://127.0.0.1:${DA3_PORT}" \
  --grasp-url "http://127.0.0.1:${GRASP_PORT}" &
PID_SAM=$!

trap 'echo "[RUA-Arena] Stopping perception stack..."; kill "${PID_SAM}" "${PID_GRASP}" "${PID_DA3}" 2>/dev/null || true' EXIT INT TERM
wait
