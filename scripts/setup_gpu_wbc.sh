#!/usr/bin/env bash
# One-step setup for the Pixi CUDA environment used by model-derived GPU WBC.
#
# From a repository checkout:
#   pixi run setup-gpu-wbc
#
# The command creates the cuda environment, installs EmbodiK, selects a Torch
# wheel that can execute on this GPU, then installs a Warp-1.17-compatible
# Newton checkout (tag v1.6.1 by default). Newton is installed after any
# sm_120 Torch repair because that repair replaces the CUDA environment's
# Python packages.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

# Pin to the validated Newton 1.6.x line (Warp >=1.17,<1.18). Newton main
# already requires Warp >= 1.20 and breaks the cuda env's Warp pin.
newton_ref="${NEWTON_REF:-v1.6.1}"
newton_dir="${NEWTON_DIR:-${repo_root}/../newton}"
if [[ ! -f "${newton_dir}/pyproject.toml" ]]; then
  echo "Cloning Newton ${newton_ref} into ${newton_dir}"
  git clone --depth 1 --branch "${newton_ref}" https://github.com/newton-physics/newton.git "${newton_dir}"
else
  echo "Using existing Newton checkout at ${newton_dir}"
  if ! git -C "${newton_dir}" rev-parse --verify HEAD >/dev/null 2>&1; then
    echo "Newton checkout at ${newton_dir} is not a git repository." >&2
    echo "Remove it or set NEWTON_DIR to a checkout of ${newton_ref}." >&2
    exit 1
  fi
  current="$(git -C "${newton_dir}" describe --tags --exact-match 2>/dev/null || git -C "${newton_dir}" rev-parse --short HEAD)"
  echo "  current ref: ${current} (override with NEWTON_DIR / NEWTON_REF)"
  if [[ "${current}" != "${newton_ref}" ]]; then
    echo "Existing Newton checkout is ${current}, expected ${newton_ref}." >&2
    echo "Check out ${newton_ref}, point NEWTON_DIR at a matching tree, or set NEWTON_REF." >&2
    exit 1
  fi
fi

echo "Installing EmbodiK into the Pixi cuda environment"
pixi run -e cuda install

if ! cuda_check="$(pixi run -e cuda check-cuda 2>&1)"; then
  printf '%s\n' "${cuda_check}"
  if [[ "${cuda_check}" == *"setup-cuda-sm120"* ]]; then
    echo "Installing the sm_120 Torch wheel into the Pixi cuda environment"
    pixi run -e cuda setup-cuda-sm120
  else
    exit 1
  fi
else
  printf '%s\n' "${cuda_check}"
fi

echo "Installing Newton from ${newton_dir}"
pixi run -e cuda python -m pip install -e "${newton_dir}" --no-deps
pixi run -e cuda python -c "import newton, torch, warp, embodik; print(f'newton={getattr(newton, \"__version__\", \"?\")} warp={warp.config.version}')"
pixi run -e cuda check-cuda

echo "GPU WBC is ready. Run: pixi run -e cuda demo-parallel-tracking"
