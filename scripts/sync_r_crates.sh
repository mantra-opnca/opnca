#!/usr/bin/env bash
# ==============================================================================
# opnca: Synchronize Core Rust Crates into R Bindings (bindings/r)
# ==============================================================================
# Keeps bindings/r/src/rust/crates self-contained so opnca-r can build
# standalone, in GitHub Actions CI, and for CRAN source tarballs.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
R_CRATES_DIR="${WORKSPACE_ROOT}/bindings/r/src/rust/crates"

echo "Syncing crates from ${WORKSPACE_ROOT}/crates to ${R_CRATES_DIR}..."

mkdir -p "${R_CRATES_DIR}"

CRATES=(
    "opnca-types"
    "opnca-policy"
    "opnca-backend-api"
    "opnca-backend-ndarray"
    "opnca-reference-engine"
    "opnca-tensor-engine"
    "opnca-metric-graph"
    "opnca-likelihood"
    "opnca-validation"
    "opnca-io"
    "opnca-ml"
)

for crate in "${CRATES[@]}"; do
    src="${WORKSPACE_ROOT}/crates/${crate}"
    dst="${R_CRATES_DIR}/${crate}"
    if [ -d "${src}" ]; then
        echo "  -> Syncing ${crate}..."
        mkdir -p "${dst}"
        rsync -av --delete \
            --exclude "target" \
            --exclude "*.lock" \
            --exclude ".DS_Store" \
            "${src}/" "${dst}/"
    else
        echo "  [WARN] Source crate ${src} does not exist!"
    fi
done

echo "Crate sync complete!"
