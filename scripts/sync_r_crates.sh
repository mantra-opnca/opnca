#!/usr/bin/env bash
# ==============================================================================
# opnca: Synchronize Core Rust Crates into R Bindings (bindings/r)
# ==============================================================================
# Keeps bindings/r/src/rust/crates self-contained so opnca-r can build
# standalone, in GitHub Actions CI, and for CRAN source tarballs.
#
# Also records the sync in bindings/r/src/rust/UPSTREAM (version + commit) and
# aligns the vendored Cargo manifests/lockfile to it with opnca-r's
# .github/scripts/check-crate-versions.sh --fix, which CI and the pre-commit hook
# enforce. Run from a clean, committed tree so the recorded commit is the one the
# crates actually came from.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
R_CRATES_DIR="${WORKSPACE_ROOT}/bindings/r/src/rust/crates"

echo "Syncing crates from ${WORKSPACE_ROOT}/crates to ${R_CRATES_DIR}..."

R_RUST_DIR="${WORKSPACE_ROOT}/bindings/r/src/rust"

if [ -n "$(git -C "${WORKSPACE_ROOT}" status --porcelain -- crates VERSION)" ]; then
    echo "[WARN] crates/ or VERSION have uncommitted changes; UPSTREAM's commit= will not describe the synced source." >&2
fi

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
            --exclude "/tests/version_consistency.rs" \
            "${src}/" "${dst}/"
    else
        echo "  [WARN] Source crate ${src} does not exist!"
    fi
done

# --exclude "/tests/version_consistency.rs" above: upstream's version test reads the
# monorepo-root VERSION and cannot build in the vendored tree, and opnca-r keeps its own
# replacement in opnca-io/tests, which the exclude also protects from --delete.

VERSION_NOW="$(tr -d '[:space:]' < "${WORKSPACE_ROOT}/VERSION")"
COMMIT_NOW="$(git -C "${WORKSPACE_ROOT}" rev-parse --short HEAD)"
cat > "${R_RUST_DIR}/UPSTREAM" <<UPSTREAM_EOF
# Upstream opnca (mantra-opnca/opnca) release that the vendored crates in this
# directory were synced from. Update on every re-sync, then run
#   .github/scripts/check-crate-versions.sh --fix
# so the Cargo manifests and Cargo.lock follow. (Not the R package version.)
version=${VERSION_NOW}
commit=${COMMIT_NOW}
UPSTREAM_EOF
echo "Recorded UPSTREAM: version=${VERSION_NOW} commit=${COMMIT_NOW}"

FIXER="${WORKSPACE_ROOT}/bindings/r/.github/scripts/check-crate-versions.sh"
if [ -f "${FIXER}" ]; then
    bash "${FIXER}" --fix || true
    bash "${FIXER}"
else
    echo "[WARN] ${FIXER} not found; align the vendored Cargo manifests/lock to ${VERSION_NOW} by hand." >&2
fi

echo "Crate sync complete!"
echo "If bindings/r/src/rust/Cargo.lock changed, run 'Rscript tools/vendor-authors.R' in bindings/r"
echo "and commit inst/AUTHORS: opnca-r's release build fails while it lists other crates."
