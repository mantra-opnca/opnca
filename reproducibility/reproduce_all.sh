#!/usr/bin/env bash
# ==============================================================================
# opnca: Master End-to-End Reproducibility and Audit Script (Spec §14.8, Phase 10)
# ==============================================================================
# Verifies bit-for-bit and statistical reproducibility across:
# 1. Full Cargo workspace compilation and test suite (all crates + targets)
# 2. Backend and memory layout differential tests
# 3. Cryptographic SHA-256 fixture checksums and canonical execution plan hashes
# 4. Built-in analytical fixture validation (Layer 1) & PKNCA fixtures (Layer 3)
# 5. Deterministic assay-censoring simulation (Phase 8) & imputation assessment (Phase 9)
# 6. Comprehensive benchmark sweeps across all execution suites and memory layouts
# 7. Criterion benchmark suite verification
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${WORKSPACE_ROOT}"

echo "========================================================================"
echo " Starting Formal opnca Reproducibility & Audit Battery"
echo " Workspace: ${WORKSPACE_ROOT}"
echo " Date: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "========================================================================"

echo ""
echo "[Step 1/7] Compiling workspace in release mode..."
cargo build --workspace --release

echo ""
echo "[Step 2/7] Running all unit, analytical, and property test suites..."
cargo test --workspace

echo ""
echo "[Step 3/7] Running backend differential testing (Ndarray vs TimeMajor vs Blocked AoSoA vs Reference)..."
cargo test --test backend_differential

echo ""
echo "[Step 4/7] Generating and cryptographically auditing reproducibility bundle manifest..."
cargo run --bin opnca --release -- bundle --output reproducibility/bundle_manifest.json --verify

echo ""
echo "[Step 5/7] Executing analytical and PKNCA fixture validation..."
cargo run --bin opnca --release -- validate --fixtures validation/analytical

echo ""
echo "[Step 6/7] Running deterministic simulation assessments (Phase 8 Censoring & Phase 9 Imputation)..."
cargo run --bin opnca --release -- validate \
    --censoring-simulation --simulation-replicates 256 --simulation-seed 20260824 \
    --censoring-report validation/reports/censoring_assessment_rerun.json \
    --imputation-simulation --imputation-simulation-profiles 256 --imputation-simulation-replicates 32 \
    --imputation-report validation/reports/imputation_assessment_rerun.json

echo ""
echo "[Step 7/7] Generating comprehensive benchmark reports across suites and layouts..."
cargo run --bin opnca --release -- benchmark \
    --suite terminal,exposure,full_panel,layouts \
    --profiles 8,32,128,512 \
    --samples 12,24 \
    --iterations 10 \
    --report validation/reports/benchmark_report.json

echo ""
echo "========================================================================"
echo " ALL REPRODUCIBILITY AUDIT STEPS COMPLETED SUCCESSFULLY!"
echo " Manifest: reproducibility/bundle_manifest.json"
echo " Reports : validation/reports/"
echo "========================================================================"
