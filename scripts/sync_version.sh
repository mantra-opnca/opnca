#!/usr/bin/env bash
# ==============================================================================
# opnca: Synchronize Workspace Version from VERSION file
# ==============================================================================
# Ensures that [workspace.package].version in Cargo.toml and Cargo.lock match
# the single source of truth in VERSION.
#
# Usage:
#   ./scripts/sync_version.sh          # Synchronize Cargo.toml & Cargo.lock to VERSION
#   ./scripts/sync_version.sh --check  # Verify Cargo.toml matches VERSION (for CI)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"

if [ ! -f "VERSION" ]; then
    echo "::error::VERSION file not found in ${WORKSPACE_ROOT}" >&2
    exit 1
fi

if [ ! -f "Cargo.toml" ]; then
    echo "::error::Cargo.toml not found in ${WORKSPACE_ROOT}" >&2
    exit 1
fi

TARGET_VERSION="$(tr -d '[:space:]' < VERSION)"

if [ -z "${TARGET_VERSION}" ]; then
    echo "::error::VERSION file is empty!" >&2
    exit 1
fi

# Detect python executable (python3 on unix, python or python3 on windows)
if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "::error::Neither python3 nor python found on PATH" >&2
    exit 1
fi

# Extract current workspace.package.version from Cargo.toml using relative path
CURRENT_VERSION="$("${PYTHON_BIN}" -c "
import re, sys
with open('Cargo.toml', 'r', encoding='utf-8') as f:
    content = f.read()
m = re.search(r'(?m)^\[workspace\.package\][\s\S]*?^\s*version\s*=\s*\"([^\"]+)\"', content)
if m:
    print(m.group(1))
else:
    sys.stderr.write('Could not find [workspace.package] version in Cargo.toml\n')
    sys.exit(1)
")"

if [ "$#" -gt 0 ] && [ "$1" = "--check" ]; then
    if [ "${CURRENT_VERSION}" != "${TARGET_VERSION}" ]; then
        echo "::error::Version mismatch: Cargo.toml has '${CURRENT_VERSION}', but VERSION has '${TARGET_VERSION}'. Run ./scripts/sync_version.sh to synchronize." >&2
        exit 1
    fi
    echo "Version consistency check passed: ${TARGET_VERSION}"
    exit 0
fi

if [ "${CURRENT_VERSION}" = "${TARGET_VERSION}" ]; then
    echo "Cargo.toml workspace version already matches VERSION (${TARGET_VERSION})."
else
    echo "Updating Cargo.toml workspace.package.version from '${CURRENT_VERSION}' to '${TARGET_VERSION}'..."
    "${PYTHON_BIN}" -c "
import re
path = 'Cargo.toml'
with open(path, 'r', encoding='utf-8') as f:
    content = f.read()
new_content = re.sub(
    r'(?m)^(\[workspace\.package\][\s\S]*?^\s*version\s*=\s*)\"[^\"]+\"',
    rf'\g<1>\"${TARGET_VERSION}\"',
    content,
    count=1
)
with open(path, 'w', encoding='utf-8') as f:
    f.write(new_content)
"
    echo "Updated Cargo.toml successfully."
fi

# Update Cargo.lock if cargo is installed
if command -v cargo >/dev/null 2>&1; then
    echo "Updating Cargo.lock..."
    cargo check --workspace --quiet
    echo "Cargo.lock updated."
fi

echo "Workspace successfully synchronized to version ${TARGET_VERSION}."
