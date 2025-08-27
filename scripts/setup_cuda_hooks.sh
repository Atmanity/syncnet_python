#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<EOF
Usage:
  # Install (with current env active)
  $0 [--cuda-home <path>] [--name <label>]

  # Uninstall
  $0 --uninstall [--name <label>]

Options:
  --cuda-home <path>  Set CUDA_HOME on activate (default: \$CONDA_PREFIX)
  --name <label>      File label to allow multiple hook sets (default: cuda)
  --uninstall         Remove the installed hooks

Notes:
  - Run this with the target conda environment ACTIVATED.
  - Hooks will be created at:
      \$CONDA_PREFIX/etc/conda/activate.d/<order>-<name>.sh
      \$CONDA_PREFIX/etc/conda/deactivate.d/<order>-<name>.sh
EOF
}

# ---- parse args ----
CUDA_HOME_VAL="${CONDA_PREFIX:-}"
HOOK_NAME="cuda"
ACTION="install"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda-home) CUDA_HOME_VAL="$2"; shift 2 ;;
    --name)      HOOK_NAME="$2"; shift 2 ;;
    --uninstall) ACTION="uninstall"; shift ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

# ---- prechecks ----
if [[ -z "${CONDA_PREFIX-}" ]]; then
  echo "Error: CONDA_PREFIX is not set. Activate a conda environment first." >&2
  exit 1
fi

ACT_DIR="$CONDA_PREFIX/etc/conda/activate.d"
DEACT_DIR="$CONDA_PREFIX/etc/conda/deactivate.d"
mkdir -p "$ACT_DIR" "$DEACT_DIR"

ACT_FILE="$ACT_DIR/10-$HOOK_NAME.sh"
DEACT_FILE="$DEACT_DIR/10-$HOOK_NAME.sh"

if [[ "$ACTION" == "uninstall" ]]; then
  rm -f "$ACT_FILE" "$DEACT_FILE"
  echo "Removed: $ACT_FILE"
  echo "Removed: $DEACT_FILE"
  exit 0
fi

# Default CUDA_HOME to this env if not provided
if [[ -z "$CUDA_HOME_VAL" ]]; then
  CUDA_HOME_VAL="$CONDA_PREFIX"
fi

# ---- write activate hook ----
cat > "$ACT_FILE" <<'EOF'
# --- BEGIN AUTO-GENERATED: DO NOT EDIT ---
# This script is run by conda on 'activate' of the current environment.
# It prepends env-specific CUDA headers/libs and saves old values.

# helper to prepend a value to a PATH-like var if not already present
prepend_unique () {
  # usage: prepend_unique VAR VALUE
  eval current="\${$1}"
  case ":$current:" in
    *":$2:"*) ;;  # already present
    *) export $1="$2${current+:$current}";;
  esac
}
# --- END AUTO-GENERATED ---
EOF

# append dynamic values
cat >> "$ACT_FILE" <<EOF
# Save previous values (so we can restore on deactivate)
export _OLD_PATH="\$PATH"
export _OLD_LD_LIBRARY_PATH="\$LD_LIBRARY_PATH"
export _OLD_CPLUS_INCLUDE_PATH="\$CPLUS_INCLUDE_PATH"
export _OLD_LIBRARY_PATH="\$LIBRARY_PATH"
export _OLD_CUDA_HOME="\${CUDA_HOME-}"

# Set CUDA_HOME for this env
export CUDA_HOME="$CUDA_HOME_VAL"

# Prepend this env’s bin/lib/include (idempotent)
prepend_unique PATH               "\$CONDA_PREFIX/bin"
prepend_unique LD_LIBRARY_PATH    "\$CONDA_PREFIX/lib"
prepend_unique LIBRARY_PATH       "\$CONDA_PREFIX/lib"
prepend_unique CPLUS_INCLUDE_PATH "\$CONDA_PREFIX/targets/x86_64-linux/include"
EOF

chmod +x "$ACT_FILE"

# ---- write deactivate hook ----
cat > "$DEACT_FILE" <<'EOF'
# --- BEGIN AUTO-GENERATED: DO NOT EDIT ---
# This script is run by conda on 'deactivate' of the current environment.
# It restores PATH-like variables saved by the activate hook.

export PATH="$_OLD_PATH";                       unset _OLD_PATH
export LD_LIBRARY_PATH="$_OLD_LD_LIBRARY_PATH"; unset _OLD_LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH="$_OLD_CPLUS_INCLUDE_PATH"; unset _OLD_CPLUS_INCLUDE_PATH
export LIBRARY_PATH="$_OLD_LIBRARY_PATH";       unset _OLD_LIBRARY_PATH

if [ -n "${_OLD_CUDA_HOME+x}" ]; then
  export CUDA_HOME="$_OLD_CUDA_HOME"
else
  unset CUDA_HOME
fi
unset _OLD_CUDA_HOME
# --- END AUTO-GENERATED ---
EOF

chmod +x "$DEACT_FILE"

echo "Installed:"
echo "  activate hook  -> $ACT_FILE"
echo "  deactivate hook-> $DEACT_FILE"
echo "CUDA_HOME will be set to: $CUDA_HOME_VAL"
echo "Done."
