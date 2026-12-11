#!/bin/bash
# Create the shims and the CIME machine definition for the GB300 node, under $WORK.
#
#   $PYSHIM/python3, python   -> system Python 3.12 (CIME needs >= 3.9; the default python is 3.6)
#   $PYSHIM/mpiexec_nodash    -> $DEPS/bin/mpiexec without the "--" separator Omega's scripts pass
#   $PYSHIM/cmake_nold        -> cmake 4.4.3 with LD_LIBRARY_PATH unset
#   $CIME_USER/config_machines.xml, gb300_gnugpu.cmake   (machine "gb300", compiler "gnugpu")
#
# CIME only looks for user machine files in ~/.cime. This script links ~/.cime to $CIME_USER if
# ~/.cime does not exist, and refuses to touch an existing ~/.cime (it tells you what to do).
# Run on the GPU node: the python3.12 path is resolved there, not on the login node.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"

mkdir -p "$PYSHIM" "$CIME_USER"

py=$(command -v python3.12 || true)
[ -n "$py" ] || { echo "03_setup_machine: python3.12 not found on this node" >&2; exit 1; }
ln -sf "$py" "$PYSHIM/python3"; ln -sf "$py" "$PYSHIM/python"

sed "s#@DEPS@#$DEPS#g" "$REPO_ROOT/shim/mpiexec_nodash.in" > "$PYSHIM/mpiexec_nodash"
cp "$REPO_ROOT/shim/cmake_nold" "$PYSHIM/cmake_nold"
chmod +x "$PYSHIM/mpiexec_nodash" "$PYSHIM/cmake_nold"

sed -e "s#@WORK@#$WORK#g" -e "s#@DEPS@#$DEPS#g" -e "s#@PYSHIM@#$PYSHIM#g" -e "s#@USER@#${USER}#g" \
    "$REPO_ROOT/machines/config_machines.xml.in" > "$CIME_USER/config_machines.xml"
cp "$REPO_ROOT/machines/gb300_gnugpu.cmake" "$CIME_USER/gb300_gnugpu.cmake"

if [ -L "$HOME/.cime" ] && [ "$(readlink "$HOME/.cime")" = "$CIME_USER" ]; then
  echo "~/.cime already points to $CIME_USER"
elif [ ! -e "$HOME/.cime" ]; then
  ln -s "$CIME_USER" "$HOME/.cime"; echo "linked ~/.cime -> $CIME_USER"
else
  echo "~/.cime exists and is not this setup. Merge $CIME_USER/config_machines.xml into it, or" >&2
  echo "move it aside and re-run. (Not modified.)" >&2
  exit 1
fi
"$PYSHIM/python3" --version
