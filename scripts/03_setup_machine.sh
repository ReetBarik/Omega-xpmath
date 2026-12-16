#!/bin/bash
# Create the shims and the CIME machine definition(s) under $WORK.
#
#   $PYSHIM/python3, python   -> system Python 3.12 (CIME needs >= 3.9; the default python is 3.6)
#   $PYSHIM/mpiexec_nodash    -> $DEPS/bin/mpiexec without the "--" separator Omega's scripts pass
#   $PYSHIM/cmake_nold        -> cmake from CMAKE_BIN (or machine default) with LD_LIBRARY_PATH unset
#   $CIME_USER/config_machines.xml, gb300_gnugpu.cmake, gb200_gnugpu.cmake
#
# CIME only looks for user machine files in ~/.cime. This script links ~/.cime to $CIME_USER if
# ~/.cime does not exist. If ~/.cime is a symlink to another work tree, it is retargeted to
# $CIME_USER (the generated XML keeps both gb300 and gb200). An existing non-symlink ~/.cime is
# left alone and the script exits with instructions.
# Run on the GPU node: the python3.12 path is resolved there, not on the login node.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
source_gpu_env

mkdir -p "$PYSHIM" "$CIME_USER"

py=$(command -v python3.12 || true)
[ -n "$py" ] || { echo "03_setup_machine: python3.12 not found on this node" >&2; exit 1; }
ln -sf "$py" "$PYSHIM/python3"; ln -sf "$py" "$PYSHIM/python"

sed "s#@DEPS@#$DEPS#g" "$REPO_ROOT/shim/mpiexec_nodash.in" > "$PYSHIM/mpiexec_nodash"
cmake_bin="${CMAKE_BIN:-/soft/buildtools/cmake/4.4.3/bin}/cmake"
cat > "$PYSHIM/cmake_nold" <<EOF
#!/bin/bash
# cmake needs the system libstdc++; the gcc module's LD_LIBRARY_PATH breaks it
exec env -u LD_LIBRARY_PATH $cmake_bin "\$@"
EOF
chmod +x "$PYSHIM/mpiexec_nodash" "$PYSHIM/cmake_nold"

sed -e "s#@WORK@#$WORK#g" -e "s#@DEPS@#$DEPS#g" -e "s#@PYSHIM@#$PYSHIM#g" -e "s#@USER@#${USER}#g" \
    "$REPO_ROOT/machines/config_machines.xml.in" > "$CIME_USER/config_machines.xml"
cp "$REPO_ROOT/machines/gb300_gnugpu.cmake" "$CIME_USER/gb300_gnugpu.cmake"
cp "$REPO_ROOT/machines/gb200_gnugpu.cmake" "$CIME_USER/gb200_gnugpu.cmake"

if [ -L "$HOME/.cime" ] && [ "$(readlink "$HOME/.cime")" = "$CIME_USER" ]; then
  echo "~/.cime already points to $CIME_USER"
elif [ ! -e "$HOME/.cime" ]; then
  ln -s "$CIME_USER" "$HOME/.cime"; echo "linked ~/.cime -> $CIME_USER"
elif [ -L "$HOME/.cime" ]; then
  old=$(readlink "$HOME/.cime")
  ln -sfn "$CIME_USER" "$HOME/.cime"
  echo "retargeted ~/.cime: $old -> $CIME_USER (XML includes gb300 and gb200)"
else
  echo "~/.cime exists and is not a symlink to a work-tree cime_user. Merge $CIME_USER/config_machines.xml into it, or" >&2
  echo "move it aside and re-run. (Not modified.)" >&2
  exit 1
fi
"$PYSHIM/python3" --version
echo "CIME machines installed: gb300, gb200 (active MACHINE=$MACHINE)"
