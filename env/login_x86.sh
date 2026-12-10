# Environment for CPU-only studies on the JLSE x86_64 login node (e.g. eos_study, pgf_study).
# shellcheck shell=bash
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$_here/common.sh" || return 1
source /usr/share/Modules/init/bash
module use /soft/modulefiles
module load gcc/13.3.0   # default gcc on the login node is 7.5 and cannot build C++20
