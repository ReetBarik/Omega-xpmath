#!/bin/bash
# Build MPICH, PnetCDF, parallel HDF5, NetCDF-C and ParMETIS from source into $DEPS.
# Mirrors the build that was used for the reported results, with paths taken from config.sh.
# Run on the GPU node matching MACHINE (aarch64 GB300 or x86_64 B200). About 1 GB of build tree,
# ~70 MB installed.
#
# Fixes that were needed and are kept here:
#  * PnetCDF must be built with -fPIC or NetCDF fails to link against it.
#  * ParMETIS does not install libmetis.a / metis.h, so they are copied by hand.
#  * ParMETIS's 'make config' needs cmake (module cmake/3.22.1; do not use 4.x here).
#  * MPICH is built without CUDA support, so Omega must be configured with -DOMEGA_MPI_ON_DEVICE=OFF.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
source_gpu_env
J=$BUILD_JOBS
S=$DEPS_SRC; I=$DEPS; W=$DEPS_BUILD
mkdir -p "$W" "$I"; cd "$W"

if [ ! -x "$I/bin/mpicc" ]; then
  rm -rf "mpich-$MPICH_VERSION"; tar xzf "$S/mpich-$MPICH_VERSION.tar.gz"
  (cd "mpich-$MPICH_VERSION" && FFLAGS=-fallow-argument-mismatch FCFLAGS=-fallow-argument-mismatch \
     ./configure --prefix="$I" --with-device=ch3:nemesis --enable-fortran=all --without-cuda --with-pm=hydra \
     && make -j"$J" && make install) > mpich.log 2>&1
fi
echo "mpich done"
export CC=$I/bin/mpicc CXX=$I/bin/mpicxx FC=$I/bin/mpifort

[ -d "pnetcdf-$PNETCDF_VERSION" ]  || tar xzf "$S/pnetcdf-$PNETCDF_VERSION.tar.gz"
[ -d "hdf5-$HDF5_VERSION" ]        || tar xzf "$S/hdf5-$HDF5_VERSION.tar.gz"
[ -d "netcdf-c-$NETCDF_VERSION" ]  || tar xzf "$S/netcdf-c-$NETCDF_VERSION.tar.gz"
[ -d "parmetis-$PARMETIS_VERSION" ] || tar xzf "$S/parmetis-$PARMETIS_VERSION.tar.gz"

if [ ! -f "$I/lib/libpnetcdf.a" ]; then
  (cd "pnetcdf-$PNETCDF_VERSION" && CFLAGS="-O2 -fPIC" ./configure --prefix="$I" --disable-fortran --disable-cxx --enable-shared=no \
     && make -j"$J" && make install) > pnetcdf.log 2>&1
fi
echo "pnetcdf done"

if [ ! -f "$I/lib/libhdf5.so" ]; then
  (cd "hdf5-$HDF5_VERSION" && ./configure --prefix="$I" --enable-parallel --enable-hl --disable-fortran --disable-cxx \
     --enable-shared --without-szlib && make -j"$J" && make install) > hdf5.log 2>&1
fi
echo "hdf5 done"

if [ ! -f "$I/lib/libnetcdf.so" ]; then
  (cd "netcdf-c-$NETCDF_VERSION" && CPPFLAGS="-I$I/include" LDFLAGS="-L$I/lib -Wl,-rpath,$I/lib" \
     ./configure --prefix="$I" --enable-pnetcdf --enable-netcdf-4 --disable-dap --disable-byterange \
     --disable-libxml2 --disable-nczarr --enable-shared && make -j"$J" && make install) > netcdf.log 2>&1
fi
echo "netcdf done"

if [ ! -f "$I/lib/libparmetis.a" ]; then
  module load cmake/3.22.1
  (cd "parmetis-$PARMETIS_VERSION" && rm -rf build && make config prefix="$I" cc="$CC" cxx="$CXX" \
     && make -j"$J" && make install \
     && cp build/*/libmetis/libmetis.a "$I/lib/" && cp metis/include/metis.h "$I/include/") > parmetis.log 2>&1
fi
echo "parmetis done"
ls "$I/lib" | grep -i -E "metis|netcdf|hdf5|pnetcdf" || true
