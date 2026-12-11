cmake_minimum_required(VERSION 3.18)
project(vertmix_micro LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Kokkos 5.1 REQUIRED)
find_package(xpmath_kokkos REQUIRED)

set(OMEGA_OCN_DIR "${CMAKE_SOURCE_DIR}/../../omega/components/omega/src/ocn"
    CACHE PATH "Path to Omega ocn source directory containing VertMixXpmath.h")

add_executable(bench bench.cpp)
target_include_directories(bench PRIVATE "${OMEGA_OCN_DIR}")
target_link_libraries(bench PRIVATE Kokkos::kokkos xpmath_kokkos::xpmath_kokkos)
