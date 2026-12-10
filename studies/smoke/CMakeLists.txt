cmake_minimum_required(VERSION 3.18)
project(omega_xpmath_eos LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)  # Kokkos 5.x requires C++20
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Kokkos 5.1 REQUIRED)
find_package(xpmath_kokkos REQUIRED)

# __float128 reference: plain C compiled by gcc (quadmath is host-only, so keep
# it out of any TU that Kokkos routes through nvcc_wrapper).
add_library(xp_ref STATIC ref.c)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  target_link_libraries(xp_ref PUBLIC m)  # long double is binary128; no libquadmath
else()
  target_link_libraries(xp_ref PUBLIC quadmath m)
endif()

add_executable(xp_smoke xp_smoke.cpp)
target_link_libraries(xp_smoke PRIVATE Kokkos::kokkos xpmath_kokkos::xpmath_kokkos xp_ref)

enable_testing()
add_test(NAME xp_smoke COMMAND xp_smoke)
