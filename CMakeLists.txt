cmake_minimum_required(VERSION 3.24)
project(ora_2d3d_registration LANGUAGES CXX)

find_package(Boost REQUIRED)
find_package(OpenCL REQUIRED)
find_package(ITK REQUIRED)
include(${ITK_USE_FILE})
find_package(VTK REQUIRED)
find_package(OpenCV REQUIRED)
find_package(TBB REQUIRED)
find_package(xreg CONFIG REQUIRED)

add_executable(xreg_multiview xreg_multiview.cpp)
target_compile_features(xreg_multiview PRIVATE cxx_std_17)
target_link_libraries(xreg_multiview PRIVATE xreg::xreg)

if(MSVC)
  target_compile_definitions(xreg_multiview PRIVATE NOMINMAX)
  target_compile_options(xreg_multiview PRIVATE /UUNICODE /U_UNICODE)
endif()

# Some Boost distributions ship Compute and UUID with incompatible SHA-1 types.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES ${Boost_INCLUDE_DIRS})
check_cxx_source_compiles([=[
  #include <boost/compute/detail/sha1.hpp>
  int main() { std::string digest = boost::compute::detail::sha1("test"); }
]=] XREG_BOOST_COMPUTE_SHA1_WORKS)
unset(CMAKE_REQUIRED_INCLUDES)
if(NOT XREG_BOOST_COMPUTE_SHA1_WORKS)
  target_compile_definitions(xreg_multiview PRIVATE XREG_BOOST_COMPUTE_SHA1_COMPAT)
endif()
