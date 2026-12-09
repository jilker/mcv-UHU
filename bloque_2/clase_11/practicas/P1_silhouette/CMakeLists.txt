cmake_minimum_required(VERSION 3.16)
project(silhouette CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)

# Open3D and Mesa downloaded with open3d/descargar_open3d_cpp.sh
set(OPEN3D_TOOLS ${CMAKE_CURRENT_SOURCE_DIR}/../../open3d/tools)
if(NOT EXISTS ${OPEN3D_TOOLS}/cpp/lib/cmake/Open3D)
    message(FATAL_ERROR "Open3D not found. Run clase_11/open3d/descargar_open3d_cpp.sh first")
endif()
set(Open3D_DIR ${OPEN3D_TOOLS}/cpp/lib/cmake/Open3D)
find_package(Open3D REQUIRED)

# Link Mesa and Wayland from tools (runpath, no LD_LIBRARY_PATH needed)
set(MESA_LIBS libEGL.so.1 libGL.so.1 libGLX.so.0 libGLdispatch.so.0 libusb-1.0.so.0 libwayland-client.so.0
              libwayland-cursor.so.0 libwayland-egl.so.1 libxkbcommon.so.0 libdecor-0.so.0)
list(TRANSFORM MESA_LIBS PREPEND ${OPEN3D_TOOLS}/mesa/lib/)
function(add_open3d_executable name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE ${OpenCV_LIBS} Open3D::Open3D)
    target_include_directories(${name} PRIVATE ${OPEN3D_TOOLS}/mesa/include)
    target_link_libraries(${name} PRIVATE -Wl,--no-as-needed ${MESA_LIBS} -Wl,--as-needed)
    target_link_options(${name} PRIVATE -Wl,-rpath-link,${OPEN3D_TOOLS}/mesa/lib)
    set_target_properties(${name} PROPERTIES BUILD_RPATH "${OPEN3D_TOOLS}/mesa/lib;${OPEN3D_TOOLS}/cpp/lib")
    target_compile_definitions(${name} PRIVATE OPEN3D_EGL_VENDOR_DIR="${OPEN3D_TOOLS}/egl_vendor.d")
endfunction()

add_open3d_executable(silhouette)
