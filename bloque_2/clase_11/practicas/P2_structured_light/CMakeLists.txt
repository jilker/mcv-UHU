cmake_minimum_required(VERSION 3.16)
project(structured_light CXX)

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

add_executable(structured_light structured_light.cpp)
target_link_libraries(structured_light PRIVATE ${OpenCV_LIBS} Open3D::Open3D)

# Link Mesa and Wayland from tools (runpath, no LD_LIBRARY_PATH needed)
target_include_directories(structured_light PRIVATE ${OPEN3D_TOOLS}/mesa/include)
set(MESA_LIBS libEGL.so.1 libGL.so.1 libGLX.so.0 libGLdispatch.so.0 libusb-1.0.so.0 libwayland-client.so.0
              libwayland-cursor.so.0 libwayland-egl.so.1 libxkbcommon.so.0 libdecor-0.so.0)
list(TRANSFORM MESA_LIBS PREPEND ${OPEN3D_TOOLS}/mesa/lib/)
target_link_libraries(structured_light PRIVATE -Wl,--no-as-needed ${MESA_LIBS} -Wl,--as-needed)
target_link_options(structured_light PRIVATE -Wl,-rpath-link,${OPEN3D_TOOLS}/mesa/lib)
set_target_properties(structured_light PROPERTIES BUILD_RPATH "${OPEN3D_TOOLS}/mesa/lib;${OPEN3D_TOOLS}/cpp/lib")
target_compile_definitions(structured_light PRIVATE OPEN3D_EGL_VENDOR_DIR="${OPEN3D_TOOLS}/egl_vendor.d")

# Synthetic data generator
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/generar_datos.cpp)
    add_executable(generar_datos generar_datos.cpp)
    target_link_libraries(generar_datos PRIVATE ${OpenCV_LIBS} Open3D::Open3D)
    target_include_directories(generar_datos PRIVATE ${OPEN3D_TOOLS}/mesa/include)
    target_link_libraries(generar_datos PRIVATE -Wl,--no-as-needed ${MESA_LIBS} -Wl,--as-needed)
    target_link_options(generar_datos PRIVATE -Wl,-rpath-link,${OPEN3D_TOOLS}/mesa/lib)
    set_target_properties(generar_datos PROPERTIES BUILD_RPATH "${OPEN3D_TOOLS}/mesa/lib;${OPEN3D_TOOLS}/cpp/lib")
    target_compile_definitions(generar_datos PRIVATE OPEN3D_EGL_VENDOR_DIR="${OPEN3D_TOOLS}/egl_vendor.d"
                               OPEN3D_DATA_DIR="${OPEN3D_TOOLS}/open3d_data"
                               DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../data/p2_structured_light")
endif()
