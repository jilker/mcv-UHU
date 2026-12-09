// Use instead of open3d/Open3D.h. Sets up the Open3D downloaded with open3d/descargar_open3d_cpp.sh (with Mesa for
// the viewer). vblank_mode=0 keeps the viewer drawing while another window covers it.
#pragma once

#include <open3d/Open3D.h>
#include <cstdlib>

namespace {
struct Open3DLocal {
    Open3DLocal()
    {
        setenv("__EGL_VENDOR_LIBRARY_DIRS", OPEN3D_EGL_VENDOR_DIR, 1);
        setenv("vblank_mode", "0", 1);
    }
} open3dLocal;
}
