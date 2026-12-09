# Import before open3d and cv2. Sets up the Open3D downloaded with open3d/descargar_open3d_python.sh (with Mesa for
# the viewer).
import ctypes
import os
import sys

TOOLS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "open3d", "tools"))
if not os.path.isdir(os.path.join(TOOLS, "python", "open3d")):
    sys.exit(f"Open3D not found in {TOOLS}. Run clase_11/open3d/descargar_open3d_python.sh first")

os.environ["__EGL_VENDOR_LIBRARY_DIRS"] = os.path.join(TOOLS, "egl_vendor.d")
os.environ["vblank_mode"] = "0"     # keep the viewer drawing while another window covers it
for lib in ["libwayland-client.so.0", "libwayland-cursor.so.0", "libwayland-egl.so.1", "libxkbcommon.so.0",
            "libdecor-0.so.0", "libGLdispatch.so.0", "libEGL.so.1", "libGLX.so.0", "libGL.so.1", "libusb-1.0.so.0"]:
    ctypes.CDLL(os.path.join(TOOLS, "mesa", "lib", lib), mode=ctypes.RTLD_GLOBAL)
sys.path.insert(0, os.path.join(TOOLS, "python"))
