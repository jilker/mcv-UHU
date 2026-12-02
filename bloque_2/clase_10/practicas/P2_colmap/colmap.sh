#!/usr/bin/env bash
# Ejecuta el COLMAP descargado con descargar_colmap.sh, pasandole los mismos argumentos.
#
# Ejemplos:
#   ./colmap.sh -h
#   ./colmap.sh gui
#   ./colmap.sh automatic_reconstructor --workspace_path salida --image_path ../../data/fountain --dense 0
set -e

TOOLS="$(cd "$(dirname "$0")" && pwd)/tools"
if [ ! -x "$TOOLS/env/bin/colmap" ]; then
    echo "No se encuentra COLMAP. Ejecuta primero ./descargar_colmap.sh"
    exit 1
fi

# La interfaz se abre por Wayland si esta disponible (por X11 el contenedor no tiene autorizacion)
if [ -n "$WAYLAND_DISPLAY" ] && [ -z "$QT_QPA_PLATFORM" ]; then
    export QT_QPA_PLATFORM=wayland
fi
# EGL y OpenGL con la Mesa del entorno (el contenedor no tiene drivers de OpenGL propios)
export __EGL_VENDOR_LIBRARY_DIRS="$TOOLS/env/share/glvnd/egl_vendor.d"

# Las caches (micromamba, shaders de Mesa y de Qt) y los temporales tambien quedan dentro de tools
mkdir -p "$TOOLS/cache" "$TOOLS/tmp"
export XDG_CACHE_HOME="$TOOLS/cache" TMPDIR="$TOOLS/tmp"

# micromamba run activa el entorno (variables de Qt, etc.) solo para este comando
export MAMBA_ROOT_PREFIX="$TOOLS/root"
exec "$TOOLS/bin/micromamba" run -p "$TOOLS/env" colmap "$@"
