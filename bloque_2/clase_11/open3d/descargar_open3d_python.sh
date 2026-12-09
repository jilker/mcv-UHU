#!/usr/bin/env bash
# Descarga Open3D para Python (variante para CPU, de PyPI) y Mesa (OpenGL por software, de conda-forge, para el
# visor). No instala nada en el sistema: todo queda dentro de la carpeta tools, junto a este script.
#
#   tools/python   Open3D y sus dependencias de Python (los wheels descomprimidos)
#   tools/mesa     OpenGL por software. Lo comparte con descargar_open3d_cpp.sh y solo se descarga una vez
#
# Uso:      ./descargar_open3d_python.sh
# Despues:  cada practica hace "import open3d_local" antes de "import open3d" (open3d_local.py prepara las rutas)
# Borrar:   rm -rf tools/python   (o rm -rf tools para borrar tambien Mesa)
set -e

cd "$(dirname "$0")"
TOOLS="$PWD/tools"
OPEN3D_VERSION=0.20.0

if [ -d "$TOOLS/python/open3d" ]; then
    echo "Open3D para Python ya esta descargado en $TOOLS/python"
else
    mkdir -p "$TOOLS/tmp"
    WHEELS="$TOOLS/tmp/wheels"
    rm -rf "$WHEELS" "$TOOLS/python.tmp"

    # 1. wheels de Open3D y de sus dependencias. numpy no, se usa el del contenedor
    echo "Descargando Open3D $OPEN3D_VERSION para Python..."
    NUMPY_VERSION=$(python3 -c 'import numpy; print(numpy.__version__)')
    pip3 download -q --only-binary=:all: --no-cache-dir -d "$WHEELS" "open3d-cpu==$OPEN3D_VERSION" "numpy==$NUMPY_VERSION"
    rm -f "$WHEELS"/numpy-*.whl

    # 2. un wheel es un zip: se descomprimen todos en tools/python, que es lo que haria pip install --target
    for w in "$WHEELS"/*.whl; do
        python3 -I -m zipfile -e "$w" "$TOOLS/python.tmp"
    done
    # librerias para TensorFlow y PyTorch que no se usan en el curso
    rm -f "$TOOLS/python.tmp"/open3d/open3d_tf_ops.so "$TOOLS/python.tmp"/open3d/open3d_torch_ops.so
    mv "$TOOLS/python.tmp" "$TOOLS/python"
    rm -rf "$WHEELS"
fi

# 3. Mesa: OpenGL y EGL por software. Open3D no carga sin libEGL y libGL, aunque no se abra ninguna ventana.
#    libdecor dibuja la barra de titulo de la ventana en Wayland. libusb tambien lo pide Open3D para cargar
if [ -f "$TOOLS/mesa/lib/libEGL_mesa.so.0" ]; then
    echo "Mesa ya esta descargado en $TOOLS/mesa"
else
    mkdir -p "$TOOLS/home" "$TOOLS/cache" "$TOOLS/tmp"
    export HOME="$TOOLS/home" XDG_CACHE_HOME="$TOOLS/cache" TMPDIR="$TOOLS/tmp"
    export CONDA_PKGS_DIRS="$TOOLS/root/pkgs" MAMBA_ROOT_PREFIX="$TOOLS/root"
    if [ ! -x "$TOOLS/bin/micromamba" ]; then
        echo "Descargando micromamba..."
        python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
            "https://micro.mamba.pm/api/micromamba/linux-64/latest" "$TOOLS/micromamba.tar.bz2"
        tar -xjf "$TOOLS/micromamba.tar.bz2" -C "$TOOLS" bin/micromamba
        rm "$TOOLS/micromamba.tar.bz2"
    fi
    echo "Descargando Mesa..."
    "$TOOLS/bin/micromamba" create -y -q -p "$TOOLS/mesa" -c conda-forge mesa-llvmpipe libegl libgl libdecor libusb
    "$TOOLS/bin/micromamba" clean -a -y -q
fi

# 4. EGL busca el driver de Mesa con este fichero. Lleva la ruta absoluta de Mesa, igual que el propio entorno de Mesa
#    (un entorno de conda no se puede mover de sitio). Si se mueve la carpeta de la clase: rm -rf tools/mesa, volver a
#    ejecutar este script y recompilar en C++
mkdir -p "$TOOLS/egl_vendor.d"
cat > "$TOOLS/egl_vendor.d/50_mesa.json" <<JSON
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "$TOOLS/mesa/lib/libEGL_mesa.so.0"
    }
}
JSON

echo
LD_LIBRARY_PATH="$TOOLS/mesa/lib" PYTHONPATH="$TOOLS/python" \
    python3 -c "import open3d; print('Open3D', open3d.__version__, 'para Python listo en $TOOLS')"
