#!/usr/bin/env bash
# Descarga Open3D para C++ (paquete precompilado de GitHub) y Mesa (OpenGL por software, de conda-forge, para el
# visor). No instala nada en el sistema: todo queda dentro de la carpeta tools, junto a este script.
#
#   tools/cpp      Open3D para C++: include, lib y lib/cmake/Open3D (lo que busca find_package)
#   tools/mesa     OpenGL por software y las cabeceras de OpenGL y GLU que necesita open3d/Open3D.h.
#                  Lo comparte con descargar_open3d_python.sh y solo se descarga una vez
#
# Uso:      ./descargar_open3d_cpp.sh
# Despues:  compilar con cmake (el CMakeLists.txt de cada practica ya apunta aqui) y ejecutar normal
# Borrar:   rm -rf tools/cpp   (o rm -rf tools para borrar tambien Mesa)
set -e

cd "$(dirname "$0")"
TOOLS="$PWD/tools"
OPEN3D_VERSION=0.20.0
PACKAGE="open3d-devel-linux-x86_64-cxx11-abi-$OPEN3D_VERSION"

if [ -d "$TOOLS/cpp/lib/cmake/Open3D" ]; then
    echo "Open3D para C++ ya esta descargado en $TOOLS/cpp"
else
    # 1. paquete precompilado de Open3D (en el contenedor no hay wget ni curl, se descarga con python)
    echo "Descargando Open3D $OPEN3D_VERSION para C++..."
    mkdir -p "$TOOLS/tmp"
    python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
        "https://github.com/isl-org/Open3D/releases/download/v$OPEN3D_VERSION/$PACKAGE.tar.xz" \
        "$TOOLS/tmp/$PACKAGE.tar.xz"
    rm -rf "$TOOLS/tmp/$PACKAGE"
    tar -xJf "$TOOLS/tmp/$PACKAGE.tar.xz" -C "$TOOLS/tmp"
    mv "$TOOLS/tmp/$PACKAGE" "$TOOLS/cpp"
    rm "$TOOLS/tmp/$PACKAGE.tar.xz"
fi

# 2. Mesa: OpenGL y EGL por software. Open3D no carga sin libEGL y libGL, aunque no se abra ninguna ventana.
#    libdecor dibuja la barra de titulo de la ventana en Wayland. libusb tambien lo pide Open3D para cargar
mkdir -p "$TOOLS/home" "$TOOLS/cache" "$TOOLS/tmp"
export HOME="$TOOLS/home" XDG_CACHE_HOME="$TOOLS/cache" TMPDIR="$TOOLS/tmp"
export CONDA_PKGS_DIRS="$TOOLS/root/pkgs" MAMBA_ROOT_PREFIX="$TOOLS/root"
if [ ! -f "$TOOLS/mesa/lib/libEGL_mesa.so.0" ] || [ ! -f "$TOOLS/mesa/include/GL/glu.h" ]; then
    if [ ! -x "$TOOLS/bin/micromamba" ]; then
        echo "Descargando micromamba..."
        python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
            "https://micro.mamba.pm/api/micromamba/linux-64/latest" "$TOOLS/micromamba.tar.bz2"
        tar -xjf "$TOOLS/micromamba.tar.bz2" -C "$TOOLS" bin/micromamba
        rm "$TOOLS/micromamba.tar.bz2"
    fi
    echo "Descargando Mesa y las cabeceras de OpenGL..."
    if [ -d "$TOOLS/mesa" ]; then ACTION=install; else ACTION=create; fi
    "$TOOLS/bin/micromamba" $ACTION -y -q -p "$TOOLS/mesa" -c conda-forge mesa-llvmpipe libegl libgl libdecor libusb \
        libglu libgl-devel libegl-devel
    "$TOOLS/bin/micromamba" clean -a -y -q
else
    echo "Mesa ya esta descargado en $TOOLS/mesa"
fi

# 3. EGL busca el driver de Mesa con este fichero. Lleva la ruta absoluta de Mesa, igual que el propio entorno de Mesa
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
echo "Open3D para C++ listo en $TOOLS"
