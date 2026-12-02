#!/usr/bin/env bash
# Descarga COLMAP (version para CPU, sin CUDA, de conda-forge) usando micromamba. No instala nada en el sistema:
# todo queda dentro de la carpeta tools, junto a este script.
#
#   tools/bin/micromamba   ejecutable de micromamba (un solo fichero)
#   tools/root             cache de paquetes de micromamba
#   tools/env              entorno con COLMAP
#
# Uso:      ./descargar_colmap.sh
# Despues:  ./colmap.sh gui
# Borrar:   rm -rf tools
set -e

cd "$(dirname "$0")"
TOOLS="$PWD/tools"

if [ -x "$TOOLS/env/bin/colmap" ]; then
    echo "COLMAP ya esta descargado en $TOOLS/env"
    exit 0
fi

mkdir -p "$TOOLS/home" "$TOOLS/cache" "$TOOLS/tmp"

# micromamba escribe por defecto en el home (~/.conda, ~/.mamba, ~/.cache/mamba) y en /tmp. Se redirige todo a
# tools para no dejar nada fuera de esta carpeta.
export HOME="$TOOLS/home" XDG_CACHE_HOME="$TOOLS/cache" TMPDIR="$TOOLS/tmp"
export CONDA_PKGS_DIRS="$TOOLS/root/pkgs"

# 1. micromamba (en el contenedor no hay wget ni curl, se descarga con python)
if [ ! -x "$TOOLS/bin/micromamba" ]; then
    echo "Descargando micromamba..."
    URL="https://micro.mamba.pm/api/micromamba/linux-64/latest"
    python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
        "$URL" "$TOOLS/micromamba.tar.bz2"
    tar -xjf "$TOOLS/micromamba.tar.bz2" -C "$TOOLS" bin/micromamba
    rm "$TOOLS/micromamba.tar.bz2"
fi
"$TOOLS/bin/micromamba" --version

# 2. entorno con COLMAP. La variante cpu evita bajar CUDA, que dentro del contenedor no se puede usar.
# Para abrir la interfaz hacen falta dos paquetes mas:
#   qt-wayland      en el contenedor las ventanas salen por Wayland (el socket que pasa VS Code), por X11 el
#                   servidor pide una autorizacion que el contenedor no tiene
#   mesa-llvmpipe   OpenGL y EGL por software (en la CPU), para el visor 3D de COLMAP. No depende de la grafica.
export MAMBA_ROOT_PREFIX="$TOOLS/root"
"$TOOLS/bin/micromamba" create -y -p "$TOOLS/env" -c conda-forge "colmap=*=cpu*" qt-wayland mesa-llvmpipe

# 3. se borran los paquetes descargados (el entorno ya esta creado y no los necesita)
"$TOOLS/bin/micromamba" clean -a -y

echo
echo "COLMAP descargado. Pruebalo con:  ./colmap.sh -h   o   ./colmap.sh gui"
