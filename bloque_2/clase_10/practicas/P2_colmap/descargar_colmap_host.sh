#!/usr/bin/env bash
# Descarga COLMAP de conda-forge usando micromamba, para ejecutarlo en el host (Linux), fuera del contenedor.
# No instala nada en el sistema: todo queda dentro de la carpeta tools_host, junto a este script.
#
# Si hay grafica NVIDIA con su driver (nvidia-smi funciona) descarga la variante con CUDA, que permite la
# reconstruccion densa. Las librerias de CUDA vienen dentro del entorno: no hace falta instalar CUDA, solo el driver.
# Si no hay driver de NVIDIA descarga la variante para CPU (sin reconstruccion densa).
#
# Usa una carpeta distinta de la del contenedor (tools) porque un entorno de conda guarda su ruta absoluta y no se
# puede mover de sitio.
#
#   tools_host/bin/micromamba   ejecutable de micromamba (un solo fichero)
#   tools_host/root             cache de paquetes de micromamba
#   tools_host/env              entorno con COLMAP
#   tools_host/home cache tmp   lo que micromamba escribiria en el home y en /tmp
#
# Uso:      ./descargar_colmap_host.sh          (GPU=0 ./descargar_colmap_host.sh fuerza la variante para CPU)
# Despues:  tools_host/env/bin/colmap gui
# Borrar:   rm -rf tools_host
set -e

cd "$(dirname "$0")"
TOOLS="$PWD/tools_host"

if [ -f /.dockerenv ] || [ -n "$REMOTE_CONTAINERS" ]; then
    echo "Este script es para el host. Dentro del contenedor usa ./descargar_colmap.sh"
    exit 1
fi

if [ -x "$TOOLS/env/bin/colmap" ]; then
    echo "COLMAP ya esta descargado en $TOOLS/env"
    exit 0
fi

if [ -z "$GPU" ]; then
    if command -v nvidia-smi > /dev/null && nvidia-smi > /dev/null 2>&1; then GPU=1; else GPU=0; fi
fi

mkdir -p "$TOOLS/home" "$TOOLS/cache" "$TOOLS/tmp"

# micromamba escribe por defecto en el home (~/.conda, ~/.mamba, ~/.cache/mamba) y en /tmp. Se redirige todo a
# tools_host para no dejar nada fuera de esta carpeta.
export HOME="$TOOLS/home" XDG_CACHE_HOME="$TOOLS/cache" TMPDIR="$TOOLS/tmp"
export CONDA_PKGS_DIRS="$TOOLS/root/pkgs"
export MAMBA_ROOT_PREFIX="$TOOLS/root"

# 1. micromamba
if [ ! -x "$TOOLS/bin/micromamba" ]; then
    echo "Descargando micromamba..."
    URL="https://micro.mamba.pm/api/micromamba/linux-64/latest"
    python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
        "$URL" "$TOOLS/micromamba.tar.bz2"
    tar -xjf "$TOOLS/micromamba.tar.bz2" -C "$TOOLS" bin/micromamba
    rm "$TOOLS/micromamba.tar.bz2"
fi
"$TOOLS/bin/micromamba" --version

# 2. entorno con COLMAP. Con CUDA, micromamba elige la version de CUDA que admite el driver instalado.
if [ "$GPU" = 1 ]; then
    echo "Grafica NVIDIA detectada: COLMAP con CUDA"
    "$TOOLS/bin/micromamba" create -y -p "$TOOLS/env" -c conda-forge "colmap=*=cuda*"
else
    echo "Sin driver de NVIDIA: COLMAP para CPU (la reconstruccion densa no funcionara)"
    "$TOOLS/bin/micromamba" create -y -p "$TOOLS/env" -c conda-forge "colmap=*=cpu*"
fi

# 3. se borran los paquetes descargados (el entorno ya esta creado y no los necesita)
"$TOOLS/bin/micromamba" clean -a -y

echo
"$TOOLS/env/bin/colmap" -h 2>/dev/null | head -2 || true
echo "COLMAP descargado en $TOOLS. Abrelo con:  tools_host/env/bin/colmap gui"
