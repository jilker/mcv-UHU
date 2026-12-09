DATOS DE LA CLASE 11 (C++)
==========================

DESCARGAR OPEN3D PARA C++ (NECESARIO PARA TODAS LAS PRÁCTICAS)
------
  cd /workspace/bloque_2/clase_11
  ./open3d/descargar_open3d_cpp.sh


DESCARGAR LOS DATOS DE P1 Y P2
------
LINK DIRECTO: https://github.com/jilker/mcv-UHU/releases/download/clase11/datos_clase11.zip

  cd /workspace/bloque_2/clase_11
  python3 -c "import urllib.request; urllib.request.urlretrieve('https://github.com/jilker/mcv-UHU/releases/download/clase11/datos_clase11.zip', 'data/datos_clase11.zip')"
  python3 -m zipfile -e data/datos_clase11.zip data
  rm data/datos_clase11.zip


COMPILAR CADA PRÁCTICA
----------------------
  cd practicas/P1_silhouette        (o P2_structured_light, P3_filtrado, P4_registro)
  mkdir build && cd build
  cmake .. && make


P1 SHAPE FROM SILHOUETTE
------------------------
Dataset RecPose: https://github.com/VarunBurde/reconstruction_pose_benchmark
Ya incluido en la descarga.

  # EJEMPLO
  cd practicas/P1_silhouette/build
  ./silhouette ../../../data/p1_silhouettes/05_mustard_bottle


P2 LUZ ESTRUCTURADA
-------------------
Datos sinteticos (modelos de ejemplo de Open3D) y datos reales de "Build Your Own 3D Scanner" (Lanman y Taubin,
SIGGRAPH 2009): http://mesh.brown.edu/byo3d/
Ya incluido en la descarga.

  cd practicas/P2_structured_light/build

  # GENERAR DATASET SINTÉTICO (todos los modelos)
  ./generar_datos

  # GENERAR SOLO UN MODELO (BunnyMesh, ArmadilloMesh, KnotMesh, FlightHelmetModel, MonkeyModel o AvocadoModel)
  ./generar_datos BunnyMesh

  # EJEMPLO
  ./structured_light ../../../data/p2_structured_light/BunnyMesh


P3 FILTRADO Y SUBMUESTREO
-------------------------
Nubes ya incluidas en data/p3_point_clouds:
  fountain_raw.ply, south_building_raw.ply eagle_noisy.ply

  # EJEMPLO
  cd practicas/P3_filtrado/build
  ./filtrado ../../../data/p3_point_clouds/fountain_raw.ply


P4 REGISTRO Y MALLADO
---------------------
Sin parametros usa las nubes de ejemplo de Open3D (DemoICPPointClouds), que se descargan solas.

  # EJEMPLO
  cd practicas/P4_registro/build
  ./registro
