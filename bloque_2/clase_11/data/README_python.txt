DATOS DE LA CLASE 11 (PYTHON)
=============================

DESCARGAR OPEN3D PARA PYTHON (NECESARIO PARA TODAS LAS PRÁCTICAS)
------
  cd /workspace/bloque_2/clase_11
  ./open3d/descargar_open3d_python.sh


DESCARGAR LOS DATOS DE P1 Y P2
------
LINK DIRECTO: https://github.com/jilker/mcv-UHU/releases/download/clase11/datos_clase11.zip

  cd /workspace/bloque_2/clase_11
  python3 -c "import urllib.request; urllib.request.urlretrieve('https://github.com/jilker/mcv-UHU/releases/download/clase11/datos_clase11.zip', 'data/datos_clase11.zip')"
  python3 -m zipfile -e data/datos_clase11.zip data
  rm data/datos_clase11.zip


P1 SHAPE FROM SILHOUETTE
------------------------
Dataset RecPose: https://github.com/VarunBurde/reconstruction_pose_benchmark
Ya incluido en la descarga.

  # EJEMPLO
  cd practicas/P1_silhouette 
  python3 silhouette.py ../../data/p1_silhouettes/05_mustard_bottle


P2 LUZ ESTRUCTURADA
-------------------
Datos sinteticos (modelos de ejemplo de Open3D) y datos reales de "Build Your Own 3D Scanner" (Lanman y Taubin,
SIGGRAPH 2009): http://mesh.brown.edu/byo3d/
Ya incluido en la descarga.

  # GENERAR DATASET SINTÉTICO (todos los modelos)
  python3 practicas/P2_structured_light/generar_datos.py

  # GENERAR SOLO UN MODELO (BunnyMesh, ArmadilloMesh, KnotMesh, FlightHelmetModel, MonkeyModel o AvocadoModel)
  python3 practicas/P2_structured_light/generar_datos.py BunnyMesh
  
  # EJEMPLO
  cd practicas/P2_structured_light
  python3 structured_light.py ../../data/p2_structured_light/BunnyMesh


P3 FILTRADO Y SUBMUESTREO
-------------------------
Nubes ya incluidas en data/p3_point_clouds:
  fountain_raw.ply, south_building_raw.ply eagle_noisy.ply

  # EJEMPLO
  cd practicas/P3_filtrado
  python3 filtrado.py ../../data/p3_point_clouds/fountain_raw.ply

P4 REGISTRO Y MALLADO
---------------------
Sin parametros usa las nubes de ejemplo de Open3D (DemoICPPointClouds), que se descargan solas.

  # EJEMPLO
  cd practicas/P4_registro
  python3 registro.py
