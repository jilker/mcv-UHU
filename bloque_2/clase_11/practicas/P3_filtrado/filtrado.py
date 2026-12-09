import sys

import open3d_local  # noqa: F401  (prepara el Open3D descargado: tiene que ir antes que open3d)
import numpy as np
import open3d as o3d

from step_viewer import show_step


def robust_diagonal(points):
    low, high = np.percentile(np.asarray(points), [1, 99], axis=0)
    return np.linalg.norm(high - low)


# TODO 1: filtro estadístico (SOR, Statistical Outlier Removal). Para cada punto se calcula la distancia media a sus
# neighbors vecinos más cercanos. Se quitan los puntos cuya distancia media supera la media de todos los puntos en
# más de std_ratio desviaciones típicas.
# Devuelve (inliers, outliers): los puntos que se quedan y los que se quitan, cada uno en una nube.
def statistical_filter(cloud):
    neighbors = 20
    std_ratio = 2.0
    inliers, outliers = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    # --- TO DO ---
    index = []                                      # los índices de los puntos que se quedan
    # _, index = cloud.remove_statistical_outlier(...)
    inliers = cloud.select_by_index(index)
    outliers = cloud.select_by_index(index, invert=True)
    return inliers, outliers


# TODO 2: filtro por radio (ROR, Radius Outlier Removal). Se quitan los puntos que tienen menos de min_points vecinos
# dentro de una esfera de radio radius.
# Devuelve (inliers, outliers), como statistical_filter.
def radius_filter(cloud, min_points, radius):
    inliers, outliers = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    # --- TO DO ---
    # igual que statistical_filter, con cloud.remove_radius_outlier(...)
    return inliers, outliers


# TODO 3: submuestrear la nube con una rejilla de vóxeles de lado voxel_size: los puntos que caen en el mismo vóxel se
# sustituyen por su media. Usar voxel_down_sample.
# Devuelve la nube submuestreada.
def downsample(cloud, voxel_size):
    down = o3d.geometry.PointCloud()
    # --- TO DO ---
    # down = cloud....(voxel_size)
    return down


#### 1. LEEMOS PARAMETROS
if len(sys.argv) not in (2, 3):
    print("Usage: path_to_point_cloud (.ply, .pcd...) [ror_min_points, default 64]", file=sys.stderr)
    sys.exit(-1)
ror_points = int(sys.argv[2]) if len(sys.argv) == 3 else 64     # ROR: vecinos mínimos dentro de la esfera


#### 2. LEEMOS LA NUBE DE PUNTOS
cloud = o3d.io.read_point_cloud(sys.argv[1])
if not cloud.has_points():
    print(f"Cannot read {sys.argv[1]}", file=sys.stderr)
    sys.exit(-1)
diagonal = robust_diagonal(cloud.points)


#### 3. FILTRO ESTADISTICO, SOR (TODO 1)
sor_inliers, sor_outliers = statistical_filter(cloud)
if not sor_inliers.has_points():
    print("No inliers (is TODO 1 done?)", file=sys.stderr)
    sys.exit(-1)
print(f"Statistical outlier removal: {len(sor_inliers.points)} inliers, {len(sor_outliers.points)} outliers")
sor_outliers.paint_uniform_color([1, 0, 0])
show_step("SOR", [sor_inliers, sor_outliers], [sor_inliers])


#### 4. FILTRO POR RADIO, ROR (TODO 2), sobre lo que deja el SOR
radius = 0.005 * diagonal                                       # radio de la esfera
ror_inliers, ror_outliers = radius_filter(sor_inliers, ror_points, radius)
if not ror_inliers.has_points():
    print("No inliers (is TODO 2 done?)", file=sys.stderr)
    sys.exit(-1)
print(f"Radius outlier removal ({ror_points} points, radius {radius:.4f}): {len(ror_inliers.points)} inliers, "
      f"{len(ror_outliers.points)} outliers")
ror_outliers.paint_uniform_color([1, 0, 0])
show_step("ROR", [ror_inliers, ror_outliers], [ror_inliers])


#### 5. SUBMUESTREO POR VOXELES (TODO 3), sobre la nube ya sin ruido
voxel_size = 0.003 * diagonal                                   # lado del vóxel
down = downsample(ror_inliers, voxel_size)
if not down.has_points():
    print("Empty point cloud (is TODO 3 done?)", file=sys.stderr)
    sys.exit(-1)
print(f"Voxel downsampling (voxel size {voxel_size:.4f}): {len(down.points)} points")
show_step("DOWNSAMPLING", [ror_inliers], [down])
