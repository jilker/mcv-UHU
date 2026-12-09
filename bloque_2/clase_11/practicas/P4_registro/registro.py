import copy
import os
import sys

import open3d_local  # noqa: F401  (prepara el Open3D descargado: tiene que ir antes que open3d)
import numpy as np
import open3d as o3d

from stages_viewer import show_stages

reg = o3d.pipelines.registration


# Copia de source movida con transformation y pintada de amarillo, con target en azul
def aligned(source, target, transformation):
    source_view, target_view = copy.deepcopy(source), copy.deepcopy(target)
    source_view.transform(transformation)
    source_view.paint_uniform_color([1, 0.706, 0])
    target_view.paint_uniform_color([0, 0.651, 0.929])
    return [source_view, target_view]


def print_result(name, result):
    print(f"{name}: fitness {result.fitness:.3f}, inlier RMSE {result.inlier_rmse:.4f}, "
          f"{len(result.correspondence_set)} correspondences")


# TODO 1: preparar una nube para el registro global: submuestrearla con vóxeles de lado voxel_size, estimar sus
# normales (vecindad de radio normal_radius*voxel_size y como mucho 30 vecinos) y calcular el descriptor FPFH de cada
# punto (vecindad de radio fpfh_radius*voxel_size y como mucho 100 vecinos).
# Devuelve (down, fpfh): la nube submuestreada y sus descriptores.
def preprocess(cloud, voxel_size):
    normal_radius = 2
    fpfh_radius = 5
    down, fpfh = o3d.geometry.PointCloud(), reg.Feature()
    # --- TO DO ---
    # down = ...                                        # como en la P3
    # down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=..., max_nn=...))
    # fpfh = reg.compute_fpfh_feature(down, ...)        # misma clase de vecindad que las normales
    return down, fpfh


# TODO 2: registro global con RANSAC, emparejando los puntos de las dos nubes por su descriptor FPFH. Valores:
#   mutual_filter = True, with_scaling = False, ransac_n = 3
#   parada: 100000 iteraciones o confianza 0.999
# Devuelve el RegistrationResult (transformation lleva source sobre target).
def global_registration(source_down, target_down, source_fpfh, target_fpfh, voxel_size):
    ransac_distance = 1.5
    distance = ransac_distance * voxel_size                         # distancia máxima entre parejas
    checkers = [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),    # comprobaciones que descartan pronto
                reg.CorrespondenceCheckerBasedOnDistance(distance)]  # las parejas malas
    result = reg.RegistrationResult()
    # --- TO DO ---
    # result = reg.registration_ransac_based_on_feature_matching(
    #     source_down, target_down, source_fpfh, target_fpfh, ..., distance,  # mutual_filter, distancia máxima
    #     reg.TransformationEstimationPointToPoint(...), ..., checkers,       # with_scaling, ransac_n
    #     reg.RANSACConvergenceCriteria(...))                                 # max_iteration, confidence
    return result


# TODO 3: refinar el registro con ICP, con las nubes completas y empezando en init. Valores:
#   distancia máxima entre parejas: icp_distance*voxel_size
#   estimación: TransformationEstimationPointToPlane() (punto a plano, usa las normales de target)
# Devuelve el RegistrationResult.
def refine_icp(source, target, init, voxel_size):
    icp_distance = 0.4
    result = reg.RegistrationResult()
    # --- TO DO ---
    # result = reg.registration_icp(source, target, ..., init, reg.TransformationEstimation...())
    return result


# TODO 4: malla de Poisson de la nube. Valores:
#   profundidad del octree: depth
#   después, quitar los vértices con densidad menor que el cuantil density_quantile de las densidades
#   (np.quantile y remove_vertices_by_mask)
# Devuelve la malla.
def poisson_mesh(cloud):
    depth = 9                   # hasta 2^9 celdas por lado
    density_quantile = 0.05     # se quita el 5 % de los vértices con menos puntos alrededor
    mesh = o3d.geometry.TriangleMesh()
    # --- TO DO ---
    # mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(...)
    # densities = np.asarray(densities)                 # una densidad por vértice
    # mesh.remove_vertices_by_mask(...)                 # máscara de bool: True en los vértices que se quitan
    return mesh


#### 1. LEEMOS PARAMETROS
if len(sys.argv) == 1:
    # nubes de ejemplo de Open3D (se descargan la primera vez)
    demo = o3d.data.DemoICPPointClouds(data_root=os.path.join(open3d_local.TOOLS, "open3d_data"))
    source_file, target_file = demo.paths[0], demo.paths[1]
elif len(sys.argv) == 3:
    source_file, target_file = sys.argv[1], sys.argv[2]
else:
    print("Usage: [source_point_cloud target_point_cloud] (without arguments: Open3D demo point clouds)",
          file=sys.stderr)
    sys.exit(-1)


#### 2. LEEMOS LAS NUBES
source = o3d.io.read_point_cloud(source_file)
target = o3d.io.read_point_cloud(target_file)
if not source.has_points() or not target.has_points():
    print(f"Cannot read {source_file} or {target_file}", file=sys.stderr)
    sys.exit(-1)
for cloud in (source, target):
    if not cloud.has_normals():
        cloud.estimate_normals()
voxel_size = 0.015 * np.linalg.norm(target.get_max_bound() - target.get_min_bound())
print(f"Source: {len(source.points)} points, target: {len(target.points)} points, voxel size {voxel_size:.4f}")
o3d.utility.random.seed(0)


#### 3. NORMALES Y DESCRIPTORES FPFH (TODO 1)
source_down, source_fpfh = preprocess(source, voxel_size)
target_down, target_fpfh = preprocess(target, voxel_size)
if not source_down.has_points() or source_fpfh.num() == 0:
    print("No points or no FPFH features (is TODO 1 done?)", file=sys.stderr)
    sys.exit(-1)
print(f"Downsampled: source {len(source_down.points)} points, target {len(target_down.points)} points, "
      f"FPFH with {source_fpfh.dimension()} values per point")
print_result("Initial alignment", reg.evaluate_registration(source_down, target_down, 1.5 * voxel_size))


#### 4. REGISTRO GLOBAL CON RANSAC (TODO 2)
ransac = global_registration(source_down, target_down, source_fpfh, target_fpfh, voxel_size)
if ransac.fitness == 0:
    print("Empty registration (is TODO 2 done?)", file=sys.stderr)
    sys.exit(-1)
print_result("Global registration (RANSAC)", ransac)


#### 5. REFINADO CON ICP (TODO 3)
icp = refine_icp(source, target, ransac.transformation, voxel_size)
if icp.fitness == 0:
    print("Empty registration (is TODO 3 done?)", file=sys.stderr)
    sys.exit(-1)
print_result("ICP refinement", icp)
print_result("ICP without global registration", refine_icp(source, target, np.eye(4), voxel_size))
print("Transformation (source to target):")
print(np.array2string(icp.transformation, precision=4, suppress_small=True))


#### 6. NUBE UNIDA Y MALLA DE POISSON (TODO 4)
merged = copy.deepcopy(source).transform(icp.transformation) + target
mesh = poisson_mesh(merged)
if not mesh.has_triangles():
    print("Empty mesh (is TODO 4 done?)", file=sys.stderr)
    sys.exit(-1)
mesh.compute_vertex_normals()
print(f"Merged point cloud: {len(merged.points)} points. Poisson mesh: {len(mesh.vertices)} vertices, "
      f"{len(mesh.triangles)} triangles")


#### 7. RESULTADOS
show_stages([("RAW", aligned(source, target, np.eye(4))),
             ("GLOBAL ALIGNMENT", aligned(source, target, ransac.transformation)),
             ("ICP", aligned(source, target, icp.transformation)),
             ("POISSON", [mesh])],
            np.vstack([np.asarray(source.points), np.asarray(target.points)]),
            "registration  [SPACE] next stage")
