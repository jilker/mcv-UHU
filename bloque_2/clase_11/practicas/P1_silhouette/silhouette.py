import os
import sys
from collections import namedtuple

from carving_viewer import CarvingViewer, save_voxels  # ventanas de OpenCV y visor 3D de Open3D (va antes que cv2)
import cv2
import numpy as np

GRID_HALF_SIZE = 0.15       # medio lado (en metros) del cubo de voxeles
GRID_RESOLUTION = 160       # numero de voxeles por lado del cubo

# Vistas (nombre de sus imagenes y pose)
View = namedtuple("View", ["name", "R", "T"])


# Lee la calibracion: K, tamano de imagen y pose de cada vista.
# Devuelve (K, (ancho, alto), views), o None si no se ha podido leer.
def load_calibration(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        return None
    K = fs.getNode("cameraMatrix").mat()
    size = (int(fs.getNode("imageWidth").real()), int(fs.getNode("imageHeight").real()))
    node = fs.getNode("views")
    views = [View(node.at(i).getNode("name").string(), node.at(i).getNode("R").mat(),
                  node.at(i).getNode("T").mat().ravel()) for i in range(node.size())]
    fs.release()
    return (K, size, views) if K is not None and views else None


# TODO 1: calcular centros de la rejilla de voxeles.
# El voxel set es un cubo de GRID_RESOLUTION x GRID_RESOLUTION x GRID_RESOLUTION voxeles entre
# -GRID_HALF_SIZE y GRID_HALF_SIZE en X, Y y Z.
# El voxel (i, j, k) va en la fila (i · GRID_RESOLUTION + j) · GRID_RESOLUTION + k.
# Devuelve (centers, voxel_size): array N x 3 con los centros y el lado de un voxel.
def make_grid():
    voxel_size = 2 * GRID_HALF_SIZE / GRID_RESOLUTION
    # --- TO DO ---
    # c = ...                                     # coordenada del centro de los voxeles 0, 1, ..., GRID_RESOLUTION - 1
    # centers = np.stack(np.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)
    # Nota: en cada coordenada, el centro del voxel está a +0.5 voxeles de la esquina
    centers = np.zeros((GRID_RESOLUTION ** 3, 3))
    return centers, voxel_size


# TODO 2: proyectar los centros de los voxeles en la imagen de una vista con cv2.projectPoints.
# Sin distorsion. Devuelve los pixels (con decimales), array N x 2 en el mismo orden que centers.
def project_centers(centers, camera_matrix, view):
    # --- TO DO ---
    # rvec, _ = cv2.Rodrigues(...)                # transformar matriz de rotacion 3x3 a vector Rodrigues
    # pixels, _ = cv2.projectPoints(...)
    # Nota: rotacion y traslacion se obtienen de view
    # Nota: asumimos que no hay distorsion, los coeficientes se pasan como None
    # Nota: projectPoints devuelve un array N x 1 x 2, reshape(-1, 2) lo deja en N x 2
    pixels = np.zeros((len(centers), 2))
    return pixels.reshape(-1, 2)


# TODO 3: tallar con la silueta de una vista. Un voxel se queda si su centro proyecta dentro de la imagen y sobre la
# mascara (pixel > 0). Modifica occupied (1 = voxel ocupado).
def carve(occupied, pixels, mask):
    # --- TO DO ---
    # u, v = ...                                  # pixel mas cercano (np.round), arrays de enteros
    # inside = ...                                # True si (u, v) cae dentro de la imagen
    # keep = np.zeros(len(pixels), bool)
    # keep[inside] = ...                          # True si cae sobre la mascara
    # occupied[~keep] = 0
    # Nota: la mascara se lee con mask[v, u]
    # Nota: con numpy se opera con todos los voxeles a la vez, sin bucles (&: y logico, ~: negacion)
    pass


#### 1. LEEMOS PARAMETROS
if len(sys.argv) != 2:
    print("Usage: path_to_data_folder", file=sys.stderr)
    print("Folder must contain calibration.yml, masks/img_XXXX.png and images/img_XXXX.jpg", file=sys.stderr)
    sys.exit(-1)
folder = sys.argv[1]


#### 2. LEEMOS CALIBRACION.
calib = load_calibration(f"{folder}/calibration.yml")
if calib is None:
    print(f"Cannot read {folder}/calibration.yml", file=sys.stderr)
    sys.exit(-1)
K, size, views = calib
views = [view for view in views if os.path.exists(f"{folder}/images/{view.name}.jpg")]
if not views:
    print(f"No photos in {folder}/images", file=sys.stderr)
    sys.exit(-1)
print(f"{len(views)} views with photo, images {size[0]}x{size[1]}")


#### 3. CREAR REJILLA DE VOXELES (TODO 1)
centers, voxel_size = make_grid()
occupied = np.ones(len(centers), np.uint8)
print(f"Grid: {len(centers)} voxels of {voxel_size * 1000:.3f} mm")


#### 4. TALLADO, VISTA A VISTA (TODO 2 y 3)
viewer = CarvingViewer(K, size, GRID_RESOLUTION, GRID_HALF_SIZE)
for i, view in enumerate(views):

    # 4.1 LEEMOS DATOS DE LA VISTA
    photo = cv2.imread(f"{folder}/images/{view.name}.jpg", cv2.IMREAD_COLOR)
    mask = cv2.imread(f"{folder}/masks/{view.name}.png", cv2.IMREAD_GRAYSCALE)
    label = f"view {i + 1}/{len(views)} ({view.name})"

    # 4.2 ACTUALIZAMOS VISOR
    viewer.show_view(photo, mask, view.R, view.T, label)
    if not viewer.wait_space("carve"):
        viewer.close()
        sys.exit(0)

    # 4.3 PROYECTAR CENTROS Y TALLAR
    carve(occupied, project_centers(centers, K, view), mask)

    # 4.4 ACTUALIZAR VISOR
    print(f"{label}: {occupied.sum()} voxels")
    viewer.show_voxels(occupied)
    if i + 1 < len(views) and not viewer.wait_space("next view"):
        viewer.close()
        sys.exit(0)

#### 5. GUARDAMOS RESULTADO
count = save_voxels(occupied, GRID_RESOLUTION, GRID_HALF_SIZE, "visual_hull.ply")
print(f"Visual hull saved in visual_hull.ply ({count} voxels)")
viewer.wait_esc("done")
viewer.close()
