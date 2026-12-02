import glob
import sys

import cv2
import numpy as np

from viewer3d import Viewer3D

MAX_REPROJ_ERROR = 2.0      # error de reproyección máximo (en pixels)


# Lee la calibración de la cámara
# Devuelve (K, D), o None si no se ha podido leer.
def load_calibration(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        return None
    K = fs.getNode("cameraMatrix").mat()
    D = fs.getNode("distCoeffs").mat()
    fs.release()
    if K is None or D is None:
        return None
    return K, D


# Lee las imágenes de la carpeta (.jpg o .png), ordenadas por nombre
def read_images(folder):
    files = sorted(glob.glob(f"{folder}/*.jpg") + glob.glob(f"{folder}/*.png"))
    images = [cv2.imread(f) for f in files]
    return [img for img in images if img is not None]


# Ángulo (en grados) entre los rayos que van desde los centros de las dos cámaras hasta cada punto 3D
def triangulation_angle(points_3d, R1, t1, R2, t2):
    c1 = (-R1.T @ t1).ravel()                          # centro de la cámara: C = -R^T · t
    c2 = (-R2.T @ t2).ravel()
    ray1 = points_3d - c1
    ray2 = points_3d - c2
    cos = np.sum(ray1 * ray2, axis=1) / (np.linalg.norm(ray1, axis=1) * np.linalg.norm(ray2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


# Dibuja los emparejamientos entre dos imágenes
def draw_matches(img1, kp1, img2, kp2, matches, colors):
    canvas = np.hstack([img1, img2])
    width = img1.shape[1]
    for m, color in zip(matches, colors):
        x1, y1 = kp1[m.queryIdx].pt
        x2, y2 = kp2[m.trainIdx].pt
        cv2.line(canvas, (int(x1), int(y1)), (int(x2) + width, int(y2)), color, 1, cv2.LINE_AA)
    return canvas


# Escribe varias líneas de texto sobre la imagen
def put_lines(img, lines):
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


# Espera a que se pulse [espacio] (devuelve True) o [ESC] (devuelve False). Mientras, el visor 3D sigue activo.
def wait_next(viewer):
    while True:
        viewer.render()
        key = cv2.waitKey(30)
        if key == 27:
            return False
        if key == ord(" "):
            return True
        if key == ord("r"):
            viewer.reset_view()


# Guarda los puntos en formato OBJ
def write_obj(path, points, colors):
    with open(path, "w") as file:
        for (x, y, z), (b, g, r) in zip(points, colors):
            file.write(f"v {x:.4f} {y:.4f} {z:.4f} {r / 255:.3f} {g / 255:.3f} {b / 255:.3f}\n")


# TODO 1: detectar keypoints y calcular sus descriptores SIFT (igual que detect_features de la clase 9).
# Devuelve (keypoints, descriptors).
def detect_features(img):
    # --- TO DO ---
    keypoints, descriptors = [], None
    # sift = cv2.SIFT.create()
    # keypoints, descriptors = sift.detectAndCompute(...)
    # Nota: SIFT trabaja con la imagen en gris
    return keypoints, descriptors


# TODO 2: emparejar los descriptores de desc1 con los de desc2, con el ratio test (igual que match_features de la
# clase 9): se acepta el vecino más cercano solo si distancia_1 < ratio * distancia_2.
# Devuelve la lista de cv2.DMatch (queryIdx = fila de desc1, trainIdx = fila de desc2).
def match_features(desc1, desc2, ratio):
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    # --- TO DO ---
    matches = []
    # knn = matcher.knnMatch(...)
    # Nota: cada knn[i] tiene los 2 vecinos más cercanos (cv2.DMatch), ordenados, y la distancia está en .distance
    return matches


# TODO 3: estimar la matriz esencial E del par de cámaras inicial con RANSAC.
# Devuelve (E, mask). mask es la segunda salida de findEssentialMat: 1 en inliers y 0 en el resto.
def estimate_essential(points1, points2, K):
    # --- TO DO ---
    E, mask = None, None
    # E, mask = cv2.findEssentialMat(...)
    # Nota: método cv2.RANSAC, probabilidad 0.999, umbral 1.0 pixels y 1000 iteraciones como máximo
    return E, mask


# TODO 4: obtener la pose (R, t) de la segunda cámara respecto a la primera a partir de E.
# Devuelve (R, t, mask).
def estimate_relative_pose(E, points1, points2, K, mask):
    # --- TO DO ---
    R, t = None, None
    # _, R, t, mask = cv2.recoverPose(...)
    # Nota: pasar mask=mask para que solo use los emparejamientos que RANSAC ha dado por buenos en el TODO 3
    return R, t, mask


# TODO 5: triangular los puntos emparejados entre dos cámaras con pose (R1, t1) y (R2, t2).
# Devuelve un array N x 3 float64 con los puntos 3D (en el sistema del mundo).
def triangulate(points1, points2, K, R1, t1, R2, t2):
    # matrices de proyección de las dos cámaras: P = K·[R | t]
    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
    # --- TO DO ---
    points_4d = np.zeros((4, 0))
    # points_4d = cv2.triangulatePoints(...)
    # Nota: recibe los puntos como 2 x N (points1.T)

    # triangulatePoints da los puntos en coordenadas homogéneas (X, Y, Z, W), 4 x N: se pasan a 3D (X / W, Y / W, Z / W)
    return (points_4d[:3] / points_4d[3]).T


# TODO 6: comprobar qué puntos 3D son buenos vistos desde una cámara (R, t): tienen que quedar delante de la cámara
# (Z > 0 en el sistema de la cámara) y su reproyección tiene que estar a menos de MAX_REPROJ_ERROR pixels del
# punto 2D observado.
# Devuelve un array de bool, True en los puntos buenos.
def check_points(points_3d, points_2d, K, R, t):
    # --- TO DO ---
    good = np.zeros(len(points_3d), bool)
    # z = ...                                       # Z de cada punto en el sistema de la cámara: R·X + t
    # rvec, _ = cv2.Rodrigues(R)                    # projectPoints necesita la rotación como vector
    # projected, _ = cv2.projectPoints(...)
    # error = ...                                   # distancia entre projected.reshape(-1, 2) y points_2d
    # good = (z > 0) & (error < MAX_REPROJ_ERROR)
    # Nota: points_3d @ R.T + t.reshape(1, 3) aplica R·X + t a todos los puntos a la vez
    # Nota: np.linalg.norm(..., axis=1) calcula la norma de cada fila
    return good


# TODO 7: buscar las correspondencias 2D-3D de la vista nueva emparejando sus descriptores con los de los puntos
# del mapa (cada punto 3D guarda el descriptor de la última vista en la que se ha visto).
# Devuelve (object_points, image_points, matches): puntos 3D (N x 3), sus puntos 2D en la vista nueva (N x 2) y los
# cv2.DMatch usados (queryIdx = índice del punto 3D, trainIdx = keypoint de la vista nueva).
def find_2d3d(points_3d, map_descriptors, kp_new, desc_new):
    # --- TO DO ---
    matches = []
    object_points, image_points = [], []
    # matches = match_features(...)
    # Nota: ratio = 0.8
    # Pista: recorrer matches y guardar en object_points el punto 3D (points_3d[m.queryIdx]) y en image_points el
    # punto 2D de la vista nueva (kp_new[m.trainIdx].pt)
    return np.float64(object_points).reshape(-1, 3), np.float64(image_points).reshape(-1, 2), matches


# TODO 8: calcular la pose de la vista nueva con solvePnPRansac.
# Devuelve (ok, R, t, inliers): inliers es la lista de posiciones (en object_points) que RANSAC da por buenas.
def estimate_pose_pnp(object_points, image_points, K):
    if len(object_points) < 6:
        return False, None, None, []
    # --- TO DO ---
    ok, rvec, tvec, inliers = False, None, None, None
    # ok, rvec, tvec, inliers = cv2.solvePnPRansac(..., None, iterationsCount=1000, reprojectionError=MAX_REPROJ_ERROR,
    #                                              confidence=0.999)
    # Nota: None porque las imágenes ya no tienen distorsión, 1000 iteraciones, MAX_REPROJ_ERROR el umbral de RANSAC
    #       (en pixels) y 0.999 la confianza
    if not ok or inliers is None:
        return False, None, None, []
    R, _ = cv2.Rodrigues(rvec)          # de vector de rotación a matriz 3 x 3
    return True, R, tvec.reshape(3, 1), inliers.ravel().tolist()


# Triangula los emparejamientos entre las vistas a y b y añade al mapa los puntos buenos (TODO 5 y TODO 6).
# Devuelve los emparejamientos que se han añadido.
def add_points(a, b, matches, K, images, keypoints, descriptors, poses, point_ids, points_3d, colors, map_descriptors):
    MIN_ANGLE = 1.0             # ángulo mínimo (en grados) entre los dos rayos de un punto triangulado
    if not matches:
        return []
    points_a = np.float64([keypoints[a][m.queryIdx].pt for m in matches])
    points_b = np.float64([keypoints[b][m.trainIdx].pt for m in matches])
    (Ra, ta), (Rb, tb) = poses[a], poses[b]
    new_points = triangulate(points_a, points_b, K, Ra, ta, Rb, tb)
    if len(new_points) != len(matches):
        return []
    good = check_points(new_points, points_a, K, Ra, ta) & check_points(new_points, points_b, K, Rb, tb)
    good &= triangulation_angle(new_points, Ra, ta, Rb, tb) > MIN_ANGLE
    added = []
    for i in np.where(good)[0]:
        m = matches[i]
        point_ids[a][m.queryIdx] = len(points_3d)
        point_ids[b][m.trainIdx] = len(points_3d)
        points_3d.append(new_points[i])
        x, y = points_a[i].astype(int)
        colors.append(images[a][y, x])
        map_descriptors.append(descriptors[b][m.trainIdx])
        added.append(m)
    return added


# Muestra el mapa en el visor: los puntos nuevos (desde first_new) y la última cámara en amarillo, el resto de
# cámaras en gris
def show_map(viewer, points_3d, colors, poses, first_new, last_camera):
    CAMERA_SIZE = 0.2           # tamaño de las cámaras en el visor
    display = np.array(colors, np.uint8).reshape(-1, 3)
    display[first_new:] = (0, 255, 255)
    viewer.set_points(np.array(points_3d).reshape(-1, 3), display)
    cameras = [(R, t, (0, 255, 255) if i == last_camera else (200, 200, 200))
               for i, (R, t) in enumerate(p for p in poses if p is not None)]
    viewer.set_cameras(cameras, CAMERA_SIZE)


#### 1. LEEMOS PARAMETROS
if len(sys.argv) != 2:
    print("Usage: path_to_data_folder", file=sys.stderr)
    print("Folder must contain the images (.jpg or .png, in order) and calibration.yml", file=sys.stderr)
    sys.exit(-1)
folder = sys.argv[1]
calibration_file = f"{folder}/calibration.yml"


#### 2. LEEMOS CALIBRACION E IMAGENES
calib = load_calibration(calibration_file)
if calib is None:
    print(f"Cannot read {calibration_file}", file=sys.stderr)
    sys.exit(-1)
K, D = calib
images = read_images(folder)
if len(images) < 3:
    print(f"Need at least 3 images in {folder}", file=sys.stderr)
    sys.exit(-1)
print(f"{len(images)} images {images[0].shape[1]}x{images[0].shape[0]}")


#### 3. QUITAMOS LA DISTORSION
images = [cv2.undistort(img, K, D) for img in images]


#### 4. KEYPOINTS Y DESCRIPTORES DE TODAS LAS IMAGENES (TODO 1)
keypoints, descriptors = [], []
for img in images:
    kp, desc = detect_features(img)
    keypoints.append(kp)
    descriptors.append(desc)
if not keypoints[0]:
    print("No keypoints (is TODO 1 done?)", file=sys.stderr)
    sys.exit(-1)

# Datos de la reconstrucción:
#   poses[i]        : (R, t) de la vista i, del mundo a la cámara (X_cam = R·X + t). None si aún no se conoce.
#   point_ids[i]    : para cada keypoint de la vista i, el índice de su punto 3D (-1 si no tiene)
#   points_3d       : puntos 3D del mapa, con su color (colors) y su descriptor (map_descriptors)
poses = [None] * len(images)
point_ids = [np.full(len(kp), -1, int) for kp in keypoints]
points_3d, colors, map_descriptors = [], [], []


#### 5. PAR INICIAL (vistas 0 y 1)
# 5.1 emparejamientos (TODO 2)
matches = match_features(descriptors[0], descriptors[1], 0.8)       # ratio = 0.8
if not matches:
    print("No matches (is TODO 2 done?)", file=sys.stderr)
    sys.exit(-1)
points1 = np.float64([keypoints[0][m.queryIdx].pt for m in matches]).reshape(-1, 2)
points2 = np.float64([keypoints[1][m.trainIdx].pt for m in matches]).reshape(-1, 2)

# 5.2 matriz esencial (TODO 3)
E, mask = estimate_essential(points1, points2, K)
if E is None or E.shape != (3, 3):
    print("E is empty (is TODO 3 done?)", file=sys.stderr)
    sys.exit(-1)

# 5.3 pose de la vista 1 respecto a la 0 (TODO 4). La vista 0 es el origen del mundo.
R, t, mask = estimate_relative_pose(E, points1, points2, K, mask)
if R is None:
    print("R is empty (is TODO 4 done?)", file=sys.stderr)
    sys.exit(-1)
poses[0] = (np.eye(3), np.zeros((3, 1)))
poses[1] = (R, t.reshape(3, 1))

# 5.4 triangulamos los emparejamientos buenos (TODO 5 y TODO 6)
inliers = [m for m, ok in zip(matches, mask.ravel()) if ok]
added = add_points(0, 1, inliers, K, images, keypoints, descriptors, poses, point_ids, points_3d, colors,
                   map_descriptors)
print(f"View 1: matches {len(matches)}, inliers {len(inliers)}, points 3D {len(added)}")
if not added:
    print("No 3D points (are TODO 5 and TODO 6 done?)", file=sys.stderr)
    sys.exit(-1)

# 5.5 mostramos el resultado
canvas = draw_matches(images[0], keypoints[0], images[1], keypoints[1], matches,
                      [(0, 255, 0) if ok else (0, 0, 255) for ok in mask.ravel()])
put_lines(canvas, ["Initial pair (views 0 and 1)", "green: inliers of E (RANSAC + in front of both cameras)",
                   "red: outliers", "[space] next   [ESC] exit"])
cv2.imshow("matches", canvas)
viewer = Viewer3D("3D", 2)
show_map(viewer, points_3d, colors, poses, 0, 1)
running = wait_next(viewer)


#### 6. RESTO DE VISTAS, UNA A UNA
for i in range(2, len(images)):
    if not running:
        break
    first_new = len(points_3d)

    # 6.1 correspondencias 2D-3D con los puntos del mapa (TODO 7)
    object_points, image_points, map_matches = find_2d3d(points_3d, np.float32(map_descriptors), keypoints[i],
                                                         descriptors[i])

    # 6.2 pose de la vista nueva (TODO 8)
    ok, R, t, pnp_inliers = estimate_pose_pnp(object_points, image_points, K)
    if not ok:
        print(f"View {i}: cannot estimate the pose ({len(object_points)} 2D-3D correspondences). Stop.")
        break
    poses[i] = (R, t)

    # 6.3 los puntos 3D que se ven en la vista nueva amplían su track y guardan su descriptor más reciente
    for j in pnp_inliers:
        m = map_matches[j]
        point_ids[i][m.trainIdx] = m.queryIdx
        map_descriptors[m.queryIdx] = descriptors[i][m.trainIdx]

    # 6.4 triangulamos los emparejamientos con la vista anterior que aún no tienen punto 3D
    matches = match_features(descriptors[i - 1], descriptors[i], 0.8)  # ratio = 0.8
    free = [m for m in matches if point_ids[i - 1][m.queryIdx] < 0 and point_ids[i][m.trainIdx] < 0]
    added = add_points(i - 1, i, free, K, images, keypoints, descriptors, poses, point_ids, points_3d, colors,
                       map_descriptors)
    print(f"View {i}: 2D-3D {len(object_points)}, PnP inliers {len(pnp_inliers)}, new points {len(added)}, "
          f"total {len(points_3d)}")

    # 6.5 mostramos el resultado
    canvas = draw_matches(images[i - 1], keypoints[i - 1], images[i], keypoints[i], added,
                          [(0, 255, 255)] * len(added))
    width = images[i - 1].shape[1]
    for j, m in enumerate(map_matches):
        x, y = keypoints[i][m.trainIdx].pt
        color = (0, 255, 0) if j in pnp_inliers else (0, 0, 255)
        cv2.circle(canvas, (int(x) + width, int(y)), 4, color, cv2.FILLED, cv2.LINE_AA)
    put_lines(canvas, [f"Views {i - 1} and {i}", "dots: 2D-3D matches with the map (green: PnP inliers, red: outliers)",
                       "yellow: new points triangulated with the previous view", "[space] next   [ESC] exit"])
    cv2.imshow("matches", canvas)
    show_map(viewer, points_3d, colors, poses, first_new, i)
    running = wait_next(viewer)


#### 7. RESULTADO FINAL
print(f"Reconstruction: {sum(p is not None for p in poses)} cameras, {len(points_3d)} points")
if running:
    cv2.putText(canvas, "Done:  [s] save sfm.obj   [ESC] exit", (10, canvas.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)
    cv2.imshow("matches", canvas)
    show_map(viewer, points_3d, colors, poses, len(points_3d), -1)
key = 0
while running and key != 27:
    viewer.render()
    key = cv2.waitKey(30)
    if key == ord("r"):
        viewer.reset_view()
    if key == ord("s"):
        write_obj("sfm.obj", points_3d, colors)
        print(f"Saved sfm.obj ({len(points_3d)} points)")
cv2.destroyAllWindows()
