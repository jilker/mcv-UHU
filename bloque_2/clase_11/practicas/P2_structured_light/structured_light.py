import sys

import open3d_local  # noqa: F401  (prepara el Open3D descargado: tiene que ir antes que open3d y que cv2)
import cv2
import numpy as np
import open3d as o3d


# Lee la calibración de la cámara y del proyector (asumimos sin distorsión).
# X_proyector = R · X_camara + T
# projector_size: tamaño del proyector. num_bits: bits del código Gray para numerar todas sus columnas
# Devuelve (K, Kp, R, T, projector_size, num_bits), o None si no se ha podido leer.
def load_calibration(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        return None
    K = fs.getNode("cameraMatrix").mat()
    Kp = fs.getNode("projectorMatrix").mat()
    R = fs.getNode("R").mat()
    T = fs.getNode("T").mat()
    projector_size = (int(fs.getNode("projectorWidth").real()), int(fs.getNode("projectorHeight").real()))
    fs.release()
    if K is None or Kp is None or R is None or T is None or min(projector_size) <= 0:
        return None
    num_bits = int(np.ceil(np.log2(projector_size[0])))
    return K, Kp, R, T.ravel(), projector_size, num_bits


# lee las imagenes
# Devuelve (white, patterns), o None si falta alguna.
def read_images(folder, num_bits):
    white = cv2.imread(f"{folder}/white.png", cv2.IMREAD_COLOR)    # imagen totalmente iluminada
    patterns = []
    for k in range(num_bits):
        img = cv2.imread(f"{folder}/gray_{k:02d}.png", cv2.IMREAD_COLOR)        # patron k
        inv = cv2.imread(f"{folder}/gray_{k:02d}_inv.png", cv2.IMREAD_COLOR)    # patron k invertido
        patterns.append((img, inv))
    if white is None or any(img is None or inv is None for img, inv in patterns):
        return None
    return white, patterns


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# Reduce las imágenes para que quepan en la pantalla
def fit_to_screen(img):
    MAX_WINDOW_WIDTH = 1024     # ancho máximo (en pixels) de las ventanas de OpenCV
    scale = MAX_WINDOW_WIDTH / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img


# Muestra las fotos de la cámara
def show_patterns(white, patterns):
    frames = [(white, "white")]
    for k, (img, inv) in enumerate(patterns):
        frames += [(img, f"bit {k}"), (inv, f"bit {k} inverse")]
    for camera, name in frames:
        canvas = fit_to_screen(camera).copy()          # copia: putText no tiene que pintar en la foto
        cv2.putText(canvas, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("camera", canvas)
        if cv2.waitKey(0) == 27:
            break
    cv2.destroyWindow("camera")


# Pinta la columna del proyector de cada pixel con un mapa de color
def draw_columns(column, mask, num_columns):
    vis = cv2.applyColorMap((column * 255 // max(num_columns - 1, 1)).astype(np.uint8), cv2.COLORMAP_JET)
    vis[~mask] = 0
    return vis


# Muestra la máscara, las columnas y la nube de puntos
def show_results(mask, columns, cloud):
    cv2.imshow("mask", fit_to_screen(mask.astype(np.uint8) * 255))
    cv2.imshow("columns", fit_to_screen(columns))
    points = np.asarray(cloud.points)
    low, high = np.percentile(points, [1, 99], axis=0)
    vis = o3d.visualization.Visualizer()
    vis.create_window("point cloud", 1024, 768)
    vis.add_geometry(cloud)
    vis.get_render_option().point_size = 1.5            # tamaño de los puntos (en pixels)
    view = vis.get_view_control()
    view.set_lookat((low + high) / 2)
    view.set_up([0, -1, 0])
    view.set_front([0.3, -0.2, -1])
    view.set_zoom(0.6 * np.linalg.norm(high - low) / np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    while vis.poll_events() and cv2.waitKey(10) != 27:
        pass
    vis.destroy_window()
    cv2.destroyAllWindows()


# TODO 1: decodificar la columna del proyector que ilumina cada pixel.
# Cada pareja (patrón, inverso) da un bit del código Gray. 1 si el pixel está más iluminado en el patrón que en el inverso. El bit 0 es el más significativo. Para pasar de Gray a binario: b_0 = g_0 y b_k = b_(k-1) XOR g_k.
# Si en algún bit la diferencia entre patrón e inverso es menor que MIN_CONTRAST, el bit no es fiable (mask a False)
# Devuelve (column, mask): matriz H x W de int32 con la columna del proyector asociada, y matriz H x W de bool con True en los pixels decodificados
# y False en los descartados
def decode_gray(patterns):
    MIN_CONTRAST = 5            # diferencia mínima entre patrón e inverso (niveles de gris)

    h, w = patterns[0][0].shape
    column = np.zeros((h, w), np.int32)
    mask = np.zeros((h, w), bool)

    # Con numpy se procesan todos los pixels de la imagen de la cámara a la vez: cada variable es una matriz H x W
    # --- TO DO ---
    # Se recorren los bits del más significativo (k = 0) al menos significativo. En cada bit k:
    #   1. diferencia entre el patrón y el inverso en cada pixel
    #   2. si la diferencia (en valor absoluto) es menor que MIN_CONTRAST, el pixel se descarta
    #   3. bit Gray g_k: 1 si el pixel está más iluminado en el patrón que en el inverso, 0 si no
    #   4. bit binario b_k = b_(k-1) XOR g_k (para k = 0, b_0 = g_0)
    #   5. se añade b_k a la derecha de la columna: current_column = current_column · 2 + b_k
    # Ejemplo con 3 bits: Gray 110 da b_0 = 1, b_1 = 1 XOR 1 = 0, b_2 = 0 XOR 0 = 0, binario 100 = columna 4
    bit = np.zeros((h, w), np.int32)                    # b_(k-1): bit binario del paso anterior
    current_column = np.zeros((h, w), np.int32)         # columna decodificada con los bits vistos hasta ahora
    valid = np.ones((h, w), bool)                       # False si algún bit no tiene contraste suficiente
    for k in range(len(patterns)):
        img, inv = patterns[k]                          # patrón del bit k y patrón del bit k invertido
        # 1. diff = ...                                 # img - inv, restando en int32 (no en uint8)
        # 2. valid &= ...                               # poco contraste: False donde |diff| < MIN_CONTRAST
        # 3. gray_bit = ...                             # g_k: matriz de 0 y 1 (de bool a int: .astype(np.int32))
        # 4. bit = ...                                  # b_k (XOR en numpy: ^)
        # 5. current_column = ...
    column[valid] = current_column[valid]
    mask[valid] = True
    return column, mask


# TODO 2: rayo de la cámara que pasa por el pixel (u, v)
# El rayo pasa por el origen. Solo hay que definir su vector director, d = K^-1 · (u, v, 1).
# u y v son matrices H x W con las coordenadas de todos los pixels.
# Devuelve d (en el sistema de la cámara) de cada pixel: matriz H x W x 3.
def camera_ray(u, v, K):
    d = np.zeros(u.shape + (3,))
    # --- TO DO ---
    # d = ...
    # Nota: np.stack([u, v, np.ones_like(u)], axis=-1) es la matriz H x W x 3 con (u, v, 1) de cada pixel, y
    #       A @ M.T multiplica M por cada vector de A
    return d


# Plano de luz de la columna c del proyector, en el sistema de la cámara.
# En el sistema del proyector, los puntos de la columna c cumplen x / z = (c - cx_p) / fx_p, es decir n_p · X_p = 0
# con n_p = (1, 0, -(c - cx_p) / fx_p). Con X_p = R · X + T queda n_p · (R · X) + n_p · T = 0, que es el plano
# n · X + w = 0 con n = R^T · n_p y w = n_p · T.
# c es una matriz H x W con la columna de cada pixel.
# Devuelve el plano de cada pixel como (n_x, n_y, n_z, w): matriz H x W x 4.
def projector_plane(c, Kp, R, T):
    ones = np.ones(c.shape)
    n_p = np.stack([ones, 0 * ones, -(c - Kp[0, 2]) / Kp[0, 0]], axis=-1)    # normal en el sistema del proyector
    n = n_p @ R                                                             # normal en el sistema de la cámara
    w = n_p @ T
    return np.concatenate([n, w[..., None]], axis=-1)


# TODO 3: intersección del rayo X = lambda · d
# El plano viene definido por la normal n (3 primeras coordenadas) y la constante w (cuarta coordenada): n · X + w = 0.
# Sustituyendo X en el plano: lambda · (n · d) + w = 0, así que lambda = -w / (n · d).
# d y plane son matrices H x W x 3 y H x W x 4 (un rayo y un plano por pixel).
# Devuelve el punto X (en el sistema de la cámara) de cada pixel: matriz H x W x 3.
def intersect(d, plane):
    X = np.zeros(d.shape)
    # --- TO DO ---
    # n = ...                                       # normal del plano: sus tres primeras componentes
    # lam = ...                                     # producto escalar de cada pixel: np.sum(a * b, axis=-1)
    # X = ...                                       # lam[..., None] para multiplicar las 3 coordenadas de d
    return X


# Triangula cada pixel (u, v) de la máscara: intersección (TODO 3) del rayo de la cámara (TODO 2) con el plano de su
# columna del proyector.
# Devuelve una matriz H x W x 3 con el punto 3D de cada pixel.
def triangulate(column, mask, K, Kp, R, T):
    h, w = mask.shape
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    d = camera_ray(u, v, K)
    plane = projector_plane(column, Kp, R, T)
    with np.errstate(divide="ignore", invalid="ignore"):    # fuera de la máscara puede haber divisiones por 0
        points = intersect(d, plane)
    points[~mask] = 0
    return points


#### 1. LEEMOS PARAMETROS
if len(sys.argv) != 2:
    print("Usage: path_to_data_folder", file=sys.stderr)
    print("Folder must contain white.png, gray_XX.png, gray_XX_inv.png and calibration.yml", file=sys.stderr)
    sys.exit(-1)
folder = sys.argv[1]
calibration_file = f"{folder}/calibration.yml"


#### 2. LEEMOS CALIBRACION E IMAGENES
calib = load_calibration(calibration_file)
if calib is None:
    print(f"Cannot read {calibration_file}", file=sys.stderr)
    sys.exit(-1)
K, Kp, R, T, projector_size, num_bits = calib
images = read_images(folder, num_bits)
if images is None:
    print(f"Cannot read the images in {folder}", file=sys.stderr)
    sys.exit(-1)
white, patterns = images                                # en color
print(f"{2 * num_bits + 1} images {white.shape[1]}x{white.shape[0]}, {num_bits} bits ({2 ** num_bits} columns)")


#### 3. CARGAMOS PATRONES
show_patterns(white, patterns)
# el código Gray se decodifica en gris
patterns_gray = [(to_gray(img), to_gray(inv)) for img, inv in patterns]


#### 4. DECODIFICAMOS PATRÓN GRAY (TODO 1)
column, mask = decode_gray(patterns_gray)
if not mask.any() or not column.any():
    print("Empty mask or all columns are 0 (is TODO 1 done?)", file=sys.stderr)
    sys.exit(-1)
print(f"Mask: {mask.mean() * 100:.0f} % of the pixels")


#### 5. CALCULAMOS PUNTOS 3D (TODO 2 y 3)
points = triangulate(column, mask, K, Kp, R, T)
if not points.any():
    print("No 3D points (are TODO 2 and 3 done?)", file=sys.stderr)
    sys.exit(-1)
# genera nube de puntos para Open3D
cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[mask]))
cloud.colors = o3d.utility.Vector3dVector(white[mask][:, ::-1] / 255.0)    # color del punto en white (BGR)
print(f"Point cloud: {len(cloud.points)} points")


#### 6. RESULTADOS: MASCARA, COLUMNAS Y NUBE DE PUNTOS
show_results(mask, draw_columns(column, mask, 2 ** num_bits), cloud)
