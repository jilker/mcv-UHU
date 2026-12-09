# Generates the synthetic data of the structured light practice (column Gray code).
#
# Scene: a 3D model in front of a wall, seen by a calibrated camera and projector. Open3D raycasting gives, for each
# camera pixel, the scene point it sees, the projector column that lights it and whether it is in shadow.
#
# Usage: python3 generar_datos.py [model] [output_dir]
#   model: BunnyMesh, ArmadilloMesh, KnotMesh, FlightHelmetModel, MonkeyModel, AvocadoModel (Open3D samples,
#          downloaded the first time) or a mesh path. Default: all samples. Textured meshes give color photos
#   output_dir: default clase_11/data/p2_structured_light/<model>
# Output:
#   white.png                           projector all white
#   gray_00.png .. gray_08.png          bit k of the column Gray code (00 is the most significant)
#   gray_00_inv.png .. gray_08_inv.png  inverted patterns
#   calibration.yml                     camera and projector (K, distortion, size), R, T (X_proj = R X_cam + T)
# Then a 3D viewer shows the scene and the projected pattern. [SPACE] next pattern, [Q] quit
import os
import subprocess
import sys

import open3d_local  # noqa: F401  (sets up the downloaded Open3D, must go before open3d and cv2)
import cv2
import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
# Open3D samples: (dataset, rotation around Y in degrees so that the model faces the camera)
MODELS = {"BunnyMesh": (o3d.data.BunnyMesh, 20), "ArmadilloMesh": (o3d.data.ArmadilloMesh, 200),
          "KnotMesh": (o3d.data.KnotMesh, 20), "FlightHelmetModel": (o3d.data.FlightHelmetModel, 20),
          "MonkeyModel": (o3d.data.MonkeyModel, 20), "AvocadoModel": (o3d.data.AvocadoModel, 20)}
# No model: run again with each sample model
if len(sys.argv) == 1:
    for name in MODELS:
        subprocess.run([sys.executable, os.path.abspath(__file__), name], check=True)
    sys.exit()
model_name = sys.argv[1]
yaw = 20
if model_name in MODELS:
    dataset, yaw = MODELS[model_name]
    model_path = dataset(data_root=os.path.join(open3d_local.TOOLS, "open3d_data")).path
else:
    model_path = model_name
    model_name = os.path.splitext(os.path.basename(model_path))[0]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "data", "p2_structured_light", model_name)
rng = np.random.default_rng(0)

# Camera and projector (9 bits for 512 columns). Units: meters
# Each projector column covers about 2.3 camera pixels, so the finest stripe (bit 8) is still resolved
W, H = 1024, 768
K = np.array([[1280.0, 0, 512], [0, 1280.0, 384], [0, 0, 1]])
PW, PH, NBITS = 512, 384, 9
Kp = np.array([[550.0, 0, 256], [0, 550.0, 192], [0, 0, 1]])
SS = 3                                              # supersampling: SS x SS rays per pixel
TEXTURE_BRIGHTNESS = 0.6                            # mean texture brightness (0 to 1)
# projector 25 cm right of the camera, rotated 12 degrees toward the scene
ang = np.radians(12)
R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
C_p = np.array([0.25, 0.0, 0.0])                    # projector center in the camera frame
T = -R @ C_p

# 45 cm model at 1.2 m, wall at 1.55 m. Rotated 180 degrees around X (meshes are Y up, the camera is Y down)
model = o3d.io.read_triangle_mesh(model_path, enable_post_processing=True)    # with its textures
if not model.has_triangles():
    sys.exit(f"Cannot read the mesh {model_path}")
os.makedirs(OUT, exist_ok=True)
box = model.get_axis_aligned_bounding_box()
model.translate(-box.get_center())
model.scale(0.45 / max(box.get_extent()), center=(0, 0, 0))
model.rotate(o3d.geometry.get_rotation_matrix_from_xyz((np.pi, np.radians(yaw), 0)), center=(0, 0, 0))
model.translate((0, 0, 1.2))
wall = o3d.geometry.TriangleMesh.create_box(2.0, 1.6, 0.01).translate((-1.0, -0.8, 1.55))
scene = o3d.t.geometry.RaycastingScene()
for mesh in (model, wall):
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

# Camera rays, SS x SS per pixel, as an (H·SS) x (W·SS) image. Pixel centers at integer coordinates (OpenCV)
offsets = (np.arange(SS) + 0.5) / SS - 0.5
u, v = np.meshgrid(np.repeat(np.arange(W, dtype=float), SS) + np.tile(offsets, W),
                   np.repeat(np.arange(H, dtype=float), SS) + np.tile(offsets, H))
d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
d /= np.linalg.norm(d, axis=1, keepdims=True)
hit_cam = scene.cast_rays(o3d.core.Tensor(np.hstack([np.zeros_like(d), d]).astype(np.float32)))
dist = hit_cam["t_hit"].numpy().copy()
hit = np.isfinite(dist)
X = d * np.where(hit, dist, 0)[:, None]
normal = hit_cam["primitive_normals"].numpy().copy()
normal *= np.where(np.sum(normal * d, 1) > 0, -1, 1)[:, None]      # normal toward the camera
is_wall = hit_cam["geometry_ids"].numpy() == 1

# Projector column that lights each point, and whether the projector sees it (shadow)
Xp = X @ R.T + T
up = Kp[0, 0] * Xp[:, 0] / Xp[:, 2] + Kp[0, 2]
vp = Kp[1, 1] * Xp[:, 1] / Xp[:, 2] + Kp[1, 2]
to_p = C_p - X
to_p /= np.maximum(np.linalg.norm(to_p, axis=1), 1e-9)[:, None]
blocked = np.isfinite(scene.cast_rays(o3d.core.Tensor(np.hstack([X + 1e-4 * to_p, to_p]).astype(np.float32)))
                      ["t_hit"].numpy())
column = np.round(up).astype(int)
lit = hit & ~blocked & (Xp[:, 2] > 0) & (column >= 0) & (column < PW) & (vp >= -0.5) & (vp < PH - 0.5)
column = np.clip(column, 0, PW - 1)
shade = np.clip(np.sum(normal * to_p, 1), 0, 1)
variation = 0.9 + 0.1 * rng.random(len(X))           # small surface color variations
albedo = (np.where(is_wall, 0.6, 0.8) * variation)[:, None]


# Texture color (BGR, 0 to 1) at barycentric coordinates (a, b) of the given triangles
def texture_color(mesh, triangles, barycentric):
    uvs = np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)[triangles]
    a, b = barycentric[:, :1], barycentric[:, 1:]
    uv = (1 - a - b) * uvs[:, 0] + a * uvs[:, 1] + b * uvs[:, 2]
    material = np.asarray(mesh.triangle_material_ids)[triangles] if mesh.has_triangle_material_ids() else 0
    color = np.zeros((len(triangles), 3))
    for m, image in enumerate(mesh.textures):
        image = np.asarray(image)
        if image.ndim == 2:
            image = np.dstack([image] * 3)
        th, tw = image.shape[:2]
        selected = material == m
        x = (uv[selected, 0] % 1 * tw).astype(int) % tw          # % 1: the texture repeats outside [0, 1]
        y = (uv[selected, 1] % 1 * th).astype(int) % th
        color[selected] = image[y, x, 2::-1] / 255.0              # RGB to BGR
    return color


# Textured models: each model point takes its texture color (3 channels)
if model.has_textures():
    on_model = hit & ~is_wall
    albedo = np.repeat(albedo, 3, axis=1)
    albedo[on_model] = variation[on_model, None] * texture_color(
        model, hit_cam["primitive_ids"].numpy()[on_model], hit_cam["primitive_uvs"].numpy()[on_model])
    # many textures are dark: scale them to a mean brightness of TEXTURE_BRIGHTNESS
    albedo[on_model] = np.clip(albedo[on_model] * TEXTURE_BRIGHTNESS / max(albedo[on_model].mean(), 1e-9), 0, 1)
# Open3D tensors still alive at exit are reported as leaks and the script fails. hit_cam is deleted, the arrays
# taken from it are copies (.numpy() shares the tensor memory)
del hit_cam


# Camera photo of a pattern (0 or 1 per point): average of the pixel rays, ambient light, slight blur and noise
# albedo has 1 channel (gray) or 3 (color). The photo is always BGR, like a real camera
def photo(pattern):
    img = albedo * (0.08 + 0.8 * shade * lit * pattern)[:, None]
    img = np.where(hit[:, None], img, 0.02).reshape(H, SS, W, SS, -1).mean(axis=(1, 3))
    img = cv2.GaussianBlur(img, (0, 0), 0.6)                 # drops the channel axis if there is only one
    img += rng.normal(0, 0.01, img.shape)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


# Patterns (name, file, value 0 or 1 of each projector column): white, then each Gray code bit and its inverse
gray_columns = np.arange(PW) ^ (np.arange(PW) >> 1)
patterns = [("white", "white", np.ones(PW, int))]
for k in range(NBITS):
    bit = (gray_columns >> (NBITS - 1 - k)) & 1
    patterns += [(f"bit {k}", f"gray_{k:02d}", bit), (f"bit {k} inverse", f"gray_{k:02d}_inv", 1 - bit)]
photos = []
for name, file, pattern in patterns:
    photos.append(photo(pattern[column]))
    cv2.imwrite(f"{OUT}/{file}.png", photos[-1])

# Same format as previous classes (camera as in class 10, R and T as in class 9). No distortion
fs = cv2.FileStorage(f"{OUT}/calibration.yml", cv2.FILE_STORAGE_WRITE)
fs.write("imageWidth", W)
fs.write("imageHeight", H)
fs.write("cameraMatrix", K)
fs.write("distCoeffs", np.zeros((1, 5)))
fs.write("projectorWidth", PW)
fs.write("projectorHeight", PH)
fs.write("projectorMatrix", Kp)
fs.write("projectorDistCoeffs", np.zeros((1, 5)))
fs.write("R", R)
fs.write("T", T.reshape(3, 1))
fs.release()
print(f"Data saved in {os.path.normpath(OUT)}: {lit.mean() * 100:.0f} % of the image lit, "
      f"{(hit & blocked).mean() * 100:.0f} % in shadow")


# Viewer: model and wall with the projected pattern, camera (green) and projector (red) with their images, also
# shown in the "projector" and "camera" windows. [SPACE] next pattern, [Q] or [ESC] quit.
# The pattern is a projected texture (texture coordinate = projector pixel), triangles in shadow use a dark texture.
# Textured models project the camera photo from the camera instead (the viewer draws one texture per triangle).
def texture(image):
    rgb = np.dstack([image] * 3) if image.ndim == 2 else image[..., ::-1]
    return o3d.geometry.Image(np.ascontiguousarray(rgb))


def projector_image(pattern):
    return np.tile((pattern * 255).astype(np.uint8), (PH, 1))


# Viewing pyramid of a camera or projector (X_device = Rd X + Td), image plane at distance size.
# Returns (plane, pyramid lines)
def device(Kd, w, h, Rd, Td, size, color):
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) - 0.5
    corners = np.stack([(corners[:, 0] - Kd[0, 2]) / Kd[0, 0], (corners[:, 1] - Kd[1, 2]) / Kd[1, 1], np.ones(4)], 1)
    corners = (corners * size - Td) @ Rd                # to the camera frame: Rd^T (X_d - Td)
    center = -Rd.T @ Td
    plane = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(corners),
                                      o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]]))
    plane.triangle_uvs = o3d.utility.Vector2dVector([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1],
                                                     [0, 0], [1, 1], [1, 0], [0, 0], [0, 1], [1, 1]])
    plane.triangle_material_ids = o3d.utility.IntVector([0, 0, 0, 0])
    lines = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([center, corners])),
                                 o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3], [0, 4],
                                                             [1, 2], [2, 3], [3, 4], [4, 1]]))
    lines.paint_uniform_color(color)
    return plane, lines


# 1 cm wall grid: shadows are drawn per triangle and would look blocky with big triangles
nx, ny = 200, 160
gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, nx + 1), np.linspace(-0.8, 0.8, ny + 1))
index = np.arange(gx.size).reshape(ny + 1, nx + 1)
a, b, c, d = (index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel())
wall_grid = o3d.geometry.TriangleMesh(
    o3d.utility.Vector3dVector(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.55)], 1)),
    o3d.utility.Vector3iVector(np.vstack([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])))
scene_mesh = model + wall_grid
scene_mesh.compute_vertex_normals()
vertices = np.asarray(scene_mesh.vertices)
triangles = np.asarray(scene_mesh.triangles)


# Texture coordinates that project an image from a device (X_device = Rd X + Td): the pixel of each vertex.
# Material 0 if the device sees the triangle, 1 if not
def project_texture(Kd, w, h, Rd, Td):
    Vd = vertices @ Rd.T + Td
    uv = np.stack([(Kd[0, 0] * Vd[:, 0] / Vd[:, 2] + Kd[0, 2] + 0.5) / w,
                   (Kd[1, 1] * Vd[:, 1] / Vd[:, 2] + Kd[1, 2] + 0.5) / h], 1)
    to_d = -Rd.T @ Td - vertices
    to_d /= np.linalg.norm(to_d, axis=1, keepdims=True)
    rays = np.hstack([vertices + 1e-3 * to_d, to_d]).astype(np.float32)
    blocked = np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
    seen = ~blocked & (Vd[:, 2] > 0) & (uv >= 0).all(axis=1) & (uv <= 1).all(axis=1)
    scene_mesh.triangle_uvs = o3d.utility.Vector2dVector(uv[triangles].reshape(-1, 2))
    scene_mesh.triangle_material_ids = o3d.utility.IntVector(
        np.where(seen[triangles].sum(axis=1) >= 2, 0, 1).astype(np.int32))


textured = model.has_textures()
if textured:
    project_texture(K, W, H, np.eye(3), np.zeros(3))
else:
    project_texture(Kp, PW, PH, R, T)
dark = texture(np.full((2, 2), 40, np.uint8))

camera_plane, camera_lines = device(K, W, H, np.eye(3), np.zeros(3), 0.15, [0, 0.6, 0])
projector_plane, projector_lines = device(Kp, PW, PH, R, T, 0.15, [0.9, 0.2, 0])


def show_pattern(i):
    name, _, pattern = patterns[i]
    image = texture(projector_image(pattern))
    scene_mesh.textures = [texture(photos[i]) if textured else image, dark]
    projector_plane.textures = [image]
    camera_plane.textures = [texture(photos[i])]
    cv2.imshow("projector", projector_image(pattern))
    cv2.imshow("camera", cv2.resize(photos[i], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    print(f"Pattern: {name}")


current = 0
show_pattern(current)
vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window("scene: [SPACE] next pattern", 1024, 768)
for geometry in (scene_mesh, camera_plane, camera_lines, projector_plane, projector_lines):
    vis.add_geometry(geometry)
vis.get_render_option().mesh_show_back_face = True


def next_pattern(vis):
    global current
    if current == len(patterns) - 1:
        vis.close()
        return False
    current += 1
    show_pattern(current)
    for geometry in (scene_mesh, camera_plane, projector_plane):
        vis.update_geometry(geometry)
    vis.update_renderer()
    return True


vis.register_key_callback(ord(" "), next_pattern)
view = vis.get_view_control()
view.set_lookat([0.1, 0, 0.8])
view.set_up([0, -1, 0])
view.set_front([0.7, -0.4, -0.6])
view.set_zoom(0.45)
# Instead of vis.run(), so the OpenCV windows and keys are also handled
while vis.poll_events():
    key = cv2.waitKey(10)
    if key == ord(" "):
        next_pattern(vis)
    elif key in (27, ord("q")):
        vis.close()
vis.destroy_window()
cv2.destroyAllWindows()
