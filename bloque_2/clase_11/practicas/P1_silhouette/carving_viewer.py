# Carving viewer: OpenCV window with photo and mask, Open3D window with the voxels and the current camera.
# occupied: resolution^3 values (1 = occupied), voxel (i, j, k) at (i * resolution + j) * resolution + k,
# voxel (0, 0, 0) has its corner at (-half_size, -half_size, -half_size).
import open3d_local  # noqa: F401  (before open3d and cv2)
import cv2
import numpy as np
import open3d as o3d

WIDTH, HEIGHT = 1024, 768   # 3D viewer size
MAX_WINDOW_WIDTH = 1024     # OpenCV window, in pixels


class CarvingViewer:
    def __init__(self, K, size, resolution, half_size):
        self.K, self.size, self.n, self.half_size = K, size, resolution, half_size
        self.voxel_size = 2 * half_size / resolution
        self.R, self.T = np.eye(3), np.zeros(3)         # current view pose
        self.image, self.label = None, ""               # current photo and mask, and its text
        self.first = True
        self.pressed = 0
        self.grid, self.edges, self.lines = None, None, o3d.geometry.LineSet()
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window("visual hull", WIDTH, HEIGHT)
        self.show_voxels(np.ones(self.n ** 3, np.uint8))  # full grid
        self.vis.register_key_callback(ord(" "), lambda vis: self._press(ord(" ")))
        self.vis.register_key_callback(ord("C"), lambda vis: self._press(ord("c")))

    # Shows photo and mask of a view and draws its camera. Pose: X_camera = R * X_object + T
    def show_view(self, photo, mask, R, T, label):
        self.image = fit_to_screen(np.hstack([photo, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
        self.label = label
        self.R, self.T = R, T
        self._camera_lines()
        if not self.first:
            self.vis.update_geometry(self.lines)
        else:                                           # initial viewpoint: first camera
            self.first = False
            self.vis.add_geometry(self.lines)
            center, up = -R.T @ T, -R.T @ np.array([0.0, 1.0, 0.0])
            view_control = self.vis.get_view_control()
            view_control.set_lookat([0, 0, 0])
            view_control.set_front(center / np.linalg.norm(center))
            view_control.set_up(up)
            view_control.set_zoom(0.7)

    def show_voxels(self, occupied):
        first = self.grid is None                       # first time: fit the view to the grid
        if not first:
            self.vis.remove_geometry(self.grid, reset_bounding_box=False)
            self.vis.remove_geometry(self.edges, reset_bounding_box=False)
        self._surface_voxel_grid(occupied)
        self.vis.add_geometry(self.grid, reset_bounding_box=first)
        self.vis.add_geometry(self.edges, reset_bounding_box=False)

    # True on [SPACE], False on [ESC] or closed window
    def wait_space(self, action):
        return self._wait_key("[SPACE] " + action, True)

    def wait_esc(self, text):
        self._wait_key(text + ", [ESC] exit", False)

    def close(self):
        self.vis.destroy_window()
        cv2.destroyAllWindows()

    # Event loop of both windows (instead of vis.run()). [C] looks through the current camera
    def _wait_key(self, action, space):
        canvas = self.image.copy()
        cv2.putText(canvas, f"{self.label}: {action}, [C] look through camera", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)
        cv2.imshow("view", canvas)
        self.pressed = 0
        while self.vis.poll_events():
            key = cv2.waitKey(10)
            if key < 0:
                key = self.pressed                      # key pressed in the 3D viewer
            self.pressed = 0
            if key in (ord("c"), ord("C")):
                self._view_from_camera()
            elif key == ord(" ") and space:
                return True
            elif key == 27:
                return False
        return False

    def _press(self, key):
        self.pressed = key
        return False

    # Only surface voxels (faster), colored by height, plus their edges
    def _surface_voxel_grid(self, occupied):
        n = self.n
        occupied = np.asarray(occupied, bool).reshape(n, n, n)
        padded = np.pad(occupied, 1)
        interior = occupied.copy()
        for axis in range(3):
            for shift in (-1, 1):
                interior &= np.roll(padded, shift, axis)[1:-1, 1:-1, 1:-1]
        index = np.argwhere(occupied & ~interior)
        levels = np.clip(255 * (np.arange(n) + 0.5) / n, 0, 255).astype(np.uint8).reshape(-1, 1)
        colors = cv2.applyColorMap(levels, cv2.COLORMAP_VIRIDIS).reshape(-1, 3)[:, ::-1] / 255.0  # viridis, by height
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector((index + 0.5) * self.voxel_size - self.half_size))
        cloud.colors = o3d.utility.Vector3dVector(colors[index[:, 2]])
        low, high = np.full(3, -self.half_size), np.full(3, self.half_size)
        self.grid = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(cloud, self.voxel_size, low, high)
        self.edges = self._voxel_edges(index)

    # Edges of the given voxels as a LineSet, each shared edge once
    def _voxel_edges(self, index):
        n = self.n + 1
        i, j, k = index.T
        pairs = []
        for a, b in [((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
                     ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
                     ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1))]:
            pairs.append(np.stack([((i + a[0]) * n + j + a[1]) * n + k + a[2],
                                   ((i + b[0]) * n + j + b[1]) * n + k + b[2]], 1))
        pairs = np.unique(np.vstack(pairs), axis=0)
        nodes, lines = np.unique(pairs, return_inverse=True)
        corners = np.stack(np.unravel_index(nodes, (n, n, n)), 1) * self.voxel_size - self.half_size
        edges = o3d.geometry.LineSet(o3d.utility.Vector3dVector(corners),
                                     o3d.utility.Vector2iVector(lines.reshape(-1, 2)))
        edges.paint_uniform_color([0.15, 0.15, 0.15])
        return edges

    # Camera frustum (5 cm deep) in object coordinates
    def _camera_lines(self):
        w, h = self.size
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ np.linalg.inv(self.K).T * 0.05
        points = np.vstack([np.zeros(3), corners])
        self.lines.points = o3d.utility.Vector3dVector((points - self.T) @ self.R)
        self.lines.lines = o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
        self.lines.paint_uniform_color([0.9, 0.1, 0.1])

    # [C]: view through the current camera (K scaled to the viewer size)
    def _view_from_camera(self):
        K, (w, h) = self.K, self.size
        scale = HEIGHT / h
        params = o3d.camera.PinholeCameraParameters()
        params.intrinsic = o3d.camera.PinholeCameraIntrinsic(WIDTH, HEIGHT, K[0, 0] * scale, K[1, 1] * scale,
                                                             (WIDTH - 1) / 2 + (K[0, 2] - (w - 1) / 2) * scale,
                                                             (HEIGHT - 1) / 2 + (K[1, 2] - (h - 1) / 2) * scale)
        extrinsic = np.eye(4)
        extrinsic[:3, :3], extrinsic[:3, 3] = self.R, self.T
        params.extrinsic = extrinsic
        self.vis.get_view_control().convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)


def fit_to_screen(img):
    scale = MAX_WINDOW_WIDTH / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img


# Saves the occupied voxels (e.g. .ply), returns how many
def save_voxels(occupied, resolution, half_size, path):
    voxel_size = 2 * half_size / resolution
    index = np.argwhere(np.asarray(occupied, bool).reshape((resolution,) * 3))
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector((index + 0.5) * voxel_size - half_size))
    cloud.paint_uniform_color([0.5, 0.5, 0.5])
    low, high = np.full(3, -half_size), np.full(3, half_size)
    grid = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(cloud, voxel_size, low, high)
    o3d.io.write_voxel_grid(path, grid)
    return len(index)
