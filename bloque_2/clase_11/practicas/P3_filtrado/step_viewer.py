import sys

import numpy as np
import open3d as o3d


# Shows one step in its own window. [SPACE] toggles before/after, [ESC] closes.
# Camera-like view (Y down, Z forward) framing the central 98 % of the points of the first "before" cloud.
def show_step(name, before, after):
    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(f"{name}  [SPACE] before/after", 1024, 768):
        print("Cannot open the 3D viewer", file=sys.stderr)
        return
    for geometry in before:
        vis.add_geometry(geometry)
    vis.get_render_option().point_size = 2.0

    points = np.asarray(before[0].points)
    low, high = np.percentile(points, [1, 99], axis=0)
    view = vis.get_view_control()
    view.set_lookat((low + high) / 2)
    view.set_up([0, -1, 0])
    view.set_front([0, 0, -1])
    view.set_zoom(0.6 * np.linalg.norm(high - low) / np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    showing_after = False

    def toggle(vis):
        nonlocal showing_after
        showing_after = not showing_after
        vis.clear_geometries()
        for geometry in after if showing_after else before:
            vis.add_geometry(geometry, reset_bounding_box=False)    # keep the view
        print(f"{name}: {'after' if showing_after else 'before'}")
        return True

    vis.register_key_callback(ord(" "), toggle)
    vis.run()
    vis.destroy_window()
