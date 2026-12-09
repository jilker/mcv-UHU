import sys

import numpy as np
import open3d as o3d


# Shows the stages, (name, geometries), one after another in the same window. [SPACE] next stage (closes after the
# last), [ESC] close. Camera-like view (Y down, Z forward) framing the central 98 % of points, so far outliers do not
# shrink the scene.
def show_stages(stages, points, window):
    current = 0
    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(window, 1024, 768):
        print("Cannot open the 3D viewer", file=sys.stderr)
        return
    for geometry in stages[current][1]:
        vis.add_geometry(geometry)
    vis.get_render_option().point_size = 1.5

    points = np.asarray(points)
    low, high = np.percentile(points, [1, 99], axis=0)
    view = vis.get_view_control()
    view.set_lookat((low + high) / 2)
    view.set_up([0, -1, 0])
    view.set_front([0, 0, -1])
    view.set_zoom(0.6 * np.linalg.norm(high - low) / np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    print(f"Stage: {stages[current][0]}")

    def next_stage(vis):
        nonlocal current
        if current == len(stages) - 1:
            vis.close()
            return False
        current += 1
        vis.clear_geometries()
        for geometry in stages[current][1]:
            vis.add_geometry(geometry, reset_bounding_box=False)    # keep the view
        print(f"Stage: {stages[current][0]}")
        return True

    vis.register_key_callback(ord(" "), next_stage)
    vis.run()
    vis.destroy_window()
