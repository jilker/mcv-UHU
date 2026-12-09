#pragma once

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "open3d_local.hpp"

using GeometryList = std::vector<std::shared_ptr<const open3d::geometry::Geometry>>;

// Shows one step in its own window. [SPACE] toggles before/after, [ESC] closes.
// Camera-like view (Y down, Z forward) framing the central 98 % of the points of the first "before" cloud.
inline void showStep(const std::string &name, const GeometryList &before, const GeometryList &after)
{
    open3d::visualization::VisualizerWithKeyCallback vis;
    if (!vis.CreateVisualizerWindow(name + "  [SPACE] before/after", 1024, 768)) {
        std::cerr << "Cannot open the 3D viewer" << std::endl;
        return;
    }
    for (const auto &geometry : before) vis.AddGeometry(geometry);
    vis.GetRenderOption().point_size_ = 2.0;

    const auto &points = std::static_pointer_cast<const open3d::geometry::PointCloud>(before[0])->points_;
    Eigen::Vector3d low, high, min, max;
    for (int axis = 0; axis < 3; axis++) {
        std::vector<double> values;
        for (const Eigen::Vector3d &p : points) values.push_back(p[axis]);
        std::sort(values.begin(), values.end());
        low[axis] = values[values.size() / 100];
        high[axis] = values[values.size() * 99 / 100];
        min[axis] = values.front();
        max[axis] = values.back();
    }
    open3d::visualization::ViewControl &view = vis.GetViewControl();
    view.SetLookat((low + high) / 2);
    view.SetUp(Eigen::Vector3d(0, -1, 0));
    view.SetFront(Eigen::Vector3d(0, 0, -1));
    view.SetZoom(0.6 * (high - low).norm() / (max - min).norm());

    bool showingAfter = false;
    vis.RegisterKeyCallback(' ', [&](open3d::visualization::Visualizer *v) {
        showingAfter = !showingAfter;
        v->ClearGeometries();
        for (const auto &geometry : showingAfter ? after : before) v->AddGeometry(geometry, false);  // keep the view
        std::cout << name << ": " << (showingAfter ? "after" : "before") << std::endl;
        return true;
    });
    vis.Run();
    vis.DestroyVisualizerWindow();
}
