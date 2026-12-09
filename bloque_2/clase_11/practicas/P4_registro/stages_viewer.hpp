#pragma once

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "open3d_local.hpp"

using GeometryList = std::vector<std::shared_ptr<const open3d::geometry::Geometry>>;

// Name and geometries of one stage
struct Stage {
    std::string name;
    GeometryList geometries;
};

// Shows the stages one after another in the same window. [SPACE] next stage (closes after the last), [ESC] close.
// Camera-like view (Y down, Z forward) framing the central 98 % of points, so far outliers do not shrink the scene.
inline void showStages(const std::vector<Stage> &stages, const std::vector<Eigen::Vector3d> &points,
                       const std::string &window)
{
    size_t current = 0;
    open3d::visualization::VisualizerWithKeyCallback vis;
    if (!vis.CreateVisualizerWindow(window, 1024, 768)) {
        std::cerr << "Cannot open the 3D viewer" << std::endl;
        return;
    }
    for (const auto &geometry : stages[current].geometries) vis.AddGeometry(geometry);
    vis.GetRenderOption().point_size_ = 1.5;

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
    std::cout << "Stage: " << stages[current].name << std::endl;

    vis.RegisterKeyCallback(' ', [&](open3d::visualization::Visualizer *v) {
        if (current == stages.size() - 1) {
            v->Close();
            return false;
        }
        current++;
        v->ClearGeometries();
        for (const auto &geometry : stages[current].geometries) v->AddGeometry(geometry, false);  // keep the view
        std::cout << "Stage: " << stages[current].name << std::endl;
        return true;
    });
    vis.Run();
    vis.DestroyVisualizerWindow();
}
