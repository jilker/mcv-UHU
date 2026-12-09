#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "open3d_local.hpp"     // Open3D descargado (en lugar de open3d/Open3D.h)
#include "step_viewer.hpp"

using PointCloudPtr = std::shared_ptr<open3d::geometry::PointCloud>;

double robustDiagonal(const std::vector<Eigen::Vector3d> &points)
{
    Eigen::Vector3d low, high;
    for (int axis = 0; axis < 3; axis++) {
        std::vector<double> values;
        for (const Eigen::Vector3d &p : points) values.push_back(p[axis]);
        std::sort(values.begin(), values.end());
        low[axis] = values[values.size() / 100];
        high[axis] = values[values.size() * 99 / 100];
    }
    return (high - low).norm();
}

// TODO 1: filtro estadístico (SOR, Statistical Outlier Removal). Para cada punto se calcula la distancia media a sus
// neighbors vecinos más cercanos. Se quitan los puntos cuya distancia media supera la media de todos los puntos en
// más de stdRatio desviaciones típicas.
// Devuelve (inliers, outliers): los puntos que se quedan y los que se quitan, cada uno en una nube.
std::pair<PointCloudPtr, PointCloudPtr> statisticalFilter(const open3d::geometry::PointCloud &cloud)
{
    const int neighbors = 20;
    const double stdRatio = 2.0;
    auto inliers = std::make_shared<open3d::geometry::PointCloud>();
    auto outliers = std::make_shared<open3d::geometry::PointCloud>();
    // --- TO DO ---
    std::vector<size_t> index;                      // los índices de los puntos que se quedan
    // std::tie(std::ignore, index) = cloud.RemoveStatisticalOutliers(...);
    inliers = cloud.SelectByIndex(index);
    outliers = cloud.SelectByIndex(index, true);
    return {inliers, outliers};
}

// TODO 2: filtro por radio (ROR, Radius Outlier Removal). Se quitan los puntos que tienen menos de minPoints vecinos
// dentro de una esfera de radio radius.
// Devuelve (inliers, outliers), como statisticalFilter.
std::pair<PointCloudPtr, PointCloudPtr> radiusFilter(const open3d::geometry::PointCloud &cloud, int minPoints,
                                                     double radius)
{
    auto inliers = std::make_shared<open3d::geometry::PointCloud>();
    auto outliers = std::make_shared<open3d::geometry::PointCloud>();
    // --- TO DO ---
    // igual que statisticalFilter, con cloud.RemoveRadiusOutliers(...)
    return {inliers, outliers};
}

// TODO 3: submuestrear la nube con una rejilla de vóxeles de lado voxelSize: los puntos que caen en el mismo vóxel se
// sustituyen por su media. Usar VoxelDownSample.
// Devuelve la nube submuestreada.
PointCloudPtr downsample(const open3d::geometry::PointCloud &cloud, double voxelSize)
{
    auto down = std::make_shared<open3d::geometry::PointCloud>();
    // --- TO DO ---
    // down = cloud....(voxelSize);
    return down;
}

int main(int argc, char *argv[])
{

    //// 1. LEEMOS PARAMETROS
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: path_to_point_cloud (.ply, .pcd...) [ror_min_points, default 64]" << std::endl;
        return -1;
    }
    int rorPoints = argc == 3 ? std::atoi(argv[2]) : 64;    // ROR: vecinos mínimos dentro de la esfera


    //// 2. LEEMOS LA NUBE DE PUNTOS
    auto cloud = std::make_shared<open3d::geometry::PointCloud>();
    if (!open3d::io::ReadPointCloud(argv[1], *cloud) || !cloud->HasPoints()) {
        std::cerr << "Cannot read " << argv[1] << std::endl;
        return -1;
    }
    double diagonal = robustDiagonal(cloud->points_);


    //// 3. FILTRO ESTADISTICO, SOR (TODO 1)
    auto [sorInliers, sorOutliers] = statisticalFilter(*cloud);
    if (!sorInliers->HasPoints()) {
        std::cerr << "No inliers (is TODO 1 done?)" << std::endl;
        return -1;
    }
    std::printf("Statistical outlier removal: %zu inliers, %zu outliers\n", sorInliers->points_.size(),
                sorOutliers->points_.size());
    sorOutliers->PaintUniformColor({1, 0, 0});
    showStep("SOR", {sorInliers, sorOutliers}, {sorInliers});


    //// 4. FILTRO POR RADIO, ROR (TODO 2), sobre lo que deja el SOR
    double radius = 0.005 * diagonal;                       // radio de la esfera
    auto [rorInliers, rorOutliers] = radiusFilter(*sorInliers, rorPoints, radius);
    if (!rorInliers->HasPoints()) {
        std::cerr << "No inliers (is TODO 2 done?)" << std::endl;
        return -1;
    }
    std::printf("Radius outlier removal (%d points, radius %.4f): %zu inliers, %zu outliers\n", rorPoints, radius,
                rorInliers->points_.size(), rorOutliers->points_.size());
    rorOutliers->PaintUniformColor({1, 0, 0});
    showStep("ROR", {rorInliers, rorOutliers}, {rorInliers});


    //// 5. SUBMUESTREO POR VOXELES (TODO 3), sobre la nube ya sin ruido
    double voxelSize = 0.003 * diagonal;                    // lado del vóxel
    PointCloudPtr down = downsample(*rorInliers, voxelSize);
    if (!down->HasPoints()) {
        std::cerr << "Empty point cloud (is TODO 3 done?)" << std::endl;
        return -1;
    }
    std::printf("Voxel downsampling (voxel size %.4f): %zu points\n", voxelSize, down->points_.size());
    showStep("DOWNSAMPLING", {rorInliers}, {down});

    return 0;
}
