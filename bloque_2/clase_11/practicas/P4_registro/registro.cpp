#include <algorithm>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "open3d_local.hpp"     // Open3D descargado (en lugar de open3d/Open3D.h)
#include "stages_viewer.hpp"

namespace reg = open3d::pipelines::registration;
using PointCloudPtr = std::shared_ptr<open3d::geometry::PointCloud>;

// Copia de source movida con transformation y pintada de amarillo, con target en azul
GeometryList aligned(const open3d::geometry::PointCloud &source, const open3d::geometry::PointCloud &target,
                     const Eigen::Matrix4d &transformation)
{
    auto sourceView = std::make_shared<open3d::geometry::PointCloud>(source);
    auto targetView = std::make_shared<open3d::geometry::PointCloud>(target);
    sourceView->Transform(transformation);
    sourceView->PaintUniformColor({1, 0.706, 0});
    targetView->PaintUniformColor({0, 0.651, 0.929});
    return {sourceView, targetView};
}

void printResult(const std::string &name, const reg::RegistrationResult &result)
{
    std::printf("%s: fitness %.3f, inlier RMSE %.4f, %zu correspondences\n", name.c_str(), result.fitness_,
                result.inlier_rmse_, result.correspondence_set_.size());
}

// TODO 1: preparar una nube para el registro global: submuestrearla con vóxeles de lado voxelSize, estimar sus
// normales (vecindad de radio normalRadius*voxelSize y como mucho 30 vecinos) y calcular el descriptor FPFH de cada
// punto (vecindad de radio fpfhRadius*voxelSize y como mucho 100 vecinos).
// Devuelve (down, fpfh): la nube submuestreada y sus descriptores.
std::pair<PointCloudPtr, std::shared_ptr<reg::Feature>> preprocess(const open3d::geometry::PointCloud &cloud,
                                                                   double voxelSize)
{
    const double normalRadius = 2;
    const double fpfhRadius = 5;
    auto down = std::make_shared<open3d::geometry::PointCloud>();
    auto fpfh = std::make_shared<reg::Feature>();
    // --- TO DO ---
    // down = ...;                                     // como en la P3
    // down->EstimateNormals(open3d::geometry::KDTreeSearchParamHybrid(..., ...));      // radio, vecinos
    // fpfh = reg::ComputeFPFHFeature(*down, ...);     // misma clase de vecindad que las normales
    return {down, fpfh};
}

// TODO 2: registro global con RANSAC, emparejando los puntos de las dos nubes por su descriptor FPFH. Valores:
//   mutual_filter = true, with_scaling = false, ransac_n = 3
//   parada: 100000 iteraciones o confianza 0.999
// Devuelve el RegistrationResult (transformation_ lleva source sobre target).
reg::RegistrationResult globalRegistration(const open3d::geometry::PointCloud &sourceDown,
                                           const open3d::geometry::PointCloud &targetDown,
                                           const reg::Feature &sourceFpfh, const reg::Feature &targetFpfh,
                                           double voxelSize)
{
    const double ransacDistance = 1.5;
    double distance = ransacDistance * voxelSize;                       // distancia máxima entre parejas
    reg::CorrespondenceCheckerBasedOnEdgeLength edgeLength(0.9);        // comprobaciones que descartan pronto
    reg::CorrespondenceCheckerBasedOnDistance pointDistance(distance);  // las parejas malas
    reg::RegistrationResult result;
    // --- TO DO ---
    // result = reg::RegistrationRANSACBasedOnFeatureMatching(
    //         sourceDown, targetDown, sourceFpfh, targetFpfh, ..., distance,    // mutual_filter, distancia máxima
    //         reg::TransformationEstimationPointToPoint(...), ...,              // with_scaling, ransac_n
    //         {edgeLength, pointDistance}, reg::RANSACConvergenceCriteria(...)); // max_iteration, confidence
    return result;
}

// TODO 3: refinar el registro con ICP, con las nubes completas y empezando en init. Valores:
//   distancia máxima entre parejas: icpDistance*voxelSize
//   estimación: TransformationEstimationPointToPlane() (punto a plano, usa las normales de target)
// Devuelve el RegistrationResult.
reg::RegistrationResult refineIcp(const open3d::geometry::PointCloud &source,
                                  const open3d::geometry::PointCloud &target, const Eigen::Matrix4d &init,
                                  double voxelSize)
{
    const double icpDistance = 0.4;
    reg::RegistrationResult result;
    // --- TO DO ---
    // result = reg::RegistrationICP(source, target, ..., init, reg::TransformationEstimation...());
    return result;
}

// TODO 4: malla de Poisson de la nube. Valores:
//   profundidad del octree: depth
//   después, quitar los vértices con densidad menor que el cuantil densityQuantile de las densidades
//   (std::nth_element y RemoveVerticesByMask)
// Devuelve la malla.
std::shared_ptr<open3d::geometry::TriangleMesh> poissonMesh(const open3d::geometry::PointCloud &cloud)
{
    const int depth = 9;                    // hasta 2^9 celdas por lado
    const double densityQuantile = 0.05;    // se quita el 5 % de los vértices con menos puntos alrededor
    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    // --- TO DO ---
    // std::vector<double> densities;                  // una densidad por vértice
    // std::tie(mesh, densities) = open3d::geometry::TriangleMesh::CreateFromPointCloudPoisson(...);
    // umbral: el valor que deja por debajo el densityQuantile de las densidades (std::nth_element en una copia)
    // std::vector<bool> remove(...);                  // true en los vértices que se quitan
    // mesh->RemoveVerticesByMask(remove);
    return mesh;
}

int main(int argc, char *argv[])
{

    //// 1. LEEMOS PARAMETROS
    std::string sourceFile, targetFile;
    if (argc == 1) {
        // nubes de ejemplo de Open3D (se descargan la primera vez)
        open3d::data::DemoICPPointClouds demo(OPEN3D_DATA_DIR);
        sourceFile = demo.GetPaths(0);
        targetFile = demo.GetPaths(1);
    } else if (argc == 3) {
        sourceFile = argv[1];
        targetFile = argv[2];
    } else {
        std::cerr << "Usage: [source_point_cloud target_point_cloud] (without arguments: Open3D demo point clouds)"
                  << std::endl;
        return -1;
    }


    //// 2. LEEMOS LAS NUBES
    auto source = std::make_shared<open3d::geometry::PointCloud>();
    auto target = std::make_shared<open3d::geometry::PointCloud>();
    if (!open3d::io::ReadPointCloud(sourceFile, *source) || !open3d::io::ReadPointCloud(targetFile, *target) ||
        !source->HasPoints() || !target->HasPoints()) {
        std::cerr << "Cannot read " << sourceFile << " or " << targetFile << std::endl;
        return -1;
    }
    for (const PointCloudPtr &cloud : {source, target}) {
        if (!cloud->HasNormals()) cloud->EstimateNormals();
    }
    double voxelSize = 0.015 * (target->GetMaxBound() - target->GetMinBound()).norm();
    std::printf("Source: %zu points, target: %zu points, voxel size %.4f\n", source->points_.size(),
                target->points_.size(), voxelSize);
    open3d::utility::random::Seed(0);


    //// 3. NORMALES Y DESCRIPTORES FPFH (TODO 1)
    auto [sourceDown, sourceFpfh] = preprocess(*source, voxelSize);
    auto [targetDown, targetFpfh] = preprocess(*target, voxelSize);
    if (!sourceDown->HasPoints() || sourceFpfh->Num() == 0) {
        std::cerr << "No points or no FPFH features (is TODO 1 done?)" << std::endl;
        return -1;
    }
    std::printf("Downsampled: source %zu points, target %zu points, FPFH with %zu values per point\n",
                sourceDown->points_.size(), targetDown->points_.size(), sourceFpfh->Dimension());
    printResult("Initial alignment", reg::EvaluateRegistration(*sourceDown, *targetDown, 1.5 * voxelSize));


    //// 4. REGISTRO GLOBAL CON RANSAC (TODO 2)
    reg::RegistrationResult ransac = globalRegistration(*sourceDown, *targetDown, *sourceFpfh, *targetFpfh, voxelSize);
    if (ransac.fitness_ == 0) {
        std::cerr << "Empty registration (is TODO 2 done?)" << std::endl;
        return -1;
    }
    printResult("Global registration (RANSAC)", ransac);


    //// 5. REFINADO CON ICP (TODO 3)
    reg::RegistrationResult icp = refineIcp(*source, *target, ransac.transformation_, voxelSize);
    if (icp.fitness_ == 0) {
        std::cerr << "Empty registration (is TODO 3 done?)" << std::endl;
        return -1;
    }
    printResult("ICP refinement", icp);
    printResult("ICP without global registration", refineIcp(*source, *target, Eigen::Matrix4d::Identity(), voxelSize));
    std::cout << "Transformation (source to target):" << std::endl << icp.transformation_ << std::endl;


    //// 6. NUBE UNIDA Y MALLA DE POISSON (TODO 4)
    open3d::geometry::PointCloud sourceAligned = *source;
    sourceAligned.Transform(icp.transformation_);
    auto merged = std::make_shared<open3d::geometry::PointCloud>(sourceAligned + *target);
    auto mesh = poissonMesh(*merged);
    if (!mesh->HasTriangles()) {
        std::cerr << "Empty mesh (is TODO 4 done?)" << std::endl;
        return -1;
    }
    mesh->ComputeVertexNormals();
    std::printf("Merged point cloud: %zu points. Poisson mesh: %zu vertices, %zu triangles\n",
                merged->points_.size(), mesh->vertices_.size(), mesh->triangles_.size());


    //// 7. RESULTADOS
    std::vector<Stage> stages = {{"RAW", aligned(*source, *target, Eigen::Matrix4d::Identity())},
                                 {"GLOBAL ALIGNMENT", aligned(*source, *target, ransac.transformation_)},
                                 {"ICP", aligned(*source, *target, icp.transformation_)},
                                 {"POISSON", {mesh}}};
    std::vector<Eigen::Vector3d> points = source->points_;
    points.insert(points.end(), target->points_.begin(), target->points_.end());
    showStages(stages, points, "registration  [SPACE] next stage");

    return 0;
}
