#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "carving_viewer.hpp"   // ventanas de OpenCV y visor 3D de Open3D

const double GRID_HALF_SIZE = 0.15;     // medio lado (en metros) del cubo de voxeles
const int GRID_RESOLUTION = 160;        // numero de voxeles por lado del cubo

// Vistas (nombre de sus imagenes y pose)
struct View {
    std::string name;
    cv::Matx33d R;
    cv::Vec3d T;
};

// Lee la calibracion: K, tamano de imagen y pose de cada vista
bool loadCalibration(const std::string &path, cv::Matx33d &K, cv::Size &size, std::vector<View> &views)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    cv::Mat k;
    fs["cameraMatrix"] >> k;
    fs["imageWidth"] >> size.width;
    fs["imageHeight"] >> size.height;
    for (const cv::FileNode &node : fs["views"]) {
        View view;
        cv::Mat r, t;
        node["name"] >> view.name;
        node["R"] >> r;
        node["T"] >> t;
        view.R = cv::Matx33d(r);
        view.T = cv::Vec3d(t);
        views.push_back(view);
    }
    if (k.empty() || views.empty()) return false;
    K = cv::Matx33d(k);
    return true;
}

// Índice del voxel (i, j, k) dentro del vector de voxeles
int voxelIndex(int i, int j, int k)
{
    return (i * GRID_RESOLUTION + j) * GRID_RESOLUTION + k;
}

// TODO 1: calcular centros de la rejilla de voxeles.
// El voxel set es un cubo de GRID_RESOLUTION x GRID_RESOLUTION x GRID_RESOLUTION voxeles entre
// -GRID_HALF_SIZE y GRID_HALF_SIZE en X, Y y Z.
// El voxel (i, j, k) va en el indice voxelIndex(i, j, k).
// Devuelve los centros, y en voxelSize el lado de un voxel.
std::vector<cv::Point3d> makeGrid(double &voxelSize)
{
    voxelSize = 2 * GRID_HALF_SIZE / GRID_RESOLUTION;
    std::vector<cv::Point3d> centers(GRID_RESOLUTION * GRID_RESOLUTION * GRID_RESOLUTION);
    // --- TO DO ---
    // for (int i = 0; i < GRID_RESOLUTION; i++) {
    //     for (int j = 0; j < GRID_RESOLUTION; j++) {
    //         for (int k = 0; k < GRID_RESOLUTION; k++) {
    //             centers[voxelIndex(i, j, k)] = cv::Point3d(...);
    //         }
    //     }
    // }
    // Nota: en cada coordenada, el centro del voxel está a +0.5 voxeles de la esquina
    return centers;
}

// TODO 2: proyectar los centros de los voxeles en la imagen de una vista con cv::projectPoints.
// Sin distorsion. Devuelve los pixels (con decimales), en el mismo orden que centers.
std::vector<cv::Point2d> projectCenters(const std::vector<cv::Point3d> &centers, const cv::Matx33d &cameraMatrix,
                                         const View &view)
{
    std::vector<cv::Point2d> pixels;
    // --- TO DO ---
    // cv::Vec3d rvec;
    // cv::Rodrigues(...); // transformar matriz de rotacion 3x3 a vector Rodrigues
    // cv::projectPoints(...);
    // Nota: rotacion y traslacion se obtienen de view
    // Nota: asumimos que no hay distorsion, los coeficientes se pasan como cv::noArray()
    return pixels;
}

// TODO 3: tallar con la silueta de una vista. Un voxel se queda si su centro proyecta dentro de la imagen y sobre la
// mascara (pixel > 0). Modifica occupied (1 = voxel ocupado).
void carve(std::vector<uint8_t> &occupied, const std::vector<cv::Point2d> &pixels, const cv::Mat &mask)
{
    for (size_t i = 0; i < pixels.size(); i++) {
        if (!occupied[i]) continue; // ya está borrado
        // --- TO DO ---
        // int u = ..., v = ...;       // pixel mas cercano (std::round)
        // bool inside = ...;
        // if (...) occupied[i] = 0;
        // Nota: la mascara se lee con mask.at<uchar>(v, u)
    }
}

int main(int argc, char *argv[])
{

    //// 1. LEEMOS PARAMETROS
    if (argc != 2) {
        std::cerr << "Usage: path_to_data_folder" << std::endl;
        std::cerr << "Folder must contain calibration.yml, masks/img_XXXX.png and images/img_XXXX.jpg" << std::endl;
        return -1;
    }
    std::string folder = argv[1];


    //// 2. LEEMOS CALIBRACION.
    cv::Matx33d K;
    cv::Size size;
    std::vector<View> allViews, views;
    if (!loadCalibration(folder + "/calibration.yml", K, size, allViews)) {
        std::cerr << "Cannot read " << folder << "/calibration.yml" << std::endl;
        return -1;
    }
    for (const View &view : allViews)
        if (std::filesystem::exists(folder + "/images/" + view.name + ".jpg")) views.push_back(view);
    if (views.empty()) {
        std::cerr << "No photos in " << folder << "/images" << std::endl;
        return -1;
    }
    std::cout << views.size() << " views with photo, images " << size.width << "x" << size.height << std::endl;


    //// 3. CREAR REJILLA DE VOXELES (TODO 1)
    double voxelSize = 0;
    std::vector<cv::Point3d> centers = makeGrid(voxelSize);
    std::vector<uint8_t> occupied(centers.size(), 1);
    std::cout << "Grid: " << centers.size() << " voxels of " << voxelSize * 1000 << " mm" << std::endl;


    //// 4. TALLADO, VISTA A VISTA (TODO 2 y 3)
    CarvingViewer viewer(K, size, GRID_RESOLUTION, GRID_HALF_SIZE);
    for (size_t i = 0; i < views.size(); i++) {

        // 4.1 LEEMOS DATOS DE LA VISTA
        const View &view = views[i];
        cv::Mat photo = cv::imread(folder + "/images/" + view.name + ".jpg", cv::IMREAD_COLOR);
        cv::Mat mask = cv::imread(folder + "/masks/" + view.name + ".png", cv::IMREAD_GRAYSCALE);
        std::string label = "view " + std::to_string(i + 1) + "/" + std::to_string(views.size()) + " (" + view.name +
                            ")";

        // 4.2 ACTUALIZAMOS VISOR
        viewer.showView(photo, mask, view.R, view.T, label);
        if (!viewer.waitSpace("carve")) return 0;

        // 4.3 PROYECTAR CENTROS Y TALLAR
        carve(occupied, projectCenters(centers, K, view), mask);

        // 4.4 ACTUALIZAR VISOR
        int count = 0;
        for (uint8_t o : occupied) count += o;
        std::cout << label << ": " << count << " voxels" << std::endl;
        viewer.showVoxels(occupied);
        if (i + 1 < views.size() && !viewer.waitSpace("next view")) return 0;
    }

    //// 5. GUARDAMOS RESULTADO
    int count = saveVoxels(occupied, GRID_RESOLUTION, GRID_HALF_SIZE, "visual_hull.ply");
    std::cout << "Visual hull saved in visual_hull.ply (" << count << " voxels)" << std::endl;
    viewer.waitEsc("done");
    return 0;
}
