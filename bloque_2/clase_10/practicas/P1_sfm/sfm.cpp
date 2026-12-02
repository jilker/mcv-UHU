#include <opencv2/core.hpp>
#include <opencv2/features.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "viewer3d.hpp"

const double MAX_REPROJ_ERROR = 2.0;    // error de reproyección máximo (en pixels)

// Lee la calibración de la cámara
bool loadCalibration(const std::string &path, cv::Mat &K, cv::Mat &D)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    fs["cameraMatrix"] >> K;
    fs["distCoeffs"] >> D;
    return !K.empty() && !D.empty();
}

// Lee las imágenes de la carpeta (.jpg o .png), ordenadas por nombre
std::vector<cv::Mat> readImages(const std::string &folder)
{
    std::vector<cv::String> files, png;
    cv::glob(folder + "/*.jpg", files);
    cv::glob(folder + "/*.png", png);
    files.insert(files.end(), png.begin(), png.end());
    std::sort(files.begin(), files.end());
    std::vector<cv::Mat> images;
    for (const cv::String &f : files) {
        cv::Mat img = cv::imread(f);
        if (!img.empty()) images.push_back(img);
    }
    return images;
}

// Ángulo (en grados) entre los rayos que van desde los centros de las dos cámaras hasta cada punto 3D
std::vector<double> triangulationAngle(const std::vector<cv::Point3d> &points3D, const cv::Mat &R1, const cv::Mat &t1,
                                       const cv::Mat &R2, const cv::Mat &t2)
{
    cv::Mat c1 = -R1.t() * t1;                  // centro de la cámara: C = -R^T · t
    cv::Mat c2 = -R2.t() * t2;
    cv::Point3d center1(c1.at<double>(0), c1.at<double>(1), c1.at<double>(2));
    cv::Point3d center2(c2.at<double>(0), c2.at<double>(1), c2.at<double>(2));
    std::vector<double> angles;
    for (const cv::Point3d &p : points3D) {
        cv::Point3d ray1 = p - center1, ray2 = p - center2;
        double cos = ray1.dot(ray2) / (cv::norm(ray1) * cv::norm(ray2));
        angles.push_back(std::acos(std::max(-1.0, std::min(1.0, cos))) * 180 / CV_PI);
    }
    return angles;
}

// Dibuja los emparejamientos entre dos imágenes
cv::Mat drawMatches(const cv::Mat &img1, const std::vector<cv::KeyPoint> &kp1, const cv::Mat &img2,
                    const std::vector<cv::KeyPoint> &kp2, const std::vector<cv::DMatch> &matches,
                    const std::vector<cv::Scalar> &colors)
{
    cv::Mat canvas;
    cv::hconcat(img1, img2, canvas);
    for (size_t i = 0; i < matches.size(); i++) {
        cv::Point2f p1 = kp1[matches[i].queryIdx].pt;
        cv::Point2f p2 = kp2[matches[i].trainIdx].pt + cv::Point2f(img1.cols, 0);
        cv::line(canvas, p1, p2, colors[i], 1, cv::LINE_AA);
    }
    return canvas;
}

// Escribe varias líneas de texto sobre la imagen
void putLines(cv::Mat &img, const std::vector<std::string> &lines)
{
    for (size_t i = 0; i < lines.size(); i++)
        cv::putText(img, lines[i], cv::Point(10, 25 + 25 * (int)i), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 0), 2);
}

// Espera a que se pulse [espacio] (devuelve true) o [ESC] (devuelve false). Mientras, el visor 3D sigue activo.
bool waitNext(Viewer3D &viewer)
{
    while (true) {
        viewerRender(viewer);
        int key = cv::waitKey(30);
        if (key == 27) return false;
        if (key == ' ') return true;
        if (key == 'r') viewerResetView(viewer);
    }
}

// Guarda los puntos en formato OBJ
void writeObj(const std::string &path, const std::vector<cv::Point3d> &points, const std::vector<cv::Vec3b> &colors)
{
    std::ofstream file(path);
    for (size_t i = 0; i < points.size(); i++) {
        const cv::Point3d &p = points[i];
        const cv::Vec3b &c = colors[i];
        file << cv::format("v %.4f %.4f %.4f %.3f %.3f %.3f\n", p.x, p.y, p.z, c[2] / 255.0, c[1] / 255.0,
                           c[0] / 255.0);
    }
}



// TODO 1: detectar keypoints y calcular sus descriptores SIFT (igual que detectFeatures de la clase 9).
void detectFeatures(const cv::Mat &img, std::vector<cv::KeyPoint> &keypoints, cv::Mat &descriptors)
{
    // --- TO DO ---
    // cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
    // sift->detectAndCompute(...);
    // Nota: SIFT trabaja con la imagen en gris
}

// TODO 2: emparejar los descriptores de desc1 con los de desc2, con el ratio test (igual que matchFeatures de la
// clase 9): se acepta el vecino más cercano solo si distancia_1 < ratio * distancia_2.
// Devuelve los cv::DMatch (queryIdx = fila de desc1, trainIdx = fila de desc2).
std::vector<cv::DMatch> matchFeatures(const cv::Mat &desc1, const cv::Mat &desc2, double ratio)
{
    std::vector<cv::DMatch> matches;
    if (desc1.rows < 2 || desc2.rows < 2) return matches;
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> knn;   // knn[i] = los 2 vecinos más cercanos del descriptor i
    // --- TO DO ---
    // matcher.knnMatch(...);
    // Nota: cada knn[i] tiene los 2 vecinos más cercanos, ordenados, y la distancia está en .distance
    return matches;
}

// TODO 3: estimar la matriz esencial E del par de cámaras inicial con RANSAC.
// Devuelve E. mask es el último parámetro (de salida) de findEssentialMat: 1 en inliers y 0 en el resto.
cv::Mat estimateEssential(const std::vector<cv::Point2d> &points1, const std::vector<cv::Point2d> &points2,
                          const cv::Mat &K, cv::Mat &mask)
{
    // --- TO DO ---
    cv::Mat E;
    // E = cv::findEssentialMat(...);
    // Nota: método cv::RANSAC, probabilidad 0.999, umbral 1.0 pixels y 1000 iteraciones como máximo
    return E;
}

// TODO 4: obtener la pose (R, t) de la segunda cámara respecto a la primera a partir de E.
void estimateRelativePose(const cv::Mat &E, const std::vector<cv::Point2d> &points1,
                          const std::vector<cv::Point2d> &points2, const cv::Mat &K, cv::Mat &mask, cv::Mat &R,
                          cv::Mat &t)
{
    // --- TO DO ---
    // cv::recoverPose(...);
    // Nota: pasar mask para que solo use los emparejamientos que RANSAC ha dado por buenos en el TODO 3
}

// TODO 5: triangular los puntos emparejados entre dos cámaras con pose (R1, t1) y (R2, t2).
// Devuelve los puntos 3D (en el sistema del mundo).
std::vector<cv::Point3d> triangulate(const std::vector<cv::Point2d> &points1, const std::vector<cv::Point2d> &points2,
                                     const cv::Mat &K, const cv::Mat &R1, const cv::Mat &t1, const cv::Mat &R2,
                                     const cv::Mat &t2)
{
    // matrices de proyección de las dos cámaras: P = K·[R | t]
    cv::Mat Rt1, Rt2;
    cv::hconcat(R1, t1, Rt1);
    cv::hconcat(R2, t2, Rt2);
    cv::Mat P1 = K * Rt1;
    cv::Mat P2 = K * Rt2;
    // --- TO DO ---
    cv::Mat points4D;
    // cv::triangulatePoints(...);

    // triangulatePoints da los puntos en coordenadas homogéneas (X, Y, Z, W), 4 x N: se pasan a 3D (X / W, Y / W, Z / W)
    std::vector<cv::Point3d> points3D;
    if (!points4D.empty()) cv::convertPointsFromHomogeneous(points4D.t(), points3D);
    return points3D;
}

// TODO 6: comprobar qué puntos 3D son buenos vistos desde una cámara (R, t): tienen que quedar delante de la cámara
// (Z > 0 en el sistema de la cámara) y su reproyección tiene que estar a menos de MAX_REPROJ_ERROR pixels del
// punto 2D observado.
// Devuelve un bool por punto, true en los puntos buenos.
std::vector<bool> checkPoints(const std::vector<cv::Point3d> &points3D, const std::vector<cv::Point2d> &points2D,
                              const cv::Mat &K, const cv::Mat &R, const cv::Mat &t)
{
    std::vector<bool> good(points3D.size(), false);
    if (points3D.empty()) return good;
    // --- TO DO ---
    // cv::Mat rvec;
    // cv::Rodrigues(R, rvec);                      // projectPoints necesita la rotación como vector
    // std::vector<cv::Point2d> projected;
    // cv::projectPoints(...);
    // for (size_t i = 0; i < points3D.size(); i++) {
    //     cv::Mat point(cv::Vec3d(points3D[i].x, points3D[i].y, points3D[i].z));
    //     cv::Mat pointCam = ...;                  // punto en el sistema de la cámara: R·X + t
    //     double error = ...;                      // distancia entre projected[i] y points2D[i]
    //     good[i] = ...;                           // Z > 0 y error < MAX_REPROJ_ERROR
    // }
    return good;
}

// TODO 7: buscar las correspondencias 2D-3D de la vista nueva emparejando sus descriptores con los de los puntos
// del mapa (cada punto 3D guarda el descriptor de la última vista en la que se ha visto).
// Deja en objectPoints los puntos 3D, en imagePoints sus puntos 2D en la vista nueva y en matches los cv::DMatch
// usados (queryIdx = índice del punto 3D, trainIdx = keypoint de la vista nueva).
void find2d3d(const std::vector<cv::Point3d> &points3D, const cv::Mat &mapDescriptors,
              const std::vector<cv::KeyPoint> &kpNew, const cv::Mat &descNew, std::vector<cv::Point3d> &objectPoints,
              std::vector<cv::Point2d> &imagePoints, std::vector<cv::DMatch> &matches)
{
    // --- TO DO ---
    // matches = matchFeatures(...);
    // Nota: ratio = 0.8
    // Pista: recorrer matches y guardar en objectPoints el punto 3D (points3D[m.queryIdx]) y en imagePoints el
    // punto 2D de la vista nueva (kpNew[m.trainIdx].pt)
}

// TODO 8: calcular la pose de la vista nueva con solvePnPRansac.
// Devuelve true si se ha podido calcular. En inliers deja las posiciones (en objectPoints) que RANSAC da por buenas.
bool estimatePosePnp(const std::vector<cv::Point3d> &objectPoints, const std::vector<cv::Point2d> &imagePoints,
                     const cv::Mat &K, cv::Mat &R, cv::Mat &t, std::vector<int> &inliers)
{
    if (objectPoints.size() < 6) return false;
    cv::Mat rvec;
    // --- TO DO ---
    bool ok = false;
    // ok = cv::solvePnPRansac(..., cv::noArray(), rvec, t, false, 1000, MAX_REPROJ_ERROR, 0.999, inliers);
    // Nota: cv::noArray() porque las imágenes ya no tienen distorsión, false = sin pose inicial, 1000 iteraciones,
    //       MAX_REPROJ_ERROR el umbral de RANSAC (en pixels) y 0.999 la confianza
    if (!ok || inliers.empty()) return false;
    cv::Rodrigues(rvec, R);             // de vector de rotación a matriz 3 x 3
    return true;
}

// Triangula los emparejamientos entre las vistas a y b y añade al mapa los puntos buenos (TODO 5 y TODO 6).
// Devuelve los emparejamientos que se han añadido.
std::vector<cv::DMatch> addPoints(int a, int b, const std::vector<cv::DMatch> &matches, const cv::Mat &K,
                                  const std::vector<cv::Mat> &images,
                                  const std::vector<std::vector<cv::KeyPoint>> &keypoints,
                                  const std::vector<cv::Mat> &descriptors, const std::vector<cv::Mat> &Rs,
                                  const std::vector<cv::Mat> &ts, std::vector<std::vector<int>> &pointIds,
                                  std::vector<cv::Point3d> &points3D, std::vector<cv::Vec3b> &colors,
                                  cv::Mat &mapDescriptors)
{
    const double MIN_ANGLE = 1.0;       // ángulo mínimo (en grados) entre los dos rayos de un punto triangulado
    std::vector<cv::DMatch> added;
    if (matches.empty()) return added;
    std::vector<cv::Point2d> pointsA, pointsB;
    for (const cv::DMatch &m : matches) {
        pointsA.push_back(keypoints[a][m.queryIdx].pt);
        pointsB.push_back(keypoints[b][m.trainIdx].pt);
    }
    std::vector<cv::Point3d> newPoints = triangulate(pointsA, pointsB, K, Rs[a], ts[a], Rs[b], ts[b]);
    if (newPoints.size() != matches.size()) return added;
    std::vector<bool> goodA = checkPoints(newPoints, pointsA, K, Rs[a], ts[a]);
    std::vector<bool> goodB = checkPoints(newPoints, pointsB, K, Rs[b], ts[b]);
    std::vector<double> angles = triangulationAngle(newPoints, Rs[a], ts[a], Rs[b], ts[b]);
    for (size_t i = 0; i < matches.size(); i++) {
        if (!goodA[i] || !goodB[i] || angles[i] <= MIN_ANGLE) continue;
        const cv::DMatch &m = matches[i];
        pointIds[a][m.queryIdx] = (int)points3D.size();
        pointIds[b][m.trainIdx] = (int)points3D.size();
        points3D.push_back(newPoints[i]);
        colors.push_back(images[a].at<cv::Vec3b>(cv::Point((int)pointsA[i].x, (int)pointsA[i].y)));
        mapDescriptors.push_back(descriptors[b].row(m.trainIdx));
        added.push_back(m);
    }
    return added;
}

// Muestra el mapa en el visor: los puntos nuevos (desde firstNew) y la última cámara en amarillo, el resto de
// cámaras en gris
void showMap(Viewer3D &viewer, const std::vector<cv::Point3d> &points3D, const std::vector<cv::Vec3b> &colors,
             const std::vector<cv::Mat> &Rs, const std::vector<cv::Mat> &ts, int firstNew, int lastCamera)
{
    const float CAMERA_SIZE = 0.2f;     // tamaño de las cámaras en el visor
    std::vector<cv::Point3f> points(points3D.begin(), points3D.end());
    std::vector<cv::Vec3b> display = colors;
    for (size_t i = firstNew; i < display.size(); i++)
        display[i] = cv::Vec3b(0, 255, 255);
    viewerSetPoints(viewer, points, display);
    std::vector<ViewerCamera> cameras;
    for (size_t i = 0; i < Rs.size(); i++) {
        if (Rs[i].empty()) continue;
        cv::Scalar color = (int)i == lastCamera ? cv::Scalar(0, 255, 255) : cv::Scalar(200, 200, 200);
        cameras.push_back({Rs[i], ts[i], color});
    }
    viewerSetCameras(viewer, cameras, CAMERA_SIZE);
}

int main(int argc, char *argv[])
{

    //// 1. LEEMOS PARAMETROS
    if (argc != 2) {
        std::cerr << "Usage: path_to_data_folder" << std::endl;
        std::cerr << "Folder must contain the images (.jpg or .png, in order) and calibration.yml" << std::endl;
        return -1;
    }
    std::string folder = argv[1];
    std::string calibrationFile = folder + "/calibration.yml";


    //// 2. LEEMOS CALIBRACION E IMAGENES
    cv::Mat K, D;
    if (!loadCalibration(calibrationFile, K, D)) {
        std::cerr << "Cannot read " << calibrationFile << std::endl;
        return -1;
    }
    K.convertTo(K, CV_64F);
    std::vector<cv::Mat> images = readImages(folder);
    if (images.size() < 3) {
        std::cerr << "Need at least 3 images in " << folder << std::endl;
        return -1;
    }
    std::cout << images.size() << " images " << images[0].cols << "x" << images[0].rows << std::endl;


    //// 3. QUITAMOS LA DISTORSION
    for (cv::Mat &img : images) {
        cv::Mat undistorted;
        cv::undistort(img, undistorted, K, D);
        img = undistorted;
    }


    //// 4. KEYPOINTS Y DESCRIPTORES DE TODAS LAS IMAGENES (TODO 1)
    std::vector<std::vector<cv::KeyPoint>> keypoints(images.size());
    std::vector<cv::Mat> descriptors(images.size());
    for (size_t i = 0; i < images.size(); i++)
        detectFeatures(images[i], keypoints[i], descriptors[i]);
    if (keypoints[0].empty()) {
        std::cerr << "No keypoints (is TODO 1 done?)" << std::endl;
        return -1;
    }

    // Datos de la reconstrucción:
    //   Rs[i], ts[i]   : pose de la vista i, del mundo a la cámara (X_cam = R·X + t). Vacías si aún no se conoce.
    //   pointIds[i]    : para cada keypoint de la vista i, el índice de su punto 3D (-1 si no tiene)
    //   points3D       : puntos 3D del mapa, con su color (colors) y su descriptor (una fila de mapDescriptors)
    std::vector<cv::Mat> Rs(images.size()), ts(images.size());
    std::vector<std::vector<int>> pointIds;
    for (const std::vector<cv::KeyPoint> &kp : keypoints)
        pointIds.push_back(std::vector<int>(kp.size(), -1));
    std::vector<cv::Point3d> points3D;
    std::vector<cv::Vec3b> colors;
    cv::Mat mapDescriptors;


    //// 5. PAR INICIAL (vistas 0 y 1)
    // 5.1 emparejamientos (TODO 2)
    std::vector<cv::DMatch> matches = matchFeatures(descriptors[0], descriptors[1], 0.8);    // ratio = 0.8
    if (matches.empty()) {
        std::cerr << "No matches (is TODO 2 done?)" << std::endl;
        return -1;
    }
    std::vector<cv::Point2d> points1, points2;
    for (const cv::DMatch &m : matches) {
        points1.push_back(keypoints[0][m.queryIdx].pt);
        points2.push_back(keypoints[1][m.trainIdx].pt);
    }

    // 5.2 matriz esencial (TODO 3)
    cv::Mat mask;
    cv::Mat E = estimateEssential(points1, points2, K, mask);
    if (E.rows != 3 || E.cols != 3) {
        std::cerr << "E is empty (is TODO 3 done?)" << std::endl;
        return -1;
    }

    // 5.3 pose de la vista 1 respecto a la 0 (TODO 4). La vista 0 es el origen del mundo.
    cv::Mat R, t;
    estimateRelativePose(E, points1, points2, K, mask, R, t);
    if (R.empty()) {
        std::cerr << "R is empty (is TODO 4 done?)" << std::endl;
        return -1;
    }
    Rs[0] = cv::Mat::eye(3, 3, CV_64F);
    ts[0] = cv::Mat::zeros(3, 1, CV_64F);
    Rs[1] = R.clone();
    ts[1] = t.clone();

    // 5.4 triangulamos los emparejamientos buenos (TODO 5 y TODO 6)
    std::vector<cv::DMatch> inliers;
    for (size_t i = 0; i < matches.size(); i++)
        if (mask.at<uchar>((int)i)) inliers.push_back(matches[i]);
    std::vector<cv::DMatch> added = addPoints(0, 1, inliers, K, images, keypoints, descriptors, Rs, ts, pointIds,
                                              points3D, colors, mapDescriptors);
    std::cout << "View 1: matches " << matches.size() << ", inliers " << inliers.size() << ", points 3D "
              << added.size() << std::endl;
    if (added.empty()) {
        std::cerr << "No 3D points (are TODO 5 and TODO 6 done?)" << std::endl;
        return -1;
    }

    // 5.5 mostramos el resultado
    std::vector<cv::Scalar> matchColors;
    for (size_t i = 0; i < matches.size(); i++)
        matchColors.push_back(mask.at<uchar>((int)i) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255));
    cv::Mat canvas = drawMatches(images[0], keypoints[0], images[1], keypoints[1], matches, matchColors);
    putLines(canvas, {"Initial pair (views 0 and 1)", "green: inliers of E (RANSAC + in front of both cameras)",
                      "red: outliers", "[space] next   [ESC] exit"});
    cv::imshow("matches", canvas);
    Viewer3D viewer;
    viewerCreate(viewer, "3D", 2);
    showMap(viewer, points3D, colors, Rs, ts, 0, 1);
    bool running = waitNext(viewer);


    //// 6. RESTO DE VISTAS, UNA A UNA
    for (int i = 2; i < (int)images.size() && running; i++) {
        int firstNew = (int)points3D.size();

        // 6.1 correspondencias 2D-3D con los puntos del mapa (TODO 7)
        std::vector<cv::Point3d> objectPoints;
        std::vector<cv::Point2d> imagePoints;
        std::vector<cv::DMatch> mapMatches;
        find2d3d(points3D, mapDescriptors, keypoints[i], descriptors[i], objectPoints, imagePoints, mapMatches);

        // 6.2 pose de la vista nueva (TODO 8)
        cv::Mat Rnew, tnew;
        std::vector<int> pnpInliers;
        if (!estimatePosePnp(objectPoints, imagePoints, K, Rnew, tnew, pnpInliers)) {
            std::cout << "View " << i << ": cannot estimate the pose (" << objectPoints.size()
                      << " 2D-3D correspondences). Stop." << std::endl;
            break;
        }
        Rs[i] = Rnew;
        ts[i] = tnew;

        // 6.3 los puntos 3D que se ven en la vista nueva amplían su track y guardan su descriptor más reciente
        for (int j : pnpInliers) {
            const cv::DMatch &m = mapMatches[j];
            pointIds[i][m.trainIdx] = m.queryIdx;
            descriptors[i].row(m.trainIdx).copyTo(mapDescriptors.row(m.queryIdx));
        }

        // 6.4 triangulamos los emparejamientos con la vista anterior que aún no tienen punto 3D
        matches = matchFeatures(descriptors[i - 1], descriptors[i], 0.8);                   // ratio = 0.8
        std::vector<cv::DMatch> free;
        for (const cv::DMatch &m : matches)
            if (pointIds[i - 1][m.queryIdx] < 0 && pointIds[i][m.trainIdx] < 0) free.push_back(m);
        added = addPoints(i - 1, i, free, K, images, keypoints, descriptors, Rs, ts, pointIds, points3D, colors,
                          mapDescriptors);
        std::cout << "View " << i << ": 2D-3D " << objectPoints.size() << ", PnP inliers " << pnpInliers.size()
                  << ", new points " << added.size() << ", total " << points3D.size() << std::endl;

        // 6.5 mostramos el resultado
        canvas = drawMatches(images[i - 1], keypoints[i - 1], images[i], keypoints[i], added,
                             std::vector<cv::Scalar>(added.size(), cv::Scalar(0, 255, 255)));
        std::vector<bool> isInlier(mapMatches.size(), false);
        for (int j : pnpInliers)
            isInlier[j] = true;
        for (size_t j = 0; j < mapMatches.size(); j++) {
            cv::Point2f p = keypoints[i][mapMatches[j].trainIdx].pt + cv::Point2f(images[i - 1].cols, 0);
            cv::Scalar color = isInlier[j] ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
            cv::circle(canvas, p, 4, color, cv::FILLED, cv::LINE_AA);
        }
        putLines(canvas, {cv::format("Views %d and %d", i - 1, i),
                          "dots: 2D-3D matches with the map (green: PnP inliers, red: outliers)",
                          "yellow: new points triangulated with the previous view", "[space] next   [ESC] exit"});
        cv::imshow("matches", canvas);
        showMap(viewer, points3D, colors, Rs, ts, firstNew, i);
        running = waitNext(viewer);
    }


    //// 7. RESULTADO FINAL
    int numCameras = (int)std::count_if(Rs.begin(), Rs.end(), [](const cv::Mat &m) { return !m.empty(); });
    std::cout << "Reconstruction: " << numCameras << " cameras, " << points3D.size() << " points" << std::endl;
    if (running) {
        cv::putText(canvas, "Done:  [s] save sfm.obj   [ESC] exit", cv::Point(10, canvas.rows - 15),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        cv::imshow("matches", canvas);
        showMap(viewer, points3D, colors, Rs, ts, (int)points3D.size(), -1);
    }
    int key = 0;
    while (running && key != 27) {
        viewerRender(viewer);
        key = cv::waitKey(30);
        if (key == 'r') viewerResetView(viewer);
        if (key == 's') {
            writeObj("sfm.obj", points3D, colors);
            std::cout << "Saved sfm.obj (" << points3D.size() << " points)" << std::endl;
        }
    }
    cv::destroyAllWindows();
    return 0;
}
