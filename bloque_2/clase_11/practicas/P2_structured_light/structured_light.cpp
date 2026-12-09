#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "open3d_local.hpp"     // Open3D descargado (en lugar de open3d/Open3D.h)


// Lee la calibración de la cámara y del proyector (asumimos sin distorsión).
// X_proyector = R · X_camara + T
// projectorSize: tamaño del proyector. numBits: bits del código Gray para numerar todas sus columnas
bool loadCalibration(const std::string &path, cv::Matx33d &K, cv::Matx33d &Kp, cv::Matx33d &R, cv::Vec3d &T,
                     cv::Size &projectorSize, int &numBits)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    cv::Mat k, kp, r, t;
    fs["cameraMatrix"] >> k;
    fs["projectorMatrix"] >> kp;
    fs["R"] >> r;
    fs["T"] >> t;
    fs["projectorWidth"] >> projectorSize.width;
    fs["projectorHeight"] >> projectorSize.height;
    if (k.empty() || kp.empty() || r.empty() || t.empty() || projectorSize.width <= 0 || projectorSize.height <= 0)
        return false;
    numBits = (int)std::ceil(std::log2(projectorSize.width));
    K = cv::Matx33d(k);
    Kp = cv::Matx33d(kp);
    R = cv::Matx33d(r);
    T = cv::Vec3d(t);
    return true;
}

// lee las imagenes
bool readImages(const std::string &folder, int numBits, cv::Mat &white,
                std::vector<std::pair<cv::Mat, cv::Mat>> &patterns)
{
    white = cv::imread(folder + "/white.png", cv::IMREAD_COLOR); // imagen totalmente iluminada
    if (white.empty()) return false;
    for (int k = 0; k < numBits; k++) {
        char name[32];
        std::snprintf(name, sizeof(name), "/gray_%02d", k);
        cv::Mat img = cv::imread(folder + name + ".png", cv::IMREAD_COLOR); // patron k
        cv::Mat inv = cv::imread(folder + name + "_inv.png", cv::IMREAD_COLOR); // patron k invertido
        if (img.empty() || inv.empty()) return false;
        patterns.emplace_back(img, inv);
    }
    return true;
}

cv::Mat toGray(const cv::Mat &img)
{
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

// Reduce las imágenes para que quepan en la pantalla
cv::Mat fitToScreen(const cv::Mat &img)
{
    const int MAX_WINDOW_WIDTH = 1024;      // ancho máximo (en pixels) de las ventanas de OpenCV
    double scale = (double)MAX_WINDOW_WIDTH / img.cols;
    if (scale >= 1) return img;
    cv::Mat small;
    cv::resize(img, small, cv::Size(), scale, scale, cv::INTER_AREA);
    return small;
}

// Muestra las fotos de la cámara
void showPatterns(const cv::Mat &white, const std::vector<std::pair<cv::Mat, cv::Mat>> &patterns)
{
    std::vector<std::pair<cv::Mat, std::string>> frames = {{white, "white"}};
    for (int k = 0; k < (int)patterns.size(); k++) {
        frames.push_back({patterns[k].first, "bit " + std::to_string(k)});
        frames.push_back({patterns[k].second, "bit " + std::to_string(k) + " inverse"});
    }
    for (const auto &[camera, name] : frames) {
        cv::Mat canvas = fitToScreen(camera).clone();       // copia: putText no tiene que pintar en la foto
        cv::putText(canvas, name, cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        cv::imshow("camera", canvas);
        if (cv::waitKey(0) == 27) break;
    }
    cv::destroyWindow("camera");
}

// Pinta la columna del proyector de cada pixel con un mapa de color
cv::Mat drawColumns(const cv::Mat &column, const cv::Mat &mask, int numColumns)
{
    cv::Mat gray, vis;
    column.convertTo(gray, CV_8U, 255.0 / std::max(numColumns - 1, 1));
    cv::applyColorMap(gray, vis, cv::COLORMAP_JET);
    vis.setTo(cv::Scalar::all(0), mask == 0);
    return vis;
}

// Muestra la máscara, las columnas y la nube de puntos
void showResults(const cv::Mat &mask, const cv::Mat &columns,
                 const std::shared_ptr<open3d::geometry::PointCloud> &cloud)
{
    cv::imshow("mask", fitToScreen(mask));
    cv::imshow("columns", fitToScreen(columns));
    Eigen::Vector3d low, high;
    for (int axis = 0; axis < 3; axis++) {
        std::vector<double> values;
        for (const Eigen::Vector3d &p : cloud->points_) values.push_back(p[axis]);
        std::sort(values.begin(), values.end());
        low[axis] = values[values.size() / 100];
        high[axis] = values[values.size() * 99 / 100];
    }
    open3d::visualization::Visualizer vis;
    vis.CreateVisualizerWindow("point cloud", 1024, 768);
    vis.AddGeometry(cloud);
    vis.GetRenderOption().point_size_ = 1.5;            // tamaño de los puntos (en pixels)
    open3d::visualization::ViewControl &view = vis.GetViewControl();
    view.SetLookat((low + high) / 2);
    view.SetUp(Eigen::Vector3d(0, -1, 0));
    view.SetFront(Eigen::Vector3d(0.3, -0.2, -1));
    view.SetZoom(0.6 * (high - low).norm() / (cloud->GetMaxBound() - cloud->GetMinBound()).norm());

    while (vis.PollEvents() && cv::waitKey(10) != 27) {
    }
    vis.DestroyVisualizerWindow();
    cv::destroyAllWindows();
}

// TODO 1: decodificar la columna del proyector que ilumina cada pixel.
// Cada pareja (patrón, inverso) da un bit del código Gray. 1 si el pixel está más iluminado en el patrón que en el inverso. El bit 0 es el más significativo. Para pasar de Gray a binario: b_0 = g_0 y b_k = b_(k-1) XOR g_k.
// Si en algún bit la diferencia entre patrón e inverso es menor que MIN_CONTRAST, el bit no es fiable (mask a 0)
// Devuelve una matriz H x W CV_32S con la columna del proyector asociada, y en mask una matriz H x W CV_8U con 255 en los pixels decodificados
// y 0 en los descartados
cv::Mat decodeGray(const std::vector<std::pair<cv::Mat, cv::Mat>> &patterns, cv::Mat &mask)
{
    const int MIN_CONTRAST = 5;         // diferencia mínima entre patrón e inverso (niveles de gris)

    cv::Size size = patterns[0].first.size();
    cv::Mat column = cv::Mat::zeros(size, CV_32S);
    mask = cv::Mat::zeros(size, CV_8U);

    // Para cada pixel de la imagen de la cámara
    for (int y = 0; y < size.height; y++) {
        for (int x = 0; x < size.width; x++) {
            // --- TO DO ---
            // Se recorren los bits del más significativo (k = 0) al menos significativo. En cada bit k:
            //   1. diferencia entre el patrón y el inverso en el pixel
            //   2. si la diferencia (en valor absoluto) es menor que MIN_CONTRAST, el pixel se descarta
            //   3. bit Gray g_k: 1 si el pixel está más iluminado en el patrón que en el inverso, 0 si no
            //   4. bit binario b_k = b_(k-1) XOR g_k (para k = 0, b_0 = g_0)
            //   5. se añade b_k a la derecha de la columna: currentColumn = currentColumn · 2 + b_k
            // Ejemplo con 3 bits: Gray 110 da b_0 = 1, b_1 = 1 XOR 1 = 0, b_2 = 0 XOR 0 = 0, binario 100 = columna 4
            int bit = 0;                                // b_(k-1): bit binario del paso anterior
            int currentColumn = 0;                      // columna decodificada con los bits vistos hasta ahora
            bool valid = true;                          // false si algún bit no tiene contraste suficiente
            for (size_t k = 0; k < patterns.size(); k++) {
                const cv::Mat &img = patterns[k].first;     // patrón del bit k
                const cv::Mat &inv = patterns[k].second;    // patrón del bit k invertido
                // 1. int diff = ...;                       // img - inv en (y, x), restando en int (no en uchar)
                // 2. if (...) {                            // poco contraste: se descarta el pixel
                //        valid = false;
                //        break;
                //    }
                // 3. int grayBit = ...;                    // g_k
                // 4. bit = ...;                            // b_k (XOR en C++: ^)
                // 5. currentColumn = ...;
            }
            if (valid) {
                column.at<int>(y, x) = currentColumn;
                mask.at<uchar>(y, x) = 255;
            }
        }
    }
    return column;
}

// TODO 2: rayo de la cámara que pasa por el pixel (u, v)
// El rayo pasa por el origen. Solo hay que definir su vector director, d = K^-1 · (u, v, 1).
// Devuelve d (en el sistema de la cámara).
cv::Vec3d cameraRay(double u, double v, const cv::Matx33d &K)
{
    cv::Vec3d d(0, 0, 0);
    // --- TO DO ---
    // d = ...; 
    return d;
}

// Plano de luz de la columna c del proyector, en el sistema de la cámara.
// En el sistema del proyector, los puntos de la columna c cumplen x / z = (c - cx_p) / fx_p, es decir n_p · X_p = 0
// con n_p = (1, 0, -(c - cx_p) / fx_p). Con X_p = R · X + T queda n_p · (R · X) + n_p · T = 0, que es el plano
// n · X + w = 0 con n = R^T · n_p y w = n_p · T.
// Devuelve el plano como (n_x, n_y, n_z, w).
cv::Vec4d projectorPlane(int c, const cv::Matx33d &Kp, const cv::Matx33d &R, const cv::Vec3d &T)
{
    cv::Vec3d np(1.0, 0.0, -(c - Kp(0, 2)) / Kp(0, 0));     // normal en el sistema del proyector
    cv::Vec3d n = R.t() * np;                                   // normal en el sistema de la cámara
    double w = np.dot(T);
    return cv::Vec4d(n[0], n[1], n[2], w);
}

// TODO 3: intersección del rayo X = lambda · d
// El plano viene definido por la normal n (3 primeras coordenadas) y la constante w (cuarta coordenada): n · X + w = 0.
// Sustituyendo X en el plano: lambda · (n · d) + w = 0, así que lambda = -w / (n · d).
// Devuelve el punto X (en el sistema de la cámara).
cv::Vec3d intersect(const cv::Vec3d &d, const cv::Vec4d &plane)
{
    cv::Vec3d X(0, 0, 0);
    // --- TO DO ---
    // cv::Vec3d n(...);                           // normal del plano: sus tres primeras componentes
    // double lambda = ...;                        // producto escalar: a.dot(b)
    // X = ...;
    return X;
}

// Triangula cada pixel (u, v) de la máscara: intersección (TODO 3) del rayo de la cámara (TODO 2) con el plano de su
// columna del proyector.
// Devuelve una matriz H x W CV_64FC3 con el punto 3D de cada pixel.
cv::Mat triangulate(const cv::Mat &column, const cv::Mat &mask, const cv::Matx33d &K, const cv::Matx33d &Kp,
                    const cv::Matx33d &R, const cv::Vec3d &T)
{
    cv::Mat points = cv::Mat::zeros(mask.size(), CV_64FC3);
    for (int v = 0; v < mask.rows; v++) {
        for (int u = 0; u < mask.cols; u++) {
            if (!mask.at<uchar>(v, u)) continue;
            cv::Vec3d d = cameraRay(u, v, K);
            cv::Vec4d plane = projectorPlane(column.at<int>(v, u), Kp, R, T);
            points.at<cv::Vec3d>(v, u) = intersect(d, plane);
        }
    }
    return points;
}

int main(int argc, char *argv[])
{

    //// 1. LEEMOS PARAMETROS
    if (argc != 2) {
        std::cerr << "Usage: path_to_data_folder" << std::endl;
        std::cerr << "Folder must contain white.png, gray_XX.png, gray_XX_inv.png and calibration.yml"
                  << std::endl;
        return -1;
    }
    std::string folder = argv[1];
    std::string calibrationFile = folder + "/calibration.yml";


    //// 2. LEEMOS CALIBRACION E IMAGENES
    cv::Matx33d K, Kp, R;
    cv::Vec3d T;
    cv::Size projectorSize;
    int numBits = 0;
    if (!loadCalibration(calibrationFile, K, Kp, R, T, projectorSize, numBits)) {
        std::cerr << "Cannot read " << calibrationFile << std::endl;
        return -1;
    }
    cv::Mat white;
    std::vector<std::pair<cv::Mat, cv::Mat>> patterns;                      // en color
    if (!readImages(folder, numBits, white, patterns)) {
        std::cerr << "Cannot read the images in " << folder << std::endl;
        return -1;
    }
    std::cout << 2 * numBits + 1 << " images " << white.cols << "x" << white.rows << ", " << numBits << " bits ("
              << (1 << numBits) << " columns)" << std::endl;


    //// 3. CARGAMOS PATRONES
    showPatterns(white, patterns);
    // el código Gray se decodifica en gris
    std::vector<std::pair<cv::Mat, cv::Mat>> patternsGray;
    for (const auto &[img, inv] : patterns) patternsGray.emplace_back(toGray(img), toGray(inv));


    //// 4. DECODIFICAMOS PATRÓN GRAY (TODO 1)
    cv::Mat mask;
    cv::Mat column = decodeGray(patternsGray, mask);
    if (cv::countNonZero(mask) == 0 || cv::countNonZero(column) == 0) {
        std::cerr << "Empty mask or all columns are 0 (is TODO 1 done?)" << std::endl;
        return -1;
    }
    std::cout << "Mask: " << std::round(100.0 * cv::countNonZero(mask) / mask.total()) << " % of the pixels"
              << std::endl;


    //// 5. CALCULAMOS PUNTOS 3D (TODO 2 y 3)
    cv::Mat points = triangulate(column, mask, K, Kp, R, T);
    std::vector<cv::Mat> channels;
    cv::split(points, channels);
    if (cv::countNonZero(channels[2]) == 0) {
        std::cerr << "No 3D points (are TODO 2 and 3 done?)" << std::endl;
        return -1;
    }
    // genera nube de puntos para Open3D
    auto cloud = std::make_shared<open3d::geometry::PointCloud>();
    for (int y = 0; y < mask.rows; y++) {
        for (int x = 0; x < mask.cols; x++) {
            if (!mask.at<uchar>(y, x)) continue;
            cv::Vec3d p = points.at<cv::Vec3d>(y, x);
            cv::Vec3b c = white.at<cv::Vec3b>(y, x);          // color del punto en white (BGR)
            cloud->points_.emplace_back(p[0], p[1], p[2]);
            cloud->colors_.emplace_back(c[2] / 255.0, c[1] / 255.0, c[0] / 255.0);
        }
    }
    std::cout << "Point cloud: " << cloud->points_.size() << " points" << std::endl;


    //// 6. RESULTADOS: MASCARA, COLUMNAS Y NUBE DE PUNTOS
    showResults(mask, drawColumns(column, mask, 1 << numBits), cloud);

    return 0;
}
