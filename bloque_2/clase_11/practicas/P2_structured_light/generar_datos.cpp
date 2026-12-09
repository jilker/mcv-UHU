// Generates the synthetic data of the structured light practice (column Gray code). C++ version of generar_datos.py
// (same scene and images, except the noise).
//
// Scene: a 3D model in front of a wall, seen by a calibrated camera and projector. Open3D raycasting gives, for each
// camera pixel, the scene point it sees, the projector column that lights it and whether it is in shadow.
//
// Usage: ./generar_datos [model] [output_dir]
//   model: BunnyMesh, ArmadilloMesh, KnotMesh, FlightHelmetModel, MonkeyModel, AvocadoModel (Open3D samples,
//          downloaded the first time) or a mesh path. Default: all samples. Textured meshes give color photos
//   output_dir: default clase_11/data/p2_structured_light/<model>
// Output:
//   white.png                           projector all white
//   gray_00.png .. gray_08.png          bit k of the column Gray code (00 is the most significant)
//   gray_00_inv.png .. gray_08_inv.png  inverted patterns
//   calibration.yml                     camera and projector (K, distortion, size), R, T (X_proj = R X_cam + T)
// Then a 3D viewer shows the scene and the projected pattern. [SPACE] next pattern, [Q] quit
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "open3d_local.hpp"     // downloaded Open3D (instead of open3d/Open3D.h)
#include <open3d/t/geometry/RaycastingScene.h>
#include <open3d/visualization/visualizer/VisualizerWithKeyCallback.h>

using open3d::core::Tensor;

// Camera and projector (9 bits for 512 columns). Units: meters
// Each projector column covers about 2.3 camera pixels, so the finest stripe (bit 8) is still resolved
const int W = 1024, H = 768;
const cv::Matx33d K(1280, 0, 512, 0, 1280, 384, 0, 0, 1);
const int PW = 512, PH = 384, NBITS = 9;
const cv::Matx33d Kp(550, 0, 256, 0, 550, 192, 0, 0, 1);
const int SS = 3;                       // supersampling: SS x SS rays per pixel
const double TEXTURE_BRIGHTNESS = 0.6;  // mean texture brightness (0 to 1)

// Ray i starts at origins[i] + offset · directions[i] (camera center if origins is empty)
std::unordered_map<std::string, Tensor> castRays(open3d::t::geometry::RaycastingScene &scene,
                                                 const std::vector<cv::Vec3d> &origins,
                                                 const std::vector<cv::Vec3d> &directions, double offset = 0)
{
    std::vector<float> rays(directions.size() * 6);
    for (size_t i = 0; i < directions.size(); i++) {
        cv::Vec3d origin = origins.empty() ? cv::Vec3d(0, 0, 0) : origins[i] + offset * directions[i];
        for (int c = 0; c < 3; c++) {
            rays[6 * i + c] = (float)origin[c];
            rays[6 * i + 3 + c] = (float)directions[i][c];
        }
    }
    return scene.CastRays(Tensor(rays, {(int64_t)directions.size(), 6}, open3d::core::Float32));
}

// name, output file and value (0 or 1) of each projector column
struct Pattern {
    std::string name, file;
    std::vector<int> value;
};

// OpenCV image (gray or BGR) to Open3D texture (RGB)
open3d::geometry::Image texture(const cv::Mat &img)
{
    cv::Mat rgb;
    cv::cvtColor(img, rgb, img.channels() == 1 ? cv::COLOR_GRAY2RGB : cv::COLOR_BGR2RGB);
    open3d::geometry::Image image;
    image.Prepare(rgb.cols, rgb.rows, 3, 1);
    std::copy(rgb.data, rgb.data + rgb.total() * 3, image.data_.begin());
    return image;
}

// Texture color (BGR, 0 to 1) at barycentric coordinates (a, b) of triangle t
cv::Vec3d textureColor(const open3d::geometry::TriangleMesh &mesh, int t, double a, double b)
{
    Eigen::Vector2d uv = (1 - a - b) * mesh.triangle_uvs_[3 * t] + a * mesh.triangle_uvs_[3 * t + 1] +
                         b * mesh.triangle_uvs_[3 * t + 2];
    int material = mesh.HasTriangleMaterialIds() ? mesh.triangle_material_ids_[t] : 0;
    if (material < 0 || material >= (int)mesh.textures_.size()) return cv::Vec3d(0.8, 0.8, 0.8);
    const open3d::geometry::Image &image = mesh.textures_[material];
    double u = uv[0] - std::floor(uv[0]), v = uv[1] - std::floor(uv[1]);  // the texture repeats outside [0, 1]
    int x = std::min((int)(u * image.width_), image.width_ - 1);
    int y = std::min((int)(v * image.height_), image.height_ - 1);
    int channels = image.num_of_channels_;
    const uint8_t *p = image.data_.data() + (y * image.width_ + x) * channels * image.bytes_per_channel_;
    if (channels < 3) return cv::Vec3d(p[0], p[0], p[0]) / 255.0;
    return cv::Vec3d(p[2], p[1], p[0]) / 255.0;                             // RGB to BGR
}

cv::Mat projectorImage(const Pattern &pattern)
{
    cv::Mat image(PH, PW, CV_8U);
    for (int x = 0; x < PW; x++) image.col(x).setTo(pattern.value[x] * 255);
    return image;
}

// Viewing pyramid of a camera or projector (X_device = Rd X + Td), image plane at distance size.
// Returns the plane and the pyramid lines
void device(const cv::Matx33d &Kd, int w, int h, const cv::Matx33d &Rd, const cv::Vec3d &Td, double size,
            const Eigen::Vector3d &color, std::shared_ptr<open3d::geometry::TriangleMesh> &plane,
            std::shared_ptr<open3d::geometry::LineSet> &lines)
{
    auto toEigen = [](const cv::Vec3d &p) { return Eigen::Vector3d(p[0], p[1], p[2]); };
    std::vector<Eigen::Vector3d> corners;
    for (cv::Point2d c : {cv::Point2d(0, 0), cv::Point2d(w, 0), cv::Point2d(w, h), cv::Point2d(0, h)}) {
        cv::Vec3d ray((c.x - 0.5 - Kd(0, 2)) / Kd(0, 0), (c.y - 0.5 - Kd(1, 2)) / Kd(1, 1), 1.0);
        corners.push_back(toEigen(Rd.t() * (ray * size - Td)));     // to the camera frame: Rd^T (X_d - Td)
    }
    plane = std::make_shared<open3d::geometry::TriangleMesh>();
    plane->vertices_ = corners;
    plane->triangles_ = {{0, 1, 2}, {0, 2, 3}, {0, 2, 1}, {0, 3, 2}};
    plane->triangle_uvs_ = {{0, 0}, {1, 0}, {1, 1}, {0, 0}, {1, 1}, {0, 1},
                            {0, 0}, {1, 1}, {1, 0}, {0, 0}, {0, 1}, {1, 1}};
    plane->triangle_material_ids_ = {0, 0, 0, 0};
    lines = std::make_shared<open3d::geometry::LineSet>();
    lines->points_ = {toEigen(-(Rd.t() * Td))};
    lines->points_.insert(lines->points_.end(), corners.begin(), corners.end());
    lines->lines_ = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {2, 3}, {3, 4}, {4, 1}};
    lines->PaintUniformColor(color);
}

// Viewer: model and wall with the projected pattern, camera (green) and projector (red) with their images, also
// shown in the "projector" and "camera" windows. [SPACE] next pattern, [Q] or [ESC] quit.
// The pattern is a projected texture (texture coordinate = projector pixel), triangles in shadow use a dark texture.
// Textured models project the camera photo from the camera instead (the viewer draws one texture per triangle).
void showScene(open3d::t::geometry::RaycastingScene &scene, const open3d::geometry::TriangleMesh &model,
               const cv::Matx33d &R, const cv::Vec3d &T, const cv::Vec3d &Cp, const std::vector<Pattern> &patterns,
               const std::vector<cv::Mat> &photos)
{
    // 1 cm wall grid: shadows are drawn per triangle and would look blocky with big triangles
    const int nx = 200, ny = 160;
    open3d::geometry::TriangleMesh wallGrid;
    for (int y = 0; y <= ny; y++)
        for (int x = 0; x <= nx; x++)
            wallGrid.vertices_.emplace_back(-1.0 + 2.0 * x / nx, -0.8 + 1.6 * y / ny, 1.55);
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            int a = y * (nx + 1) + x, b = a + 1, c = a + nx + 1, d = c + 1;
            wallGrid.triangles_.emplace_back(a, c, b);
            wallGrid.triangles_.emplace_back(b, c, d);
        }
    }
    auto sceneMesh = std::make_shared<open3d::geometry::TriangleMesh>(model + wallGrid);
    sceneMesh->ComputeVertexNormals();

    // Texture coordinates that project an image from a device (X_device = Rd X + Td): the pixel of each vertex.
    // Material 0 if the device sees the triangle, 1 if not
    auto projectTexture = [&](const cv::Matx33d &Kd, int w, int h, const cv::Matx33d &Rd, const cv::Vec3d &Td) {
        const size_t n = sceneMesh->vertices_.size();
        cv::Vec3d center = -(Rd.t() * Td);
        std::vector<cv::Vec3d> vertices(n), toD(n);
        std::vector<Eigen::Vector2d> uv(n);
        for (size_t i = 0; i < n; i++) {
            const Eigen::Vector3d &v = sceneMesh->vertices_[i];
            vertices[i] = cv::Vec3d(v[0], v[1], v[2]);
            cv::Vec3d Vd = Rd * vertices[i] + Td;
            uv[i] = Eigen::Vector2d((Kd(0, 0) * Vd[0] / Vd[2] + Kd(0, 2) + 0.5) / w,
                                    (Kd(1, 1) * Vd[1] / Vd[2] + Kd(1, 2) + 0.5) / h);
            toD[i] = cv::normalize(center - vertices[i]);
        }
        auto hitBlock = castRays(scene, vertices, toD, 1e-3);
        const float *distBlock = hitBlock["t_hit"].GetDataPtr<float>();
        std::vector<bool> seen(n);
        for (size_t i = 0; i < n; i++) {
            double z = (Rd * vertices[i] + Td)[2];
            seen[i] = !std::isfinite(distBlock[i]) && z > 0 && uv[i].minCoeff() >= 0 && uv[i].maxCoeff() <= 1;
        }
        sceneMesh->triangle_uvs_.clear();
        sceneMesh->triangle_material_ids_.clear();
        for (const Eigen::Vector3i &t : sceneMesh->triangles_) {
            for (int k = 0; k < 3; k++) sceneMesh->triangle_uvs_.push_back(uv[t[k]]);
            int numSeen = seen[t[0]] + seen[t[1]] + seen[t[2]];
            sceneMesh->triangle_material_ids_.push_back(numSeen >= 2 ? 0 : 1);
        }
    };
    bool textured = model.HasTextures();
    if (textured) projectTexture(K, W, H, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0));
    else projectTexture(Kp, PW, PH, R, T);
    open3d::geometry::Image dark = texture(cv::Mat(2, 2, CV_8U, cv::Scalar(40)));

    std::shared_ptr<open3d::geometry::TriangleMesh> cameraPlane, projectorPlane;
    std::shared_ptr<open3d::geometry::LineSet> cameraLines, projectorLines;
    device(K, W, H, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), 0.15, {0, 0.6, 0}, cameraPlane, cameraLines);
    device(Kp, PW, PH, R, T, 0.15, {0.9, 0.2, 0}, projectorPlane, projectorLines);

    int current = 0;
    auto showPattern = [&](int i) {
        open3d::geometry::Image image = texture(projectorImage(patterns[i]));
        sceneMesh->textures_ = {textured ? texture(photos[i]) : image, dark};
        projectorPlane->textures_ = {image};
        cameraPlane->textures_ = {texture(photos[i])};
        cv::Mat small;
        cv::resize(photos[i], small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        cv::imshow("projector", projectorImage(patterns[i]));
        cv::imshow("camera", small);
        std::cout << "Pattern: " << patterns[i].name << std::endl;
    };
    showPattern(current);

    open3d::visualization::VisualizerWithKeyCallback vis;
    vis.CreateVisualizerWindow("scene: [SPACE] next pattern", 1024, 768);
    for (const auto &geometry : std::vector<std::shared_ptr<const open3d::geometry::Geometry>>{
             sceneMesh, cameraPlane, cameraLines, projectorPlane, projectorLines})
        vis.AddGeometry(geometry);
    vis.GetRenderOption().mesh_show_back_face_ = true;
    auto nextPattern = [&](open3d::visualization::Visualizer *v) {
        if (current == (int)patterns.size() - 1) {
            v->Close();
            return false;
        }
        showPattern(++current);
        v->UpdateGeometry(sceneMesh);
        v->UpdateGeometry(cameraPlane);
        v->UpdateGeometry(projectorPlane);
        v->UpdateRender();
        return true;
    };
    vis.RegisterKeyCallback(' ', nextPattern);
    open3d::visualization::ViewControl &view = vis.GetViewControl();
    view.SetLookat(Eigen::Vector3d(0.1, 0, 0.8));
    view.SetUp(Eigen::Vector3d(0, -1, 0));
    view.SetFront(Eigen::Vector3d(0.7, -0.4, -0.6));
    view.SetZoom(0.45);
    // Instead of vis.Run(), so the OpenCV windows and keys are also handled
    while (vis.PollEvents()) {
        int key = cv::waitKey(10);
        if (key == ' ') nextPattern(&vis);
        else if (key == 27 || key == 'q') vis.Close();
    }
    vis.DestroyVisualizerWindow();
    cv::destroyAllWindows();
}

int main(int argc, char *argv[])
{
    // No model: run again with each sample model
    if (argc == 1) {
        for (const char *name :
             {"BunnyMesh", "ArmadilloMesh", "KnotMesh", "FlightHelmetModel", "MonkeyModel", "AvocadoModel"}) {
            std::string command = "\"" + std::string(argv[0]) + "\" " + name;
            if (std::system(command.c_str()) != 0) return 1;
        }
        return 0;
    }

    // Open3D samples. yaw: rotation around Y in degrees so that the model faces the camera
    std::string modelName = argv[1], modelPath;
    double yaw = 20;
    if (modelName == "BunnyMesh") modelPath = open3d::data::BunnyMesh(OPEN3D_DATA_DIR).GetPath();
    else if (modelName == "ArmadilloMesh") {
        modelPath = open3d::data::ArmadilloMesh(OPEN3D_DATA_DIR).GetPath();
        yaw = 200;
    } else if (modelName == "KnotMesh") modelPath = open3d::data::KnotMesh(OPEN3D_DATA_DIR).GetPath();
    else if (modelName == "FlightHelmetModel") modelPath = open3d::data::FlightHelmetModel(OPEN3D_DATA_DIR).GetPath();
    else if (modelName == "MonkeyModel") modelPath = open3d::data::MonkeyModel(OPEN3D_DATA_DIR).GetPath();
    else if (modelName == "AvocadoModel") modelPath = open3d::data::AvocadoModel(OPEN3D_DATA_DIR).GetPath();
    else {
        modelPath = modelName;
        modelName = std::filesystem::path(modelPath).stem();
    }
    std::string out = argc > 2 ? argv[2] : std::string(DATA_DIR) + "/" + modelName;
    cv::RNG rng(0);

    // projector 25 cm right of the camera, rotated 12 degrees toward the scene
    double ang = 12 * CV_PI / 180;
    cv::Matx33d R(std::cos(ang), 0, std::sin(ang), 0, 1, 0, -std::sin(ang), 0, std::cos(ang));
    cv::Vec3d Cp(0.25, 0, 0);           // projector center in the camera frame
    cv::Vec3d T = -(R * Cp);

    // 45 cm model at 1.2 m, wall at 1.55 m. Rotated 180 degrees around X (meshes are Y up, the camera is Y down)
    auto model = std::make_shared<open3d::geometry::TriangleMesh>();
    open3d::io::ReadTriangleMeshOptions options;
    options.enable_post_processing = true;                  // with its textures
    if (!open3d::io::ReadTriangleMesh(modelPath, *model, options) || !model->HasTriangles()) {
        std::cerr << "Cannot read the mesh " << modelPath << std::endl;
        return -1;
    }
    std::filesystem::create_directories(out);
    auto box = model->GetAxisAlignedBoundingBox();
    model->Translate(-box.GetCenter());
    model->Scale(0.45 / box.GetExtent().maxCoeff(), Eigen::Vector3d::Zero());
    model->Rotate(open3d::geometry::Geometry3D::GetRotationMatrixFromXYZ(Eigen::Vector3d(M_PI, yaw * M_PI / 180, 0)),
                  Eigen::Vector3d::Zero());
    model->Translate(Eigen::Vector3d(0, 0, 1.2));
    auto wall = open3d::geometry::TriangleMesh::CreateBox(2.0, 1.6, 0.01);
    wall->Translate(Eigen::Vector3d(-1.0, -0.8, 1.55));
    open3d::t::geometry::RaycastingScene scene;
    scene.AddTriangles(open3d::t::geometry::TriangleMesh::FromLegacy(*model));
    uint32_t wallId = scene.AddTriangles(open3d::t::geometry::TriangleMesh::FromLegacy(*wall));

    // Camera rays, SS x SS per pixel, as an (H·SS) x (W·SS) image. Pixel centers at integer coordinates (OpenCV)
    const int N = H * SS * W * SS;
    std::vector<cv::Vec3d> d(N);
    for (int y = 0; y < H * SS; y++) {
        for (int x = 0; x < W * SS; x++) {
            double u = x / SS + ((x % SS) + 0.5) / SS - 0.5;
            double v = y / SS + ((y % SS) + 0.5) / SS - 0.5;
            d[y * W * SS + x] = cv::normalize(cv::Vec3d((u - K(0, 2)) / K(0, 0), (v - K(1, 2)) / K(1, 1), 1.0));
        }
    }
    auto hitCam = castRays(scene, {}, d);
    const float *dist = hitCam["t_hit"].GetDataPtr<float>();
    const float *normals = hitCam["primitive_normals"].GetDataPtr<float>();
    const uint32_t *ids = hitCam["geometry_ids"].GetDataPtr<uint32_t>();
    const uint32_t *triangleIds = hitCam["primitive_ids"].GetDataPtr<uint32_t>();
    const float *barycentric = hitCam["primitive_uvs"].GetDataPtr<float>();

    std::vector<bool> hit(N), isWall(N);
    std::vector<cv::Vec3d> X(N), normal(N), toP(N);
    for (int i = 0; i < N; i++) {
        hit[i] = std::isfinite(dist[i]);
        X[i] = hit[i] ? d[i] * dist[i] : cv::Vec3d(0, 0, 0);
        normal[i] = cv::Vec3d(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
        if (normal[i].dot(d[i]) > 0) normal[i] = -normal[i];          // normal toward the camera
        isWall[i] = ids[i] == wallId;
        toP[i] = Cp - X[i];
        toP[i] /= std::max(cv::norm(toP[i]), 1e-9);
    }

    // Projector column that lights each point, and whether the projector sees it (shadow)
    auto hitShadow = castRays(scene, X, toP, 1e-4);
    const float *distShadow = hitShadow["t_hit"].GetDataPtr<float>();

    std::vector<bool> lit(N), blocked(N);
    std::vector<int> column(N);
    std::vector<double> shade(N);
    // Surface color: 1 channel (gray) or 3 (BGR) with textured models
    const bool textured = model->HasTextures();
    const int channels = textured ? 3 : 1;
    std::vector<cv::Vec3d> albedo(N);
    for (int i = 0; i < N; i++) {
        cv::Vec3d Xp = R * X[i] + T;
        double up = Kp(0, 0) * Xp[0] / Xp[2] + Kp(0, 2);
        double vp = Kp(1, 1) * Xp[1] / Xp[2] + Kp(1, 2);
        double c = std::round(up);
        blocked[i] = std::isfinite(distShadow[i]);
        lit[i] = hit[i] && !blocked[i] && Xp[2] > 0 && c >= 0 && c < PW && vp >= -0.5 && vp < PH - 0.5;
        column[i] = std::isfinite(c) ? (int)std::clamp(c, 0.0, PW - 1.0) : 0;
        shade[i] = std::clamp(normal[i].dot(toP[i]), 0.0, 1.0);
        double variation = 0.9 + 0.1 * rng.uniform(0.0, 1.0);     // small surface color variations
        albedo[i] = cv::Vec3d::all((isWall[i] ? 0.6 : 0.8) * variation);
        if (textured && hit[i] && !isWall[i])
            albedo[i] = variation * textureColor(*model, triangleIds[i], barycentric[2 * i], barycentric[2 * i + 1]);
    }
    // many textures are dark: scale them to a mean brightness of TEXTURE_BRIGHTNESS
    if (textured) {
        double sum = 0;
        int count = 0;
        for (int i = 0; i < N; i++) {
            if (hit[i] && !isWall[i]) {
                sum += albedo[i][0] + albedo[i][1] + albedo[i][2];
                count += 3;
            }
        }
        double gain = TEXTURE_BRIGHTNESS / std::max(sum / std::max(count, 1), 1e-9);
        for (int i = 0; i < N; i++)
            if (hit[i] && !isWall[i])
                for (int c = 0; c < 3; c++) albedo[i][c] = std::min(albedo[i][c] * gain, 1.0);
    }

    // Camera photo of a pattern (0 or 1 per point): average of the pixel rays, ambient light, slight blur and noise
    auto photo = [&](const Pattern &pattern) {
        cv::Mat img = cv::Mat::zeros(H, W, CV_64FC(channels));
        for (int y = 0; y < H * SS; y++) {
            for (int x = 0; x < W * SS; x++) {
                int i = y * W * SS + x;
                double light = 0.08 + 0.8 * shade[i] * lit[i] * pattern.value[column[i]];
                double *pixel = img.ptr<double>(y / SS) + (x / SS) * channels;
                for (int c = 0; c < channels; c++) pixel[c] += (hit[i] ? albedo[i][c] * light : 0.02) / (SS * SS);
            }
        }
        cv::GaussianBlur(img, img, cv::Size(0, 0), 0.6);
        cv::Mat noise(H, W, img.type());
        rng.fill(noise, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(0.01));
        cv::Mat result;
        img += noise;
        img.convertTo(result, CV_8U, 255);             // convertTo saturates to [0, 255]
        if (channels == 1) cv::cvtColor(result, result, cv::COLOR_GRAY2BGR);     // always BGR, like a real camera
        return result;
    };

    // Patterns: white, then each Gray code bit and its inverse
    std::vector<Pattern> patterns = {{"white", "white", std::vector<int>(PW, 1)}};
    for (int k = 0; k < NBITS; k++) {
        char file[32];
        std::snprintf(file, sizeof(file), "gray_%02d", k);
        Pattern bit{"bit " + std::to_string(k), file, std::vector<int>(PW)};
        Pattern inverse{"bit " + std::to_string(k) + " inverse", std::string(file) + "_inv", std::vector<int>(PW)};
        for (int x = 0; x < PW; x++) {
            bit.value[x] = ((x ^ (x >> 1)) >> (NBITS - 1 - k)) & 1;
            inverse.value[x] = 1 - bit.value[x];
        }
        patterns.push_back(bit);
        patterns.push_back(inverse);
    }
    std::vector<cv::Mat> photos;
    for (const Pattern &pattern : patterns) {
        photos.push_back(photo(pattern));
        cv::imwrite(out + "/" + pattern.file + ".png", photos.back());
    }

    // Same format as previous classes (camera as in class 10, R and T as in class 9). No distortion
    cv::FileStorage fs(out + "/calibration.yml", cv::FileStorage::WRITE);
    fs << "imageWidth" << W;
    fs << "imageHeight" << H;
    fs << "cameraMatrix" << cv::Mat(K);
    fs << "distCoeffs" << cv::Mat::zeros(1, 5, CV_64F);
    fs << "projectorWidth" << PW;
    fs << "projectorHeight" << PH;
    fs << "projectorMatrix" << cv::Mat(Kp);
    fs << "projectorDistCoeffs" << cv::Mat::zeros(1, 5, CV_64F);
    fs << "R" << cv::Mat(R);
    fs << "T" << cv::Mat(T);
    fs.release();

    int numLit = 0, numShadow = 0;
    for (int i = 0; i < N; i++) {
        numLit += lit[i];
        numShadow += hit[i] && blocked[i];
    }
    std::printf("Data saved in %s: %.0f %% of the image lit, %.0f %% in shadow\n",
                std::filesystem::path(out).lexically_normal().c_str(), 100.0 * numLit / N, 100.0 * numShadow / N);

    showScene(scene, *model, R, T, Cp, patterns, photos);
    return 0;
}
