// Carving viewer: OpenCV window with photo and mask, Open3D window with the voxels and the current camera.
// occupied: resolution^3 values (1 = occupied), voxel (i, j, k) at (i * resolution + j) * resolution + k,
// voxel (0, 0, 0) has its corner at (-halfSize, -halfSize, -halfSize).
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "open3d_local.hpp"

class CarvingViewer
{
public:
    CarvingViewer(const cv::Matx33d &K, const cv::Size &size, int resolution, double halfSize)
        : K_(K), size_(size), n_(resolution), halfSize_(halfSize), voxelSize_(2 * halfSize / resolution)
    {
        vis_.CreateVisualizerWindow("visual hull", WIDTH, HEIGHT);
        lines_ = std::make_shared<open3d::geometry::LineSet>();
        showVoxels(std::vector<uint8_t>(n_ * n_ * n_, 1));             // full grid
        vis_.RegisterKeyCallback(' ', [this](open3d::visualization::Visualizer *) { return press(' '); });
        vis_.RegisterKeyCallback('C', [this](open3d::visualization::Visualizer *) { return press('c'); });
    }

    ~CarvingViewer()
    {
        vis_.DestroyVisualizerWindow();
        cv::destroyAllWindows();
    }

    // Shows photo and mask of a view and draws its camera. Pose: X_camera = R * X_object + T
    void showView(const cv::Mat &photo, const cv::Mat &mask, const cv::Matx33d &R, const cv::Vec3d &T,
                  const std::string &label)
    {
        cv::Mat maskColor;
        cv::cvtColor(mask, maskColor, cv::COLOR_GRAY2BGR);
        cv::hconcat(photo, maskColor, image_);
        image_ = fitToScreen(image_);
        label_ = label;
        R_ = R;
        T_ = T;
        cameraLines();
        if (!first_) {
            vis_.UpdateGeometry(lines_);
        } else {                                        // initial viewpoint: first camera
            first_ = false;
            vis_.AddGeometry(lines_);
            cv::Vec3d center = -(R.t() * T), up = -(R.t() * cv::Vec3d(0, 1, 0));
            open3d::visualization::ViewControl &viewControl = vis_.GetViewControl();
            viewControl.SetLookat(Eigen::Vector3d(0, 0, 0));
            viewControl.SetFront(Eigen::Vector3d(center[0], center[1], center[2]).normalized());
            viewControl.SetUp(Eigen::Vector3d(up[0], up[1], up[2]));
            viewControl.SetZoom(0.7);
        }
    }

    void showVoxels(const std::vector<uint8_t> &occupied)
    {
        bool first = !grid_;                            // first time: fit the view to the grid
        if (!first) {
            vis_.RemoveGeometry(grid_, false);
            vis_.RemoveGeometry(edges_, false);
        }
        surfaceVoxelGrid(occupied);
        vis_.AddGeometry(grid_, first);
        vis_.AddGeometry(edges_, false);
    }

    // true on [SPACE], false on [ESC] or closed window
    bool waitSpace(const std::string &action) { return waitKey("[SPACE] " + action, true); }

    void waitEsc(const std::string &text) { waitKey(text + ", [ESC] exit", false); }

private:
    static const int WIDTH = 1024, HEIGHT = 768;        // 3D viewer size
    static const int MAX_WINDOW_WIDTH = 1024;           // OpenCV window, in pixels

    // Event loop of both windows (instead of vis.Run()). [C] looks through the current camera
    bool waitKey(const std::string &action, bool space)
    {
        cv::Mat canvas = image_.clone();
        cv::putText(canvas, label_ + ": " + action + ", [C] look through camera", cv::Point(10, 25),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        cv::imshow("view", canvas);
        pressed_ = 0;
        while (vis_.PollEvents()) {
            int key = cv::waitKey(10);
            if (key < 0) key = pressed_;                // key pressed in the 3D viewer
            pressed_ = 0;
            if (key == 'c' || key == 'C') viewFromCamera();
            else if (key == ' ' && space) return true;
            else if (key == 27) return false;
        }
        return false;
    }

    bool press(int key)
    {
        pressed_ = key;
        return false;
    }

    static cv::Mat fitToScreen(const cv::Mat &img)
    {
        double scale = (double)MAX_WINDOW_WIDTH / img.cols;
        if (scale >= 1) return img;
        cv::Mat small;
        cv::resize(img, small, cv::Size(), scale, scale, cv::INTER_AREA);
        return small;
    }

    // Only surface voxels (faster), colored by height, plus their edges (each shared edge once)
    void surfaceVoxelGrid(const std::vector<uint8_t> &occupied)
    {
        const int n = n_;
        auto isOccupied = [&](int i, int j, int k) {
            return i >= 0 && j >= 0 && k >= 0 && i < n && j < n && k < n && occupied[(i * n + j) * n + k];
        };
        grid_ = std::make_shared<open3d::geometry::VoxelGrid>();
        grid_->voxel_size_ = voxelSize_;
        grid_->origin_ = Eigen::Vector3d::Constant(-halfSize_);
        edges_ = std::make_shared<open3d::geometry::LineSet>();
        std::unordered_map<int64_t, int> nodes;         // corner -> LineSet point
        std::unordered_set<int64_t> done;               // edges already added
        auto node = [&](int i, int j, int k) {
            int64_t key = ((int64_t)i * (n + 1) + j) * (n + 1) + k;
            auto it = nodes.find(key);
            if (it != nodes.end()) return it->second;
            edges_->points_.emplace_back(i * voxelSize_ - halfSize_, j * voxelSize_ - halfSize_,
                                         k * voxelSize_ - halfSize_);
            return nodes[key] = (int)edges_->points_.size() - 1;
        };
        cv::Mat levels(n, 1, CV_8U), colors;            // viridis color of each height k
        for (int k = 0; k < n; k++) levels.at<uchar>(k) = cv::saturate_cast<uchar>(255.0 * (k + 0.5) / n);
        cv::applyColorMap(levels, colors, cv::COLORMAP_VIRIDIS);
        const int cornerPairs[12][6] = {{0, 0, 0, 1, 0, 0}, {0, 1, 0, 1, 1, 0}, {0, 0, 1, 1, 0, 1}, {0, 1, 1, 1, 1, 1},
                                        {0, 0, 0, 0, 1, 0}, {1, 0, 0, 1, 1, 0}, {0, 0, 1, 0, 1, 1}, {1, 0, 1, 1, 1, 1},
                                        {0, 0, 0, 0, 0, 1}, {1, 0, 0, 1, 0, 1}, {0, 1, 0, 0, 1, 1}, {1, 1, 0, 1, 1, 1}};
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    if (!isOccupied(i, j, k)) continue;
                    if (isOccupied(i - 1, j, k) && isOccupied(i + 1, j, k) && isOccupied(i, j - 1, k) &&
                        isOccupied(i, j + 1, k) && isOccupied(i, j, k - 1) && isOccupied(i, j, k + 1))
                        continue;                       // inside
                    cv::Vec3b c = colors.at<cv::Vec3b>(k);
                    grid_->AddVoxel(open3d::geometry::Voxel(Eigen::Vector3i(i, j, k),
                                                            Eigen::Vector3d(c[2], c[1], c[0]) / 255.0));
                    for (const int *p : cornerPairs) {
                        int a = node(i + p[0], j + p[1], k + p[2]), b = node(i + p[3], j + p[4], k + p[5]);
                        if (done.insert((int64_t)a * (1 << 30) + b).second) edges_->lines_.emplace_back(a, b);
                    }
                }
            }
        }
        edges_->PaintUniformColor(Eigen::Vector3d(0.15, 0.15, 0.15));
    }

    // Camera frustum (5 cm deep) in object coordinates
    void cameraLines()
    {
        std::vector<cv::Vec3d> points = {cv::Vec3d(0, 0, 0)};
        for (cv::Vec3d corner : {cv::Vec3d(0, 0, 1), cv::Vec3d(size_.width, 0, 1),
                                 cv::Vec3d(size_.width, size_.height, 1), cv::Vec3d(0, size_.height, 1)})
            points.push_back(K_.inv() * corner * 0.05);
        lines_->points_.clear();
        for (const cv::Vec3d &p : points) {
            cv::Vec3d X = R_.t() * (p - T_);
            lines_->points_.emplace_back(X[0], X[1], X[2]);
        }
        lines_->lines_ = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {2, 3}, {3, 4}, {4, 1}};
        lines_->PaintUniformColor(Eigen::Vector3d(0.9, 0.1, 0.1));
    }

    // [C]: view through the current camera (K scaled to the viewer size)
    void viewFromCamera()
    {
        double scale = (double)HEIGHT / size_.height;
        open3d::camera::PinholeCameraParameters params;
        params.intrinsic_.SetIntrinsics(WIDTH, HEIGHT, K_(0, 0) * scale, K_(1, 1) * scale,
                                        (WIDTH - 1) / 2.0 + (K_(0, 2) - (size_.width - 1) / 2.0) * scale,
                                        (HEIGHT - 1) / 2.0 + (K_(1, 2) - (size_.height - 1) / 2.0) * scale);
        params.extrinsic_ = Eigen::Matrix4d::Identity();
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) params.extrinsic_(r, c) = R_(r, c);
            params.extrinsic_(r, 3) = T_[r];
        }
        vis_.GetViewControl().ConvertFromPinholeCameraParameters(params, true);
    }

    cv::Matx33d K_;
    cv::Size size_;
    int n_;
    double halfSize_, voxelSize_;
    cv::Matx33d R_;                                     // current view pose
    cv::Vec3d T_;
    cv::Mat image_;                                     // current photo and mask
    std::string label_;
    bool first_ = true;
    int pressed_ = 0;
    open3d::visualization::VisualizerWithKeyCallback vis_;
    std::shared_ptr<open3d::geometry::VoxelGrid> grid_;
    std::shared_ptr<open3d::geometry::LineSet> edges_, lines_;
};

// Saves the occupied voxels (e.g. .ply), returns how many
inline int saveVoxels(const std::vector<uint8_t> &occupied, int resolution, double halfSize, const std::string &path)
{
    open3d::geometry::VoxelGrid grid;
    grid.voxel_size_ = 2 * halfSize / resolution;
    grid.origin_ = Eigen::Vector3d::Constant(-halfSize);
    for (int i = 0; i < resolution; i++)
        for (int j = 0; j < resolution; j++)
            for (int k = 0; k < resolution; k++)
                if (occupied[(i * resolution + j) * resolution + k])
                    grid.AddVoxel(open3d::geometry::Voxel(Eigen::Vector3i(i, j, k), Eigen::Vector3d(0.5, 0.5, 0.5)));
    open3d::io::WriteVoxelGrid(path, grid);
    return (int)grid.voxels_.size();
}
