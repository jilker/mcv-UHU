#include "viewer3d.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

// Ratón: [arrastrar con el botón izquierdo] girar, [rueda o arrastrar con el derecho] zoom
static void viewerMouse(int event, int x, int y, int flags, void *userdata)
{
    Viewer3D *v = (Viewer3D *)userdata;
    if (event == cv::EVENT_LBUTTONDOWN) v->dragging = 1;
    if (event == cv::EVENT_RBUTTONDOWN) v->dragging = 2;
    if (event == cv::EVENT_LBUTTONUP || event == cv::EVENT_RBUTTONUP) v->dragging = 0;
    if (event == cv::EVENT_MOUSEMOVE && v->dragging == 1) {
        v->yaw += 0.01f * (x - v->lastMouse.x);
        v->pitch = std::max(-1.5f, std::min(1.5f, v->pitch - 0.01f * (y - v->lastMouse.y)));
        v->changed = true;
    }
    if (event == cv::EVENT_MOUSEMOVE && v->dragging == 2) {
        v->distance *= std::exp(0.01f * (y - v->lastMouse.y));
        v->changed = true;
    }
    if (event == cv::EVENT_MOUSEWHEEL) {
        v->distance *= cv::getMouseWheelDelta(flags) > 0 ? 0.9f : 1.1f;
        v->changed = true;
    }
    v->lastMouse = cv::Point(x, y);
}

// Crea la ventana del visor
void viewerCreate(Viewer3D &v, const std::string &window, int pointSize)
{
    v.window = window;
    v.pointSize = pointSize;
    cv::namedWindow(window);
    cv::setMouseCallback(window, viewerMouse, &v);
}

// Cambia la nube que se muestra. La primera vez que recibe puntos coloca la vista detrás de la primera cámara y
// algo por encima, para que se vean las cámaras.
void viewerSetPoints(Viewer3D &v, const std::vector<cv::Point3f> &points, const std::vector<cv::Vec3b> &colors)
{
    v.points = points;
    v.colors = colors;
    v.changed = true;
    if (v.viewSet || points.empty()) return;
    std::vector<float> xs, ys, zs;              // centro = mediana de cada coordenada (no le afectan los puntos sueltos)
    for (const cv::Point3f &p : points) {
        xs.push_back(p.x);
        ys.push_back(p.y);
        zs.push_back(p.z);
    }
    for (std::vector<float> *c : {&xs, &ys, &zs})
        std::nth_element(c->begin(), c->begin() + c->size() / 2, c->end());
    v.center = cv::Point3f(xs[xs.size() / 2], ys[ys.size() / 2], zs[zs.size() / 2]);
    v.distance = std::max(1e-6, 2 * cv::norm(v.center));
    v.yaw = 0;
    v.pitch = 0.4f;
    v.viewSet = true;
}

// Cambia las cámaras que se dibujan y el tamaño de la pirámide (en unidades de la escena)
void viewerSetCameras(Viewer3D &v, const std::vector<ViewerCamera> &cameras, float size)
{
    v.cameras = cameras;
    v.cameraSize = size;
    v.changed = true;
}

// Vuelve a colocar la vista, centrada en la nube actual
void viewerResetView(Viewer3D &v)
{
    v.viewSet = false;
    viewerSetPoints(v, std::vector<cv::Point3f>(v.points), std::vector<cv::Vec3b>(v.colors));
}

// Pasa un punto de la escena al sistema de la cámara virtual del visor
static cv::Point3f toView(const Viewer3D &v, const cv::Point3f &p)
{
    float cy = std::cos(v.yaw), sy = std::sin(v.yaw), cp = std::cos(v.pitch), sp = std::sin(v.pitch);
    cv::Point3f d = p - v.center;
    float x = cy * d.x + sy * d.z, z = -sy * d.x + cy * d.z;          // giro alrededor del eje Y
    float y = cp * d.y - sp * z;
    z = sp * d.y + cp * z + v.distance;                                 // giro alrededor del eje X
    return cv::Point3f(x, y, z);
}

// Dibuja la nube y las cámaras si ha cambiado algo (se llama en cada vuelta del bucle, antes de cv::waitKey)
void viewerRender(Viewer3D &v)
{
    if (!v.changed) return;
    v.changed = false;
    const int w = 800, h = 600;
    const float f = 0.8f * w;
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(40, 40, 40));
    std::vector<std::pair<float, int>> order;   // (profundidad, índice): se pinta de lejos a cerca
    std::vector<cv::Point2f> projected(v.points.size());
    for (size_t i = 0; i < v.points.size(); i++) {
        cv::Point3f q = toView(v, v.points[i]);
        if (q.z <= 0.01f * v.distance) continue;
        projected[i] = cv::Point2f(f * q.x / q.z + w / 2, f * q.y / q.z + h / 2);
        order.push_back({q.z, (int)i});
    }
    std::stable_sort(order.begin(), order.end(), [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
        return a.first > b.first;
    });
    for (const std::pair<float, int> &o : order) {
        cv::Point p(cvRound(projected[o.second].x), cvRound(projected[o.second].y));
        if (p.x < 0 || p.y < 0 || p.x >= w || p.y >= h) continue;
        const cv::Vec3b &c = v.colors[o.second];
        if (v.pointSize <= 1)
            img.at<cv::Vec3b>(p) = c;
        else
            cv::circle(img, p, v.pointSize - 1, cv::Scalar(c[0], c[1], c[2]), cv::FILLED);
    }
    // cámaras: pirámide con el vértice en el centro óptico y la base hacia donde mira
    float s = v.cameraSize;
    std::vector<cv::Point3d> corners = {{0, 0, 0}, {-s, -0.75 * s, s}, {s, -0.75 * s, s}, {s, 0.75 * s, s},
                                        {-s, 0.75 * s, s}};
    std::vector<std::pair<int, int>> edges = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {2, 3}, {3, 4}, {4, 1}};
    for (const ViewerCamera &cam : v.cameras) {
        cv::Mat R, t;
        cam.R.convertTo(R, CV_64F);
        cam.t.convertTo(t, CV_64F);
        std::vector<cv::Point2f> p;
        bool visible = true;
        for (const cv::Point3d &c : corners) {
            cv::Mat pointCam(cv::Vec3d(c.x, c.y, c.z));
            cv::Mat world = R.t() * (pointCam - t.reshape(1, 3));            // X = R^T (X_cam - t)
            cv::Point3f q = toView(v, cv::Point3f(world.at<double>(0), world.at<double>(1), world.at<double>(2)));
            if (q.z <= 0.01f * v.distance) visible = false;
            p.push_back(cv::Point2f(f * q.x / q.z + w / 2, f * q.y / q.z + h / 2));
        }
        if (!visible) continue;
        for (const std::pair<int, int> &e : edges)
            cv::line(img, p[e.first], p[e.second], cam.color, 1, cv::LINE_AA);
    }
    cv::putText(img, cv::format("%d points, %d cameras   [drag] rotate   [wheel / right drag] zoom   [r] reset view",
                                (int)v.points.size(), (int)v.cameras.size()),
                cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 0), 1);
    cv::imshow(v.window, img);
}
