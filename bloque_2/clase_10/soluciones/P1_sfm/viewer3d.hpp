#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

// Cámara que dibuja el visor: pose del mundo a la cámara (X_cam = R·X + t) y color
struct ViewerCamera {
    cv::Mat R, t;
    cv::Scalar color;
};

// Visor 3D sencillo hecho con OpenCV (sin módulos extra): una cámara virtual gira alrededor del centro de la nube
// y la proyecta sobre una imagen. Además de los puntos dibuja las cámaras como pirámides.
// [arrastrar con el botón izquierdo] girar, [rueda o arrastrar con el derecho] zoom
struct Viewer3D {
    std::string window;
    std::vector<cv::Point3f> points;
    std::vector<cv::Vec3b> colors;
    std::vector<ViewerCamera> cameras;
    float cameraSize = 0.2f;
    cv::Point3f center;
    float distance = 1, yaw = 0, pitch = 0;
    int pointSize = 1;
    int dragging = 0;           // 0 nada, 1 girando, 2 zoom
    cv::Point lastMouse;
    bool changed = true;
    bool viewSet = false;        // la vista se coloca con la primera nube que tiene puntos
};

// Crea la ventana del visor
void viewerCreate(Viewer3D &v, const std::string &window, int pointSize);

// Cambia la nube que se muestra. La primera vez que recibe puntos coloca la vista detrás de la primera cámara y
// algo por encima, para que se vean las cámaras. Después mantiene el giro y el zoom que se hayan hecho con el ratón.
void viewerSetPoints(Viewer3D &v, const std::vector<cv::Point3f> &points, const std::vector<cv::Vec3b> &colors);

// Cambia las cámaras que se dibujan y el tamaño de la pirámide (en unidades de la escena)
void viewerSetCameras(Viewer3D &v, const std::vector<ViewerCamera> &cameras, float size);

// Vuelve a colocar la vista, centrada en la nube actual
void viewerResetView(Viewer3D &v);

// Dibuja la nube y las cámaras si ha cambiado algo (se llama en cada vuelta del bucle, antes de cv::waitKey)
void viewerRender(Viewer3D &v);
