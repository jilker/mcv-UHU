Cada carpeta contiene las imagenes de una secuencia (en orden) y calibration.yml con la K de la camara (la misma
para todas las imagenes).

  castle         : 30 vistas del patio de un castillo (castle-P30, Strecha et al. 2008, EPFL).
  fountain       : 11 vistas de una fuente (fountain-P11, Strecha et al. 2008, EPFL).
  herzjesu       : 25 vistas de la fachada de una iglesia (Herz-Jesu-P25, Strecha et al. 2008, EPFL).
  south_building : 61 vistas alrededor de un edificio (las primeras de south-building, datasets de COLMAP,
                   Schonberger et al.).
  temple         : 46 vistas en anillo alrededor de una maqueta (templeRing, Middlebury Multi-View, Seitz et al.).

Ejemplo (python):
  cd practicas/P1_sfm   (o soluciones/P1_sfm)
  python3 sfm.py ../../data/fountain
