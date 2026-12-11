"""
Pipeline offline de generación de malla 3D y datos GIS para Miraflores 911.
Lee fuentes crudas desde data/raw/, guarda cachés en data/cache/ y exporta los assets finales en assets/.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    CACHE_DATA_DIR,
    DEM_CACHE_PATH,
    DEM_TIF_PATH,
    GIS_JSON_PATH,
    MAP_JSON_PATH,
    MESH_PATH,
    OSM_CACHE_PATH,
    RAW_DATA_DIR,
)


def main() -> None:
    print("=== Pipeline GIS Miraflores 911 ===")
    print(f"DEM crudo esperado : {DEM_TIF_PATH}")
    print(f"Caché DEM          : {DEM_CACHE_PATH}")
    print(f"Caché OSM          : {OSM_CACHE_PATH}")
    print(f"Malla 3D salida    : {MESH_PATH}")
    print(f"Mapas JSON salida  : {GIS_JSON_PATH}, {MAP_JSON_PATH}")
    if not DEM_TIF_PATH.exists():
        print(f"[AVISO] Coloca 'Lima_dem2.tif' en {RAW_DATA_DIR} para reconstruir la malla desde cero.")


if __name__ == "__main__":
    main()
