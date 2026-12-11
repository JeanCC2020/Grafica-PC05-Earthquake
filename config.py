from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"
TOOLS_DIR = BASE_DIR / "tools"

# Rutas de Assets listos para producción
MESHES_DIR = ASSETS_DIR / "meshes"
MAPS_DIR = ASSETS_DIR / "maps"
TEXTURES_DIR = ASSETS_DIR / "textures"

MESH_PATH = MESHES_DIR / "miraflores_3d_mesh.npz"
GIS_JSON_PATH = MAPS_DIR / "miraflores_gis.json"
MAP_JSON_PATH = MAPS_DIR / "miraflores_map.json"
SAT_IMAGE_PATH = TEXTURES_DIR / "lima_satellite.jpg"
SAT_META_PATH = TEXTURES_DIR / "lima_satellite_meta.json"

# Rutas de Datos crudos y caché (usadas por tools/generar_malla_gis_lima.py)
RAW_DATA_DIR = DATA_DIR / "raw"
CACHE_DATA_DIR = DATA_DIR / "cache"

DEM_TIF_PATH = RAW_DATA_DIR / "Lima_dem2.tif"
DEM_CACHE_PATH = CACHE_DATA_DIR / "dem_lima_cache.npz"
OSM_CACHE_PATH = CACHE_DATA_DIR / "osm_lima_cache.json"

# Constantes de ventana y renderizado
DEFAULT_WIDTH = 1366
DEFAULT_HEIGHT = 768
WINDOW_TITLE = "MIRAFLORES 911 — Simulador Educativo de Sismo 8.0 Mw y Tsunami (Costa Verde)"


def resolve_asset(filename: str) -> Path:
    """Busca un asset en la estructura modular (assets/*) o en la raíz por compatibilidad."""
    mapping = {
        "miraflores_3d_mesh.npz": MESH_PATH,
        "miraflores_gis.json": GIS_JSON_PATH,
        "miraflores_map.json": MAP_JSON_PATH,
        "lima_satellite.jpg": SAT_IMAGE_PATH,
        "lima_satellite_meta.json": SAT_META_PATH,
        "Lima_dem2.tif": DEM_TIF_PATH,
        "dem_lima_cache.npz": DEM_CACHE_PATH,
        "osm_lima_cache.json": OSM_CACHE_PATH,
    }
    if filename in mapping and mapping[filename].exists():
        return mapping[filename]
    for sub in (MESHES_DIR, MAPS_DIR, TEXTURES_DIR, RAW_DATA_DIR, CACHE_DATA_DIR, BASE_DIR):
        candidate = sub / filename
        if candidate.exists():
            return candidate
    return mapping.get(filename, BASE_DIR / filename)
