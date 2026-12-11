# MIRAFLORES 911 — Simulador Educativo Sísmico 3D

## Ejecución
```bash
pip install -r requirements.txt
python main.py
```

## Ubicación de archivos de mapa y malla 3D
- Coloca `miraflores_3d_mesh.npz` en `assets/meshes/`
- Coloca `miraflores_gis.json` y `miraflores_map.json` en `assets/maps/`
- Coloca `lima_satellite.jpg` y `lima_satellite_meta.json` en `assets/textures/`
- Coloca `Lima_dem2.tif` en `data/raw/` si deseas regenerar la malla con `python tools/generar_malla_gis_lima.py`
