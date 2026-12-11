# MIRAFLORES 911 — Simulador Educativo Sísmico 3D (PC05 - Computación Gráfica)

Simulador interactivo en 3D desarrollado con **Python, PyOpenGL y Pygame** que modela la propagación de ondas sísmicas ($8.0\text{ M}_\text{w}$) desde un epicentro marino hacia la costa y distrito de Miraflores (Lima, Perú), integrando topografía DEM real, visualización de respuesta estructural mediante shaders GLSL, sismograma en tiempo real y gestión de emergencias 911.

### Demo
https://drive.google.com/drive/folders/1qH7hod5lbdIt5afMn1RL_iaNYgnVt7KI?usp=sharing

---

## Capturas de Pantalla

### Vista Nocturna Iluminada y Propagación de Ondas (Ruido / P / S)
![Vista Nocturna y Ondas Sísmicas](docs/vista_nocturna.png)

### Sismograma Tiempo-Historia y Estación Acelerográfica IGP (Malecón)
![Sismograma y Ondas P/S](docs/ondas_ps_sismograma.png)

### Despacho de Unidades 911, Evacuación a Parques y Rescate Aéreo
![Emergencias 911 y Helicópteros](docs/emergencias_911.png)
---

## Arquitectura del Proyecto

```text
earthquake/
├── main.py                       # Punto de entrada principal
├── config.py                     # Gestión centralizada de rutas y constantes globales
├── requirements.txt              # Dependencias del entorno Python
├── docs/                         # Capturas de pantalla y documentación visual
├── src/
│   ├── core/
│   │   └── simulation.py         # Motor físico, propagación de ondas P/S, agentes y emergencias
│   ├── graphics/
│   │   ├── renderer.py           # Pipeline OpenGL 3.3 Core (instancing, iluminación, cámaras)
│   │   └── shaders.py            # Vertex/Fragment shaders GLSL (flexión estructural y ondas)
│   ├── ui/
│   │   └── hud.py                # HUD táctico 2D y sismograma tiempo-historia en tiempo real
│   └── audio/
│       └── audio_engine.py       # Síntesis procedural de alertas SASPe y retumbo sísmico
├── assets/
│   ├── meshes/                   # Malla 3D georreferenciada de Miraflores (.npz)
│   ├── maps/                     # Capas vectoriales y GIS (.json)
│   └── textures/                 # Ortofoto satelital y metadatos de georreferenciación
└── tools/
    └── generar_malla_gis_lima.py # Pipeline offline de reconstrucción de malla desde DEM (.tif)
