import ctypes
import inspect
import json
import math
import os
import sys

if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
import numpy as np
import pygame
from PIL import Image
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader

from config import DEFAULT_HEIGHT, DEFAULT_WIDTH, WINDOW_TITLE, resolve_asset
from src.audio import audio_engine
from src.core.simulation import EducationalSeismicSimulation
from src.graphics.shaders import (
    FRAGMENT_SHADER_CITY,
    FRAGMENT_SHADER_HUD,
    VERTEX_SHADER_CITY,
    VERTEX_SHADER_HUD,
)
from src.ui import hud


def _create_audio_engine():
    for cls_name in ("ProceduralAudioEngine", "SeismicAudioEngine", "AudioEngine"):
        if hasattr(audio_engine, cls_name):
            return getattr(audio_engine, cls_name)()
    for _, obj in inspect.getmembers(audio_engine, inspect.isclass):
        if obj.__module__ == audio_engine.__name__:
            return obj()

    class _DummyAudio:
        def play(self, *args, **kwargs):
            pass
        def update(self, *args, **kwargs):
            pass
        def shutdown(self):
            pass

    return _DummyAudio()


def _create_hud(width: int, height: int):
    for cls_name in ("EducationalHUD", "EducationalHudOverlay"):
        if hasattr(hud, cls_name):
            return getattr(hud, cls_name)(width, height)
    for _, obj in inspect.getmembers(hud, inspect.isclass):
        if obj.__module__ == hud.__name__:
            return obj(width, height)
    raise ImportError("No se encontró la clase HUD en hud.py")


def create_unit_cube():
    vertices = np.array([
        -0.5, -0.5,  0.5,  0.0,  0.0,  1.0,
         0.5, -0.5,  0.5,  0.0,  0.0,  1.0,
         0.5,  0.5,  0.5,  0.0,  0.0,  1.0,
        -0.5,  0.5,  0.5,  0.0,  0.0,  1.0,
        -0.5, -0.5, -0.5,  0.0,  0.0, -1.0,
        -0.5,  0.5, -0.5,  0.0,  0.0, -1.0,
         0.5,  0.5, -0.5,  0.0,  0.0, -1.0,
         0.5, -0.5, -0.5,  0.0,  0.0, -1.0,
        -0.5,  0.5, -0.5,  0.0,  1.0,  0.0,
        -0.5,  0.5,  0.5,  0.0,  1.0,  0.0,
         0.5,  0.5,  0.5,  0.0,  1.0,  0.0,
         0.5,  0.5, -0.5,  0.0,  1.0,  0.0,
        -0.5, -0.5, -0.5,  0.0, -1.0,  0.0,
         0.5, -0.5, -0.5,  0.0, -1.0,  0.0,
         0.5, -0.5,  0.5,  0.0, -1.0,  0.0,
        -0.5, -0.5,  0.5,  0.0, -1.0,  0.0,
         0.5, -0.5, -0.5,  1.0,  0.0,  0.0,
         0.5,  0.5, -0.5,  1.0,  0.0,  0.0,
         0.5,  0.5,  0.5,  1.0,  0.0,  0.0,
         0.5, -0.5,  0.5,  1.0,  0.0,  0.0,
        -0.5, -0.5, -0.5, -1.0,  0.0,  0.0,
        -0.5, -0.5,  0.5, -1.0,  0.0,  0.0,
        -0.5,  0.5,  0.5, -1.0,  0.0,  0.0,
        -0.5,  0.5, -0.5, -1.0,  0.0,  0.0,
    ], dtype=np.float32)

    indices = np.array([
        0, 1, 2, 2, 3, 0,
        4, 5, 6, 6, 7, 4,
        8, 9, 10, 10, 11, 8,
        12, 13, 14, 14, 15, 12,
        16, 17, 18, 18, 19, 16,
        20, 21, 22, 22, 23, 20,
    ], dtype=np.uint32)
    return vertices, indices


def perspective_matrix(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = -1.0
    m[3, 2] = (2.0 * far * near) / (near - far)
    return m


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 0], m[2, 0] = s
    m[0, 1], m[1, 1], m[2, 1] = u
    m[0, 2], m[1, 2], m[2, 2] = -f
    m[3, 0] = -np.dot(s, eye)
    m[3, 1] = -np.dot(u, eye)
    m[3, 2] = np.dot(f, eye)
    return m


class MirafloresRendererApp:
    def __init__(self, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> None:
        self.width = width
        self.height = height
        self.is_fullscreen = False
        self.view_mode = 2  # Iniciar en Modo Táctico 911 por defecto

        pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.set_caption(WINDOW_TITLE)
        self.screen = pygame.display.set_mode((self.width, self.height), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
        fb_w, fb_h = self._get_framebuffer_size()
        if fb_w > 0 and fb_h > 0:
            self.width, self.height = fb_w, fb_h
        glViewport(0, 0, self.width, self.height)

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        self.city_shader = compileProgram(
            compileShader(VERTEX_SHADER_CITY, GL_VERTEX_SHADER),
            compileShader(FRAGMENT_SHADER_CITY, GL_FRAGMENT_SHADER),
        )
        self.hud_shader = compileProgram(
            compileShader(VERTEX_SHADER_HUD, GL_VERTEX_SHADER),
            compileShader(FRAGMENT_SHADER_HUD, GL_FRAGMENT_SHADER),
        )

        self.audio = _create_audio_engine()
        self.sim = EducationalSeismicSimulation(self.audio)
        self.hud = _create_hud(self.width, self.height)

        self.has_sat_tex = 0
        self.sat_bounds = [-140.0, 140.0, -125.0, 125.0]
        self.sat_meta = {}
        self.sat_tex = self._load_satellite_texture()

        self._setup_buffers()

        ground_kennedy = self.sim.get_terrain_y(-0.8, 1.4)
        self.cam_target = np.array([-3.5, ground_kennedy, 2.0], dtype=np.float32)
        self.cam_yaw = np.radians(22.0)
        self.cam_pitch = np.radians(34.0)
        self.cam_dist = 34.0
        self.target_cam_target = self.cam_target.copy()
        self.target_cam_yaw = self.cam_yaw
        self.target_cam_pitch = self.cam_pitch
        self.target_cam_dist = self.cam_dist
        self.dragging = False
        self.last_mouse = (0, 0)

    def _find_asset(self, filename: str) -> str:
        return str(resolve_asset(filename))

    def _load_satellite_texture(self) -> int:
        sat_img_path = self._find_asset("lima_satellite.jpg")
        sat_meta_path = self._find_asset("lima_satellite_meta.json")
        if not (os.path.exists(sat_img_path) and os.path.exists(sat_meta_path)):
            return 0
        try:
            with open(sat_meta_path, "r", encoding="utf-8") as f:
                self.sat_meta = json.load(f)
            self.sat_bounds = [
                float(self.sat_meta["min_x"]),
                float(self.sat_meta["max_x"]),
                float(self.sat_meta["min_z"]),
                float(self.sat_meta["max_z"]),
            ]
            img = Image.open(sat_img_path).convert("RGB")
            raw = np.array(img, dtype=np.uint8)
            h, w, _ = raw.shape
            tex = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, raw)
            self.has_sat_tex = 1
            return tex
        except Exception:
            return 0

    def _nudge_sat_bounds(self, dx: float, dz: float, scale: float = 0.0) -> None:
        cx = 0.5 * (self.sat_bounds[0] + self.sat_bounds[1]) + dx
        cz = 0.5 * (self.sat_bounds[2] + self.sat_bounds[3]) + dz
        half_w = 0.5 * (self.sat_bounds[1] - self.sat_bounds[0]) * (1.0 + scale)
        half_h = 0.5 * (self.sat_bounds[3] - self.sat_bounds[2]) * (1.0 + scale)
        self.sat_bounds = [cx - half_w, cx + half_w, cz - half_h, cz + half_h]
        self.sim.status_banner = (
            f"Ortofoto Bounds: X[{self.sat_bounds[0]:.1f}, {self.sat_bounds[1]:.1f}] "
            f"Z[{self.sat_bounds[2]:.1f}, {self.sat_bounds[3]:.1f}]"
        )
        sat_meta_path = str(resolve_asset("lima_satellite_meta.json"))
        if os.path.exists(sat_meta_path):
            try:
                self.sat_meta["min_x"] = self.sat_bounds[0]
                self.sat_meta["max_x"] = self.sat_bounds[1]
                self.sat_meta["min_z"] = self.sat_bounds[2]
                self.sat_meta["max_z"] = self.sat_bounds[3]
                with open(sat_meta_path, "w", encoding="utf-8") as f:
                    json.dump(self.sat_meta, f, indent=2)
            except Exception:
                pass

    def _setup_buffers(self) -> None:
        verts, indices = create_unit_cube()
        self.index_count = len(indices)

        self.city_vao = glGenVertexArrays(1)
        glBindVertexArray(self.city_vao)

        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)

        ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, None)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, np.ctypeslib.ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)

        mesh_probe = self._find_asset("miraflores_3d_mesh.npz")
        if not os.path.exists(mesh_probe) and len(self.sim.city_offsets) == 0:
            self.sim.build_fallback_procedural_city()
        self.static_count = len(self.sim.city_offsets)
        self.max_instances = self.static_count + 3800
        self.offsets_buf = np.zeros((self.max_instances, 3), dtype=np.float32)
        self.scales_buf = np.zeros((self.max_instances, 3), dtype=np.float32)
        self.colors_buf = np.zeros((self.max_instances, 3), dtype=np.float32)
        self.types_buf = np.zeros((self.max_instances, 1), dtype=np.float32)

        self.offsets_buf[:self.static_count] = self.sim.city_offsets
        self.scales_buf[:self.static_count] = self.sim.city_scales
        self.colors_buf[:self.static_count] = self.sim.city_colors
        self.types_buf[:self.static_count, 0] = self.sim.city_types

        self.vbo_offsets = self._create_instanced_vbo(2, 3, self.offsets_buf)
        self.vbo_scales = self._create_instanced_vbo(3, 3, self.scales_buf)
        self.vbo_colors = self._create_instanced_vbo(4, 3, self.colors_buf)
        self.vbo_types = self._create_instanced_vbo(5, 1, self.types_buf)

        self.mesh_vertex_count = 0
        mesh_path = self._find_asset("miraflores_3d_mesh.npz")
        if os.path.exists(mesh_path):
            mdata = np.load(mesh_path)
            m_verts = np.ascontiguousarray(mdata["vertices"], dtype=np.float32)
            m_norms = np.ascontiguousarray(mdata["normals"], dtype=np.float32)
            m_cols = np.ascontiguousarray(mdata["colors"], dtype=np.float32)
            m_types = np.ascontiguousarray(mdata["types"], dtype=np.float32).reshape(-1, 1)
            m_heights = np.ascontiguousarray(mdata["heights"], dtype=np.float32) if "heights" in mdata else np.zeros(len(m_verts), dtype=np.float32)
            m_scale_dummy = np.ascontiguousarray(
                np.column_stack([m_heights, np.ones_like(m_heights), np.ones_like(m_heights)]),
                dtype=np.float32,
            )

            # Sincronizar el relieve real del .tif con la simulación para que nada flote
            self.sim.bind_terrain_mesh(m_verts, m_norms, mdata["types"].astype(np.float32))

            self.mesh_vertex_count = len(m_verts)
            self.mesh_vao = glGenVertexArrays(1)
            glBindVertexArray(self.mesh_vao)

            for loc, arr in [(0, m_verts), (1, m_norms), (2, m_verts), (3, m_scale_dummy), (4, m_cols), (5, m_types)]:
                buf = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, buf)
                glBufferData(GL_ARRAY_BUFFER, arr.nbytes, arr, GL_STATIC_DRAW)
                glVertexAttribPointer(loc, arr.shape[1], GL_FLOAT, GL_FALSE, 0, None)
                glEnableVertexAttribArray(loc)

        quad = np.array([
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 1.0, 1.0,
             1.0,  1.0, 1.0, 0.0,
            -1.0,  1.0, 0.0, 0.0,
        ], dtype=np.float32)
        q_idx = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint32)

        self.hud_vao = glGenVertexArrays(1)
        glBindVertexArray(self.hud_vao)
        hvbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, hvbo)
        glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_STATIC_DRAW)
        hebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, hebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, q_idx.nbytes, q_idx, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, None)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, np.ctypeslib.ctypes.c_void_p(8))
        glEnableVertexAttribArray(1)

        self.hud_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.hud_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

    def _create_instanced_vbo(self, location: int, components: int, data: np.ndarray) -> int:
        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STREAM_DRAW)
        glVertexAttribPointer(location, components, GL_FLOAT, GL_FALSE, 0, None)
        glEnableVertexAttribArray(location)
        glVertexAttribDivisor(location, 1)
        return vbo

    def _get_framebuffer_size(self) -> tuple:
        try:
            fb_w, fb_h = pygame.display.get_window_size()
            if fb_w > 0 and fb_h > 0:
                return int(fb_w), int(fb_h)
        except Exception:
            pass
        disp_surf = pygame.display.get_surface()
        if disp_surf is not None:
            return disp_surf.get_size()
        return self.width, self.height

    def resize(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            return
        self.width = int(width)
        self.height = int(height)
        glViewport(0, 0, self.width, self.height)
        if hasattr(self, "hud") and self.hud is not None:
            self.hud.resize(self.width, self.height)

    def _sync_window_size(self) -> tuple:
        fb_w, fb_h = self._get_framebuffer_size()
        if fb_w > 0 and fb_h > 0 and (
            (fb_w, fb_h) != (self.width, self.height)
            or (self.hud.width, self.hud.height) != (fb_w, fb_h)
        ):
            self.resize(fb_w, fb_h)
        return fb_w, fb_h

    def _toggle_fullscreen(self) -> None:
        self.is_fullscreen = not self.is_fullscreen
        self.hud.is_fullscreen = self.is_fullscreen
        if self.is_fullscreen:
            cur_w, cur_h = self._get_framebuffer_size()
            if cur_w > 0 and cur_h > 0:
                self._windowed_size = (cur_w, cur_h)
            desktop_sizes = pygame.display.get_desktop_sizes()
            target_w, target_h = desktop_sizes[0] if desktop_sizes else (1920, 1080)
            try:
                self.screen = pygame.display.set_mode(
                    (0, 0),
                    pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN,
                )
            except pygame.error:
                self.screen = pygame.display.set_mode(
                    (target_w, target_h),
                    pygame.OPENGL | pygame.DOUBLEBUF | pygame.NOFRAME,
                )
                if sys.platform == "win32":
                    try:
                        hwnd = pygame.display.get_wm_info().get("window")
                        if hwnd:
                            ctypes.windll.user32.SetWindowPos(hwnd, 0, 0, 0, target_w, target_h, 0x0004)
                    except Exception:
                        pass
        else:
            win_w, win_h = getattr(self, "_windowed_size", (DEFAULT_WIDTH, DEFAULT_HEIGHT))
            self.screen = pygame.display.set_mode(
                (win_w, win_h),
                pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
            )
            if sys.platform == "win32":
                try:
                    hwnd = pygame.display.get_wm_info().get("window")
                    if hwnd:
                        ctypes.windll.user32.ShowWindow(hwnd, 9)
                except Exception:
                    pass
        fb_w, fb_h = self._get_framebuffer_size()
        self.resize(fb_w, fb_h)

    def _cycle_view_mode(self) -> None:
        self.view_mode = (self.view_mode + 1) % 3
        names = ["VISTA NOCTURNA ILUMINADA (CIUDAD DE NOCHE)", "SATÉLITE DIURNO (COMPARAR MAPS)", "TÁCTICO 911"]
        self.sim.status_banner = f"VISTA [M]: {names[self.view_mode]}"

    def _push_instance(self, idx: int, offset, scale, color, itype: float) -> int:
        if idx >= self.max_instances:
            return idx
        self.offsets_buf[idx] = offset
        self.scales_buf[idx] = scale
        self.colors_buf[idx] = color
        self.types_buf[idx, 0] = itype
        return idx + 1

    def _update_dynamic_instances(self) -> int:
        idx = self.static_count

        # 0. Estación Acelerográfica del IGP en el Malecón de Miraflores
        igp_pos = getattr(self.sim, "igp_station_pos", None)
        if igp_pos is not None:
            # Caseta blanca/azul del acelerógrafo IGP + mástil de telemetría + baliza de estado
            idx = self._push_instance(
                idx,
                igp_pos + np.array([0.0, 0.35, 0.0], dtype=np.float32),
                [0.75, 0.70, 0.75],
                [0.95, 0.97, 1.0],
                3.0,
            )
            idx = self._push_instance(
                idx,
                igp_pos + np.array([0.0, 0.58, 0.0], dtype=np.float32),
                [0.80, 0.16, 0.80],
                [0.10, 0.42, 0.85],
                3.0,
            )
            idx = self._push_instance(
                idx,
                igp_pos + np.array([0.0, 1.15, 0.0], dtype=np.float32),
                [0.10, 0.95, 0.10],
                [0.82, 0.86, 0.92],
                3.0,
            )
            stage_igp = getattr(self.sim, "active_wave_stage", 0)
            beacon_col = (
                [0.95, 0.22, 0.20] if stage_igp == 3
                else ([0.96, 0.56, 0.18] if stage_igp == 2
                else ([0.95, 0.86, 0.25] if stage_igp == 1 else [0.22, 0.85, 0.52]))
            )
            idx = self._push_instance(
                idx,
                igp_pos + np.array([0.0, 1.72, 0.0], dtype=np.float32),
                [0.26, 0.26, 0.26],
                beacon_col,
                3.0,
            )

        # 1. Epicentro sísmico en el mar
        if self.sim.phase == self.sim.PHASE_QUAKE:
            pulse = 1.0 + 0.35 * np.sin(self.sim.elapsed_time * 12.0)
            idx = self._push_instance(
                idx,
                self.sim.quake_center + np.array([0.0, 0.35, 0.0], dtype=np.float32),
                [2.2 * pulse, 2.2 * pulse, 2.2 * pulse],
                [1.0, 0.22, 0.14],
                3.0,
            )

        # 2. Marcadores de zona segura en los parques cuando se emite la orden de evacuación
        if getattr(self.sim, "evacuation_order_active", False):
            pulse_p = 1.0 + 0.18 * math.sin(self.sim.elapsed_time * 6.0)
            for pk in getattr(self.sim, "safe_parks", []):
                # Plataforma/anillo verde al ras del césped del parque
                idx = self._push_instance(
                    idx,
                    pk.center + np.array([0.0, 0.03, 0.0], dtype=np.float32),
                    [pk.radius * 1.45 * pulse_p, 0.05, pk.radius * 1.45 * pulse_p],
                    [0.18, 0.88, 0.45],
                    3.0,
                )

        # 3. Avatares 3D claramente visibles en avenidas principales (Larco, Benavides, Pardo), Malecón y Parques
        for ped in self.sim.pedestrians:
            stride = 0.12 * math.sin(ped.walk_phase)
            # Sombra / marcador peatonal en el pavimento para visibilidad aérea
            ring_col = [0.25, 0.95, 0.55] if ped.evacuating else [0.12, 0.16, 0.22]
            idx = self._push_instance(
                idx,
                ped.pos + np.array([0.0, 0.02, 0.0], dtype=np.float32),
                [0.48, 0.03, 0.48],
                ring_col,
                3.0,
            )
            # Pierna izquierda
            idx = self._push_instance(
                idx,
                ped.pos + np.array([-0.10, 0.24, stride], dtype=np.float32),
                [0.13, 0.44, 0.13],
                [0.14, 0.18, 0.28],
                3.0,
            )
            # Pierna derecha
            idx = self._push_instance(
                idx,
                ped.pos + np.array([0.10, 0.24, -stride], dtype=np.float32),
                [0.13, 0.44, 0.13],
                [0.14, 0.18, 0.28],
                3.0,
            )
            # Torso (chaleco verde/amarillo brillante si está evacuando)
            torso_col = [0.98, 0.85, 0.18] if ped.evacuating else ped.color
            idx = self._push_instance(
                idx,
                ped.pos + np.array([0.0, 0.68, 0.0], dtype=np.float32),
                [0.34, 0.44, 0.22],
                torso_col,
                3.0,
            )
            # Cabeza
            idx = self._push_instance(
                idx,
                ped.pos + np.array([0.0, 1.04, 0.0], dtype=np.float32),
                [0.24, 0.24, 0.24],
                [0.95, 0.78, 0.62],
                3.0,
            )

        # 4. Base Aérea / Helipuerto delimitado + Helicópteros 3D (en base hasta Post-Sismo, aType = 5.0 -> NUNCA vibran)
        helipad_c = getattr(self.sim, "helipad_center", None)
        if helipad_c is not None:
            # Plataforma principal del Helipuerto Este (Parque Reducto)
            idx = self._push_instance(
                idx,
                helipad_c + np.array([0.0, 0.03, 0.0], dtype=np.float32),
                [9.4, 0.08, 9.4],
                [0.16, 0.19, 0.24],
                3.0,
            )
            # Marco perimetral amarillo de seguridad
            for bx, bz, sx, sz in [
                (0.0, -4.65, 9.5, 0.18),
                (0.0,  4.65, 9.5, 0.18),
                (-4.65, 0.0, 0.18, 9.5),
                ( 4.65, 0.0, 0.18, 9.5),
            ]:
                idx = self._push_instance(
                    idx,
                    helipad_c + np.array([bx, 0.08, bz], dtype=np.float32),
                    [sx, 0.04, sz],
                    [0.98, 0.80, 0.14],
                    3.0,
                )
            # Marca blanca "H" central del helipuerto
            for hx, hz, hsx, hsz in [
                (-1.0, 0.0, 0.32, 2.4),
                ( 1.0, 0.0, 0.32, 2.4),
                ( 0.0, 0.0, 2.0, 0.34),
            ]:
                idx = self._push_instance(
                    idx,
                    helipad_c + np.array([hx, 0.08, hz], dtype=np.float32),
                    [hsx, 0.03, hsz],
                    [0.95, 0.97, 1.0],
                    3.0,
                )

        for h_idx, h in enumerate(self.sim.helicopters):
            # Plataforma individual de estacionamiento en base
            idx = self._push_instance(
                idx,
                h.base_pos + np.array([0.0, -0.54, 0.0], dtype=np.float32),
                [2.8, 0.05, 2.8],
                [0.24, 0.28, 0.34] if h.active else [0.92, 0.72, 0.18],
                3.0,
            )
            is_rescue = (h_idx == 0)
            is_fire_heli = (h_idx == 1)
            body_col = (
                [0.92, 0.18, 0.16] if is_rescue
                else ([0.95, 0.42, 0.10] if is_fire_heli else [0.14, 0.34, 0.56])
            )
            if not h.active:
                body_col = [c * 0.85 for c in body_col]

            # Fuselaje principal
            idx = self._push_instance(
                idx,
                h.pos,
                [1.45, 0.72, 2.75],
                body_col,
                5.0,
            )
            # Franja blanca de rescate 911
            idx = self._push_instance(
                idx,
                h.pos + np.array([0.0, -0.05, 0.0], dtype=np.float32),
                [1.50, 0.20, 2.40],
                [0.96, 0.98, 1.0],
                5.0,
            )
            # Cabina panorámica acristalada
            idx = self._push_instance(
                idx,
                h.pos + np.array([0.0, 0.06, 1.32], dtype=np.float32),
                [1.22, 0.56, 0.88],
                [0.45, 0.88, 1.0],
                5.0,
            )
            # Patines de aterrizaje izquierdo y derecho
            for side_x in (-0.65, 0.65):
                idx = self._push_instance(
                    idx,
                    h.pos + np.array([side_x, -0.52, 0.15], dtype=np.float32),
                    [0.10, 0.10, 2.35],
                    [0.22, 0.25, 0.30],
                    5.0,
                )
            # Cola y estabilizador vertical
            idx = self._push_instance(
                idx,
                h.pos + np.array([0.0, 0.14, -2.05], dtype=np.float32),
                [0.28, 0.30, 1.95],
                body_col,
                5.0,
            )
            idx = self._push_instance(
                idx,
                h.pos + np.array([0.0, 0.42, -2.85], dtype=np.float32),
                [0.12, 0.68, 0.36],
                [0.98, 0.82, 0.18],
                5.0,
            )
            # Mástil y rotor principal giratorio
            idx = self._push_instance(
                idx,
                h.pos + np.array([0.0, 0.48, 0.0], dtype=np.float32),
                [0.18, 0.28, 0.18],
                [0.20, 0.22, 0.25],
                5.0,
            )
            blade_span = 4.6 if h.active else 3.2
            rx = abs(math.cos(h.rotor_angle)) * blade_span + 0.40
            rz = abs(math.sin(h.rotor_angle)) * blade_span + 0.40
            idx = self._push_instance(
                idx,
                h.pos + np.array([0.0, 0.64, 0.0], dtype=np.float32),
                [rx, 0.05, 0.26],
                [0.14, 0.16, 0.20],
                5.0,
            )
            idx = self._push_instance(
                idx,
                h.pos + np.array([0.0, 0.65, 0.0], dtype=np.float32),
                [0.26, 0.05, rz],
                [0.14, 0.16, 0.20],
                5.0,
            )
            # Reflector de búsqueda y cable/canastilla de rescate cuando está en operación
            if h.active:
                blink = 1.0 if math.sin(self.sim.elapsed_time * 14.0) > 0 else 0.3
                idx = self._push_instance(
                    idx,
                    h.pos + np.array([0.0, -0.42, 0.45], dtype=np.float32),
                    [0.36, 0.18, 0.36],
                    [1.0, 0.88 * blink, 0.25],
                    5.0,
                )
                if h.state == "RESCATE_AEREO":
                    # Cable y camilla/canastilla naranja de rescate aéreo descendiendo
                    hoist_len = 3.2 + 0.8 * math.sin(self.sim.elapsed_time * 3.0)
                    idx = self._push_instance(
                        idx,
                        h.pos + np.array([0.0, -hoist_len * 0.5, 0.0], dtype=np.float32),
                        [0.06, hoist_len, 0.06],
                        [0.85, 0.88, 0.92],
                        5.0,
                    )
                    idx = self._push_instance(
                        idx,
                        h.pos + np.array([0.0, -hoist_len, 0.0], dtype=np.float32),
                        [0.65, 0.32, 0.95],
                        [1.0, 0.48, 0.10],
                        5.0,
                    )

        # 5. Rocas cayendo del acantilado
        for rock in self.sim.falling_rocks:
            idx = self._push_instance(
                idx,
                rock.pos,
                [rock.size, rock.size * 0.85, rock.size],
                [0.42, 0.34, 0.25],
                4.0,
            )

        # 5b. Alumbrado público nocturno (postes y luminarias cálidas en avenidas y parques)
        if self.view_mode == 0:
            lamp_coords = [
                (2.2, -2.0), (2.2, 4.0), (2.2, 10.0), (2.2, 16.0), (2.2, 22.0),
                (0.0, 5.0), (6.0, 5.0), (12.0, 5.0), (18.0, 5.0), (24.0, 5.0),
                (-4.0, -1.5), (-9.0, -1.5), (-13.5, -1.5),
                (-1.2, -7.0), (-1.2, -14.0), (-1.2, -21.0), (-1.2, -28.0),
                (-8.2, -7.0), (-8.2, -14.5), (-8.2, -22.0),
                (4.0, -14.5), (12.0, -14.5), (20.0, -14.5),
                (-4.0, 12.2), (6.0, 12.2), (14.0, 12.2),
                (16.5, -4.0), (16.5, 4.0), (16.5, 14.0),
                (-14.2, -10.0), (-13.5, -2.0), (-13.0, 6.0), (-12.5, 14.0),
                (-0.8, 1.4), (0.4, -1.2),
            ]
            for lx, lz in lamp_coords:
                ly = self.sim.get_terrain_y(lx, lz)
                # Poste metálico
                idx = self._push_instance(
                    idx,
                    np.array([lx + 0.85, ly + 0.85, lz], dtype=np.float32),
                    [0.08, 1.70, 0.08],
                    [0.24, 0.28, 0.34],
                    3.0,
                )
                # Luminaria cálida encendida
                idx = self._push_instance(
                    idx,
                    np.array([lx + 0.65, ly + 1.72, lz], dtype=np.float32),
                    [0.28, 0.14, 0.22],
                    [1.0, 0.86, 0.48],
                    3.0,
                )

        # 5c. Vehículos civiles desplazándose por las calles y avenidas
        for veh in getattr(self.sim, "vehicles", []):
            is_bus = (veh.vehicle_kind == "BUS")
            if veh.axis == "X":
                body_sz = [1.85 if is_bus else 1.18, 0.68 if is_bus else 0.42, 0.72 if is_bus else 0.62]
                cabin_sz = [1.55 if is_bus else 0.68, 0.34 if is_bus else 0.26, 0.66 if is_bus else 0.54]
                head_off = np.array([0.60 * veh.direction * (1.45 if is_bus else 1.0), 0.26, 0.0], dtype=np.float32)
                tail_off = np.array([-0.60 * veh.direction * (1.45 if is_bus else 1.0), 0.28, 0.0], dtype=np.float32)
                light_sz = [0.08, 0.12, 0.52]
            else:
                body_sz = [0.72 if is_bus else 0.62, 0.68 if is_bus else 0.42, 1.85 if is_bus else 1.18]
                cabin_sz = [0.66 if is_bus else 0.54, 0.34 if is_bus else 0.26, 1.55 if is_bus else 0.68]
                head_off = np.array([0.0, 0.26, 0.60 * veh.direction * (1.45 if is_bus else 1.0)], dtype=np.float32)
                tail_off = np.array([0.0, 0.28, -0.60 * veh.direction * (1.45 if is_bus else 1.0)], dtype=np.float32)
                light_sz = [0.52, 0.12, 0.08]

            idx = self._push_instance(
                idx,
                veh.pos + np.array([0.0, body_sz[1] * 0.5 + 0.04, 0.0], dtype=np.float32),
                body_sz,
                veh.color,
                3.0,
            )
            idx = self._push_instance(
                idx,
                veh.pos + np.array([0.0, body_sz[1] + cabin_sz[1] * 0.45, 0.0], dtype=np.float32),
                cabin_sz,
                [0.18, 0.24, 0.32] if not is_bus else [0.85, 0.90, 0.96],
                3.0,
            )
            # Faros delanteros blancos/cálidos y luces de freno rojas (muy visibles de noche)
            idx = self._push_instance(idx, veh.pos + head_off, light_sz, [1.0, 0.96, 0.78], 3.0)
            idx = self._push_instance(idx, veh.pos + tail_off, light_sz, [0.98, 0.16, 0.14], 3.0)

        # 6. Simulación 3D visual de los 3 desastres (1 Derrumbe en el Malecón, 1 Derrumbe de Edificio, 1 Explosión de Gas)
        t_anim = self.sim.elapsed_time
        for inc in self.sim.incidents:
            dk = getattr(inc, "disaster_kind", "GENERICO")
            if dk == "DERRUMBE_MALECON":
                # Talud de tierra y rocas desprendidas sobre el Malecón + nube de polvo terroso
                for k_r, (ox, oy, oz, sx, sy, sz, col_r) in enumerate([
                    (-0.6, 0.45, -0.8, 2.2, 0.95, 1.9, [0.46, 0.36, 0.24]),
                    (-1.2, 0.75,  0.5, 1.8, 1.35, 1.7, [0.52, 0.41, 0.28]),
                    (-0.2, 0.30,  1.2, 1.5, 0.65, 1.4, [0.38, 0.30, 0.20]),
                    (-1.9, 0.20, -0.3, 1.4, 0.50, 2.4, [0.44, 0.35, 0.24]),
                ]):
                    idx = self._push_instance(
                        idx,
                        inc.pos + np.array([ox, oy, oz], dtype=np.float32),
                        [sx, sy, sz],
                        col_r,
                        4.0,
                    )
                # Nube de polvo en suspensión animada
                for p_i in range(4):
                    puff_y = 0.9 + ((t_anim * 1.1 + p_i * 0.45) % 1.8)
                    puff_s = 1.1 + 0.45 * math.sin(t_anim * 3.0 + p_i)
                    idx = self._push_instance(
                        idx,
                        inc.pos + np.array([-0.7 + 0.4 * math.sin(p_i * 2.1), puff_y, -0.4 + 0.4 * math.cos(p_i * 1.7)], dtype=np.float32),
                        [puff_s, puff_s * 0.75, puff_s],
                        [0.68, 0.58, 0.44],
                        3.0,
                    )

            elif dk == "DERRUMBE_EDIFICIO":
                # Edificio colapsado: losas de concreto apiladas/inclinadas, columnas rotas y polvo gris
                for ox, oy, oz, sx, sy, sz, col_b in [
                    (0.0, 0.65,  0.0, 3.2, 1.25, 3.0, [0.54, 0.52, 0.50]),
                    (0.4, 1.35, -0.3, 2.5, 0.85, 2.4, [0.64, 0.62, 0.60]),
                    (-0.8, 0.40, 1.1, 2.1, 0.75, 1.8, [0.44, 0.43, 0.42]),
                    (1.1, 0.35,  0.9, 1.7, 0.65, 1.6, [0.58, 0.55, 0.52]),
                    (-0.3, 1.85, 0.2, 1.4, 0.45, 1.5, [0.70, 0.68, 0.65]),
                ]:
                    idx = self._push_instance(
                        idx,
                        inc.pos + np.array([ox, oy, oz], dtype=np.float32),
                        [sx, sy, sz],
                        col_b,
                        3.0,
                    )
                # Nube de polvo de concreto colapsado
                for p_i in range(5):
                    puff_y = 1.4 + ((t_anim * 0.95 + p_i * 0.4) % 2.2)
                    puff_s = 1.35 + 0.4 * math.cos(t_anim * 2.6 + p_i)
                    idx = self._push_instance(
                        idx,
                        inc.pos + np.array([0.6 * math.cos(p_i * 1.4), puff_y, 0.6 * math.sin(p_i * 1.4)], dtype=np.float32),
                        [puff_s, puff_s * 0.8, puff_s],
                        [0.72, 0.71, 0.69],
                        3.0,
                    )

            elif dk == "EXPLOSION_GAS":
                # Cráter en el asfalto + llamas vivas (rojo/naranja/amarillo) + columna de humo negro ascendente
                idx = self._push_instance(
                    idx,
                    inc.pos + np.array([0.0, 0.08, 0.0], dtype=np.float32),
                    [3.4, 0.14, 3.4],
                    [0.12, 0.10, 0.10],
                    3.0,
                )
                # Lenguas de fuego pulsantes
                for f_i, (fx, fz, base_h, fcol) in enumerate([
                    (0.0,  0.0, 2.3, [1.0, 0.42, 0.08]),
                    (0.55, 0.35, 1.7, [1.0, 0.82, 0.16]),
                    (-0.5, -0.3, 1.8, [0.98, 0.22, 0.08]),
                    (0.25, -0.55, 1.5, [1.0, 0.62, 0.12]),
                ]):
                    fh = base_h * (0.78 + 0.35 * abs(math.sin(t_anim * 13.0 + f_i * 1.7)))
                    fw = 0.95 + 0.25 * math.cos(t_anim * 11.0 + f_i)
                    idx = self._push_instance(
                        idx,
                        inc.pos + np.array([fx, fh * 0.5, fz], dtype=np.float32),
                        [fw, fh, fw],
                        fcol,
                        3.0,
                    )
                # Columna de humo negro ascendente
                for s_i in range(6):
                    cycle = (t_anim * 1.6 + s_i * 0.55) % 3.2
                    sy_pos = 1.6 + cycle * 2.1
                    sw = 1.1 + cycle * 0.65
                    drift_x = 0.45 * math.sin(t_anim * 1.8 + s_i) + cycle * 0.25
                    idx = self._push_instance(
                        idx,
                        inc.pos + np.array([drift_x, sy_pos, 0.35 * math.cos(t_anim * 1.5 + s_i)], dtype=np.float32),
                        [sw, sw * 0.85, sw],
                        [0.14, 0.14, 0.16],
                        3.0,
                    )

            # Baliza táctil flotante sobre la emergencia
            pulse = 1.0 + 0.25 * np.sin(self.sim.elapsed_time * 10.0)
            base_h = 3.6 if dk == "EXPLOSION_GAS" else 2.8
            col = (
                [1.0, 0.92, 0.25]
                if inc == self.sim.selected_incident
                else ([1.0, 0.20, 0.20] if inc.tiger_formed else [0.25, 0.82, 1.0])
            )
            idx = self._push_instance(
                idx,
                inc.pos + np.array([0.0, base_h, 0.0], dtype=np.float32),
                [0.75 * pulse, 0.75 * pulse, 0.75 * pulse],
                col,
                3.0,
            )

        # 7. Unidades terrestres 911 REPRESENTATIVAS Y MUY LLAMATIVAS (Bomberos, Ambulancia SAMU, Serenazgo / Policía PNP)
        flash = 1.0 if math.sin(self.sim.elapsed_time * 18.0) > 0 else 0.0
        for u in self.sim.units:
            if u.unit_type == 1:
                # CAMIÓN AUTOBOMBA DE BOMBEROS (Grande, rojo escarlata + franjas amarillas/blancas + escalera telescópica + doble torreta)
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.04, 0.0], dtype=np.float32),
                    [2.4, 0.04, 2.8],
                    [1.0, 0.22, 0.16] if flash > 0.5 else [0.55, 0.12, 0.10],
                    3.0,
                )
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.56, 0.0], dtype=np.float32),
                    [1.25, 0.92, 2.45],
                    [0.98, 0.12, 0.10],
                    3.0,
                )
                # Franja blanca y amarilla reflectiva lateral
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.52, 0.0], dtype=np.float32),
                    [1.30, 0.22, 2.48],
                    [0.98, 0.95, 0.25],
                    3.0,
                )
                # Cabina frontal panorámica
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.64, 0.85], dtype=np.float32),
                    [1.26, 0.72, 0.72],
                    [0.98, 0.98, 1.0],
                    3.0,
                )
                # Escalera telescópica metálica extensible en el techo
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 1.12, -0.20], dtype=np.float32),
                    [0.54, 0.22, 2.25],
                    [0.88, 0.92, 0.96],
                    3.0,
                )
                # Faros delanteros de alta potencia
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.36, 1.26], dtype=np.float32),
                    [1.05, 0.18, 0.10],
                    [1.0, 0.98, 0.82],
                    3.0,
                )
                siren_c = [1.0, 0.12, 0.12] if flash > 0.5 else [1.0, 0.92, 0.25]
                siren_y = 1.32

            elif u.unit_type == 2:
                # AMBULANCIA SAMU-01 (Blanca brillante + franjas naranja/roja fluorescente + cruz médica + barra azul/roja)
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.04, 0.0], dtype=np.float32),
                    [2.2, 0.04, 2.5],
                    [0.20, 0.75, 1.0] if flash > 0.5 else [1.0, 0.22, 0.22],
                    3.0,
                )
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.52, 0.0], dtype=np.float32),
                    [1.15, 0.86, 2.15],
                    [1.0, 1.0, 1.0],
                    3.0,
                )
                # Franja roja/naranja de alta visibilidad
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.48, 0.0], dtype=np.float32),
                    [1.20, 0.24, 2.18],
                    [0.98, 0.22, 0.16],
                    3.0,
                )
                # Cruz de la Vida en el techo
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.98, -0.25], dtype=np.float32),
                    [0.68, 0.06, 0.22],
                    [0.12, 0.55, 0.98],
                    3.0,
                )
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.98, -0.25], dtype=np.float32),
                    [0.22, 0.06, 0.68],
                    [0.12, 0.55, 0.98],
                    3.0,
                )
                # Faros delanteros
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.34, 1.10], dtype=np.float32),
                    [0.96, 0.16, 0.10],
                    [1.0, 0.98, 0.85],
                    3.0,
                )
                siren_c = [0.15, 0.72, 1.0] if flash > 0.5 else [1.0, 0.20, 0.20]
                siren_y = 1.12

            else:
                # PATRULLERO SERENAZGO MIRAFLORES / POLICÍA NACIONAL (PNP)
                # Carrocería bicolor blanca/azul-verde policial + defensa frontal + barra estroboscópica grande
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.04, 0.0], dtype=np.float32),
                    [2.2, 0.04, 2.4],
                    [0.15, 0.58, 1.0] if flash > 0.5 else [1.0, 0.78, 0.15],
                    3.0,
                )
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.42, 0.0], dtype=np.float32),
                    [1.08, 0.62, 1.95],
                    [0.10, 0.36, 0.86],
                    3.0,
                )
                # Puertas y techo blanco policial + franja verde/amarilla Serenazgo/PNP
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.44, 0.0], dtype=np.float32),
                    [1.12, 0.34, 1.15],
                    [0.98, 0.98, 1.0],
                    3.0,
                )
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.78, -0.08], dtype=np.float32),
                    [0.94, 0.32, 1.05],
                    [0.98, 0.98, 1.0],
                    3.0,
                )
                # Faros delanteros
                idx = self._push_instance(
                    idx,
                    u.pos + np.array([0.0, 0.32, 1.00], dtype=np.float32),
                    [0.92, 0.16, 0.10],
                    [1.0, 0.98, 0.85],
                    3.0,
                )
                siren_c = [0.12, 0.65, 1.0] if flash > 0.5 else [1.0, 0.22, 0.18]
                siren_y = 1.06

            # Barra de luces estroboscópicas de gran tamaño en el techo
            idx = self._push_instance(
                idx,
                u.pos + np.array([0.0, siren_y, 0.25], dtype=np.float32),
                [0.84, 0.22, 0.34],
                siren_c,
                3.0,
            )

        for vbo, buf in (
            (self.vbo_offsets, self.offsets_buf[:idx]),
            (self.vbo_scales, self.scales_buf[:idx]),
            (self.vbo_colors, self.colors_buf[:idx]),
            (self.vbo_types, self.types_buf[:idx]),
        ):
            glBindBuffer(GL_ARRAY_BUFFER, vbo)
            glBufferSubData(GL_ARRAY_BUFFER, 0, buf.nbytes, buf)

        return idx

    def run(self) -> None:
        clock = pygame.time.Clock()
        running = True

        while running:
            dt = min(0.05, clock.tick(60) / 1000.0)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    fb_w, fb_h = self._get_framebuffer_size()
                    if fb_w <= 0 or fb_h <= 0:
                        fb_w, fb_h = int(event.w), int(event.h)
                    self.resize(fb_w, fb_h)
                elif event.type in (
                    getattr(pygame, "WINDOWSIZECHANGED", -1),
                    getattr(pygame, "WINDOWRESIZED", -1),
                ):
                    fb_w, fb_h = self._get_framebuffer_size()
                    if fb_w <= 0 or fb_h <= 0:
                        fb_w = int(getattr(event, "x", self.width))
                        fb_h = int(getattr(event, "y", self.height))
                    self.resize(fb_w, fb_h)
                elif event.type in (
                    getattr(pygame, "WINDOWMAXIMIZED", -1),
                    getattr(pygame, "WINDOWRESTORED", -1),
                ):
                    fb_w, fb_h = self._get_framebuffer_size()
                    self.resize(fb_w, fb_h)
                elif event.type == pygame.KEYDOWN:
                    mods = pygame.key.get_mods()
                    step = 0.25 if (mods & pygame.KMOD_SHIFT) else 1.5
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_F11:
                        self._toggle_fullscreen()
                    elif event.key == pygame.K_m:
                        self._cycle_view_mode()
                    elif event.key == pygame.K_e:
                        self.sim.order_evacuation_to_parks()
                    elif event.key == pygame.K_v:
                        self.sim.trigger_alert_and_helicopters()
                    elif event.key == pygame.K_c:
                        self.sim.verify_selected_incident()
                    elif event.key == pygame.K_x:
                        self.sim.discard_selected_incident()
                    elif event.key in (pygame.K_SPACE, pygame.K_RETURN) and self.sim.phase == self.sim.PHASE_INTRO:
                        self.sim.start_simulation()
                    elif event.key == pygame.K_h:
                        self.hud.panel_hidden = not self.hud.panel_hidden
                    elif event.key == pygame.K_r:
                        self.hud.inc_scroll = 0
                        self.sim.reset(skip_intro=False)
                    elif event.key == pygame.K_1:
                        self.sim.dispatch_unit(1)
                    elif event.key == pygame.K_2:
                        self.sim.dispatch_unit(2)
                    elif event.key == pygame.K_3:
                        self.sim.dispatch_unit(3)
                    elif event.key == pygame.K_j:
                        self._nudge_sat_bounds(-step, 0.0)
                    elif event.key == pygame.K_l:
                        self._nudge_sat_bounds(step, 0.0)
                    elif event.key == pygame.K_i:
                        self._nudge_sat_bounds(0.0, -step)
                    elif event.key == pygame.K_k:
                        self._nudge_sat_bounds(0.0, step)
                    elif event.key == pygame.K_LEFTBRACKET:
                        self._nudge_sat_bounds(0.0, 0.0, -0.01)
                    elif event.key == pygame.K_RIGHTBRACKET:
                        self._nudge_sat_bounds(0.0, 0.0, 0.01)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        res = self.hud.handle_click(event.pos, self.sim)
                        if res == "TOGGLE_FULLSCREEN":
                            self._toggle_fullscreen()
                        elif not res:
                            self.dragging = True
                            self.last_mouse = event.pos
                    elif event.button == 4:
                        if not self.hud.panel_hidden and event.pos[0] >= self.width - 444 and 110 <= event.pos[1] <= self.height - 68:
                            self.hud.inc_scroll = max(0, self.hud.inc_scroll - 1)
                        else:
                            self.target_cam_dist = max(8.0, self.target_cam_dist - 5.0)
                    elif event.button == 5:
                        if not self.hud.panel_hidden and event.pos[0] >= self.width - 444 and 110 <= event.pos[1] <= self.height - 68:
                            self.hud.inc_scroll += 1
                        else:
                            self.target_cam_dist = min(220.0, self.target_cam_dist + 6.5)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self.dragging = False
                elif event.type == pygame.MOUSEMOTION and self.dragging:
                    dx = event.pos[0] - self.last_mouse[0]
                    dy = event.pos[1] - self.last_mouse[1]
                    self.last_mouse = event.pos
                    self.target_cam_yaw -= dx * 0.006
                    self.target_cam_pitch = float(np.clip(self.target_cam_pitch + dy * 0.006, 0.22, 1.48))

            keys = pygame.key.get_pressed()
            move_sp = 32.0 * dt
            forward = np.array([-np.sin(self.cam_yaw), 0.0, -np.cos(self.cam_yaw)], dtype=np.float32)
            right = np.array([np.cos(self.cam_yaw), 0.0, -np.sin(self.cam_yaw)], dtype=np.float32)
            if keys[pygame.K_w]:
                self.target_cam_target += forward * move_sp
            if keys[pygame.K_s]:
                self.target_cam_target -= forward * move_sp
            if keys[pygame.K_a]:
                self.target_cam_target -= right * move_sp
            if keys[pygame.K_d]:
                self.target_cam_target += right * move_sp

            cam_lerp = 1.0 - math.exp(-12.0 * dt)
            self.cam_target += (self.target_cam_target - self.cam_target) * cam_lerp
            self.cam_yaw += (self.target_cam_yaw - self.cam_yaw) * cam_lerp
            self.cam_pitch += (self.target_cam_pitch - self.cam_pitch) * cam_lerp
            self.cam_dist += (self.target_cam_dist - self.cam_dist) * cam_lerp

            self.sim.update(dt)

            shake = np.zeros(3, dtype=np.float32)
            stage_cam = getattr(self.sim, "active_wave_stage", 0)
            if self.sim.quake_intensity > 0.01 and stage_cam in (2, 3):
                # Onda P (stage 2): micro-temblor de cámara muy sutil; Onda S (stage 3): remesón fuerte
                stage_mult = 0.16 if stage_cam == 2 else 1.0
                mag = 0.24 * self.sim.quake_intensity * stage_mult
                shake = np.array([
                    np.sin(self.sim.elapsed_time * 52.0) * mag,
                    np.cos(self.sim.elapsed_time * 68.0) * mag * 0.65,
                    np.sin(self.sim.elapsed_time * 47.0) * mag,
                ], dtype=np.float32)

            fb_w, fb_h = self._sync_window_size()
            if fb_w <= 0 or fb_h <= 0:
                continue

            eye = self.cam_target + np.array([
                self.cam_dist * np.cos(self.cam_pitch) * np.sin(self.cam_yaw),
                self.cam_dist * np.sin(self.cam_pitch),
                self.cam_dist * np.cos(self.cam_pitch) * np.cos(self.cam_yaw),
            ], dtype=np.float32)

            aspect_ratio = self.width / max(1, self.height)
            view = look_at_matrix(eye + shake, self.cam_target + shake * 0.3, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            proj = perspective_matrix(46.0, aspect_ratio, 0.5, 600.0)

            if self.view_mode == 0:
                glClearColor(0.03, 0.06, 0.12, 1.0)
            elif self.view_mode == 1:
                glClearColor(0.56, 0.64, 0.72, 1.0)
            else:
                glClearColor(0.10, 0.16, 0.24, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            glUseProgram(self.city_shader)
            glUniformMatrix4fv(glGetUniformLocation(self.city_shader, "uView"), 1, GL_FALSE, view)
            glUniformMatrix4fv(glGetUniformLocation(self.city_shader, "uProjection"), 1, GL_FALSE, proj)
            glUniform3fv(glGetUniformLocation(self.city_shader, "uLightDir"), 1, np.array([0.45, 0.85, 0.30], dtype=np.float32))
            glUniform3fv(glGetUniformLocation(self.city_shader, "uViewPos"), 1, eye)
            glUniform3fv(glGetUniformLocation(self.city_shader, "uQuakeCenter"), 1, self.sim.quake_center)
            glUniform1f(glGetUniformLocation(self.city_shader, "uQuakeIntensity"), self.sim.quake_intensity)
            glUniform1f(glGetUniformLocation(self.city_shader, "uNoiseRadius"), getattr(self.sim, "noise_wave_radius", 0.0))
            glUniform1f(glGetUniformLocation(self.city_shader, "uPWaveRadius"), getattr(self.sim, "p_wave_radius", 0.0))
            glUniform1f(glGetUniformLocation(self.city_shader, "uSWaveRadius"), getattr(self.sim, "s_wave_radius", 0.0))
            glUniform1f(glGetUniformLocation(self.city_shader, "uTsunamiRadius"), getattr(self.sim, "tsunami_wave_radius", 0.0))
            glUniform1f(glGetUniformLocation(self.city_shader, "uTime"), self.sim.elapsed_time)

            glUniform1i(glGetUniformLocation(self.city_shader, "uHasSatTex"), self.has_sat_tex)
            glUniform1i(glGetUniformLocation(self.city_shader, "uViewMode"), self.view_mode)
            glUniform4f(glGetUniformLocation(self.city_shader, "uSatBounds"), *self.sat_bounds)
            if self.has_sat_tex:
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, self.sat_tex)
                glUniform1i(glGetUniformLocation(self.city_shader, "uSatTex"), 0)

            siren_pos = np.array([u.pos for u in self.sim.units], dtype=np.float32)
            siren_col = np.array([[1.0, 0.18, 0.14], [0.25, 0.78, 1.0], [0.18, 0.55, 1.0]], dtype=np.float32)
            glUniform3fv(glGetUniformLocation(self.city_shader, "uSirenPositions"), 3, siren_pos)
            glUniform3fv(glGetUniformLocation(self.city_shader, "uSirenColors"), 3, siren_col)

            if self.mesh_vertex_count > 0:
                glDisable(GL_CULL_FACE)
                glUniform1i(glGetUniformLocation(self.city_shader, "uUseMesh"), 1)
                glBindVertexArray(self.mesh_vao)
                glDrawArrays(GL_TRIANGLES, 0, self.mesh_vertex_count)
                glEnable(GL_CULL_FACE)

            glUniform1i(glGetUniformLocation(self.city_shader, "uUseMesh"), 0)
            total_instances = self._update_dynamic_instances()
            glBindVertexArray(self.city_vao)
            glDrawElementsInstanced(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None, total_instances)

            hud_surf = self.hud.draw(self.sim, view, proj, self.cam_dist)
            hud_w, hud_h = hud_surf.get_size()
            hud_rgba = pygame.image.tostring(hud_surf, "RGBA", False)
            glDisable(GL_DEPTH_TEST)
            glDisable(GL_CULL_FACE)
            glUseProgram(self.hud_shader)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self.hud_tex)
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, hud_w, hud_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, hud_rgba)
            glUniform1i(glGetUniformLocation(self.hud_shader, "uHudTex"), 0)
            glBindVertexArray(self.hud_vao)
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)
            glEnable(GL_CULL_FACE)
            glEnable(GL_DEPTH_TEST)

            pygame.display.flip()

        if hasattr(self.audio, "stop_quake_rumble"):
            self.audio.stop_quake_rumble()
        if hasattr(self.audio, "shutdown"):
            self.audio.shutdown()
        pygame.quit()
        sys.exit(0)
