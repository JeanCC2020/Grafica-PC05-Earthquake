import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple
import numpy as np


@dataclass
class FallingRock:
    pos: np.ndarray
    vel: np.ndarray
    size: float


@dataclass
class SafeParkZone:
    name: str
    center: np.ndarray
    radius: float


@dataclass
class Incident:
    title: str
    zone: str
    pos: np.ndarray
    required_unit: int  # 1: Bomberos, 2: Ambulancia, 3: Serenazgo/PNP
    disaster_kind: str = "GENERICO"  # "DERRUMBE_MALECON", "DERRUMBE_EDIFICIO", "EXPLOSION_GAS", "FALSO_RUMOR"
    severity: float = 1.0
    timer: float = 95.0
    assigned_unit: Optional[int] = None
    report_count: int = 1          # 1/3 Rumor inicial -> 2/3 En verificación -> 3/3 Tigre confirmado
    is_real_emergency: bool = True
    tiger_formed: bool = False
    next_report_in: float = 6.0
    context_hint: str = ""
    rumor_exposed: bool = False


@dataclass
class EmergencyUnit:
    unit_type: int
    name: str
    home_pos: np.ndarray
    pos: np.ndarray
    heading: float = 0.0
    target_incident: Optional[Incident] = None
    is_available: bool = True
    work_timer: float = 0.0
    arrived_at_scene: bool = False


@dataclass
class CivilianVehicle:
    road_name: str
    axis: str          # "X" o "Z"
    direction: float   # +1.0 o -1.0
    lane_coord: float  # coordenada fija del carril
    pos: np.ndarray
    speed: float
    base_speed: float
    color: List[float]
    vehicle_kind: str  # "AUTO", "TAXI", "SUV", "BUS"


@dataclass
class PedestrianAvatar:
    zone: str
    pos: np.ndarray
    target_pos: np.ndarray
    color: List[float]
    speed: float
    walk_phase: float
    evacuating: bool = False
    target_park_name: str = ""


@dataclass
class MonitoringHelicopter:
    callsign: str
    base_pos: np.ndarray
    pos: np.ndarray
    orbit_center: np.ndarray
    orbit_radius: float
    orbit_angle: float
    cruise_altitude: float
    active: bool = False
    state: str = "EN_BASE"
    rotor_angle: float = 0.0
    target_incident: Optional[Incident] = None


class EducationalSeismicSimulation:
    PHASE_INTRO = "INTRO"
    PHASE_NORMAL = "NORMAL_PRE_SISMO"
    PHASE_QUAKE = "TERREMOTO_8_0"
    PHASE_POST = "POST_SISMO_TSUNAMI"

    # Duración máxima total de la partida: 4:00 min (240 s) -> cumple estricto < 5 min
    MAX_GAME_DURATION = 240.0

    def __init__(self, audio_engine=None) -> None:
        self.audio = audio_engine
        self.rng = random.Random(42)
        self.quake_center = np.array([-118.0, 0.0, 22.0], dtype=np.float32)

        self.city_offsets = np.zeros((0, 3), dtype=np.float32)
        self.city_scales = np.zeros((0, 3), dtype=np.float32)
        self.city_colors = np.zeros((0, 3), dtype=np.float32)
        self.city_types = np.zeros((0,), dtype=np.float32)

        self._dem_grid: Optional[np.ndarray] = None
        self._dem_bounds: Tuple[float, float, float, float] = (-140.0, 140.0, -125.0, 125.0)
        self._building_boxes: List[Tuple[float, float, float, float]] = []

        self.safe_parks: List[SafeParkZone] = []
        self.evacuation_order_active = False

        # Registro tiempo-historia (sismograma): (tiempo, aceleracion_g, etapa_onda)
        self.seismogram_history: Deque[Tuple[float, float, int]] = deque(maxlen=260)

        self.reset(skip_intro=False)

    def _play_audio(self, sound_name: str) -> None:
        if self.audio is not None and hasattr(self.audio, "play"):
            self.audio.play(sound_name)

    def build_fallback_procedural_city(self) -> None:
        offsets, scales, colors, types = [], [], [], []
        offsets.append([-75.0, -0.15, 0.0])
        scales.append([116.0, 0.3, 220.0])
        colors.append([0.07, 0.24, 0.34])
        types.append(-1.0)

        offsets.append([48.0, 0.95, 0.0])
        scales.append([130.0, 2.0, 220.0])
        colors.append([0.26, 0.28, 0.30])
        types.append(0.0)

        for z in np.linspace(-95.0, 95.0, 64):
            cx = -17.0 - 0.18 * float(z)
            offsets.append([cx, 0.95, float(z)])
            scales.append([4.5, 2.0, 3.2])
            colors.append([0.42, 0.36, 0.26])
            types.append(0.0)

        for _, px, pz, rad in [
            ("Kennedy", -0.8, 1.4, 2.8),
            ("7Junio", 0.4, -1.2, 2.4),
            ("Amor", -13.5, 4.5, 2.2),
            ("Raimondi", -12.2, -9.5, 2.3),
        ]:
            offsets.append([px, 2.02, pz])
            scales.append([rad * 2.1, 0.08, rad * 2.1])
            colors.append([0.18, 0.56, 0.26])
            types.append(1.0)

        rng = random.Random(101)
        for gx in np.arange(-12.0, 52.0, 3.2):
            for gz in np.arange(-52.0, 52.0, 3.2):
                coast_x = -17.0 - 0.18 * float(gz)
                if gx < coast_x + 3.2:
                    continue
                if (abs(gx + 0.8) < 3.4 and abs(gz - 1.4) < 3.4) or (abs(gx - 0.4) < 3.0 and abs(gz + 1.2) < 3.0):
                    continue
                if abs(gx - 2.2) < 1.3 or abs(gz - 5.0) < 1.3:
                    continue
                h = rng.uniform(1.4, 7.8) if (abs(gx - 2.2) < 12.0 and abs(gz - 3.0) < 18.0) else rng.uniform(1.1, 4.2)
                w = rng.uniform(1.6, 2.5)
                d = rng.uniform(1.6, 2.5)
                shade = rng.uniform(0.68, 0.94)
                offsets.append([float(gx), 2.0 + h * 0.5, float(gz)])
                scales.append([w, h, d])
                colors.append([shade, shade * 0.98, shade * 0.95])
                types.append(2.0)

        self.city_offsets = np.array(offsets, dtype=np.float32)
        self.city_scales = np.array(scales, dtype=np.float32)
        self.city_colors = np.array(colors, dtype=np.float32)
        self.city_types = np.array(types, dtype=np.float32)

    def bind_terrain_mesh(
        self,
        vertices: np.ndarray,
        normals: np.ndarray,
        types: np.ndarray,
    ) -> None:
        terrain_mask = types < 0.5
        t_verts = vertices[terrain_mask]
        if len(t_verts) > 0:
            min_x, max_x = float(t_verts[:, 0].min()), float(t_verts[:, 0].max())
            min_z, max_z = float(t_verts[:, 2].min()), float(t_verts[:, 2].max())
            self._dem_bounds = (min_x, max_x, min_z, max_z)

            nx, nz = 220, 220
            grid = np.full((nz, nx), np.nan, dtype=np.float32)
            ix = np.clip(((t_verts[:, 0] - min_x) / max(1e-5, max_x - min_x) * (nx - 1)).astype(np.int32), 0, nx - 1)
            iz = np.clip(((t_verts[:, 2] - min_z) / max(1e-5, max_z - min_z) * (nz - 1)).astype(np.int32), 0, nz - 1)
            for x_i, z_i, y_v in zip(ix, iz, t_verts[:, 1]):
                if np.isnan(grid[z_i, x_i]) or y_v > grid[z_i, x_i]:
                    grid[z_i, x_i] = y_v

            for _ in range(12):
                nan_mask = np.isnan(grid)
                if not np.any(nan_mask):
                    break
                padded = np.pad(grid, 1, mode="edge")
                neighbors = np.stack([
                    padded[:-2, 1:-1],
                    padded[2:, 1:-1],
                    padded[1:-1, :-2],
                    padded[1:-1, 2:],
                ], axis=0)
                with np.errstate(all="ignore"):
                    mean_nb = np.nanmean(neighbors, axis=0)
                grid[nan_mask] = mean_nb[nan_mask]
            grid = np.nan_to_num(grid, nan=0.0)
            self._dem_grid = grid

        b_mask = (types > 1.5) & (types < 2.5)
        b_verts = vertices[b_mask]
        boxes: List[Tuple[float, float, float, float]] = []
        if len(b_verts) >= 3:
            step = 12
            for i in range(0, len(b_verts) - step, step):
                chunk = b_verts[i : i + step]
                bx0, bx1 = float(chunk[:, 0].min()), float(chunk[:, 0].max())
                bz0, bz1 = float(chunk[:, 2].min()), float(chunk[:, 2].max())
                if (bx1 - bx0) < 12.0 and (bz1 - bz0) < 12.0:
                    boxes.append((bx0 - 0.15, bx1 + 0.15, bz0 - 0.15, bz1 + 0.15))
        self._building_boxes = boxes

        self.igp_station_pos = np.array([-14.5, self.get_terrain_y(-14.5, 4.5), 4.5], dtype=np.float32)
        self._init_safe_parks()
        self._init_units()
        self._init_pedestrians()
        self._init_vehicles()
        self._init_helicopters()

    def _is_inside_building(self, x: float, z: float) -> bool:
        for bx0, bx1, bz0, bz1 in self._building_boxes:
            if bx0 <= x <= bx1 and bz0 <= z <= bz1:
                return True
        return False

    def get_terrain_y(self, x: float, z: float) -> float:
        if self._dem_grid is not None:
            min_x, max_x, min_z, max_z = self._dem_bounds
            nz, nx = self._dem_grid.shape
            fx = np.clip((x - min_x) / max(1e-5, max_x - min_x) * (nx - 1), 0.0, nx - 1.001)
            fz = np.clip((z - min_z) / max(1e-5, max_z - min_z) * (nz - 1), 0.0, nz - 1.001)
            x0, z0 = int(fx), int(fz)
            tx, tz = fx - x0, fz - z0
            y00 = float(self._dem_grid[z0, x0])
            y10 = float(self._dem_grid[z0, x0 + 1])
            y01 = float(self._dem_grid[z0 + 1, x0])
            y11 = float(self._dem_grid[z0 + 1, x0 + 1])
            return (y00 * (1.0 - tx) + y10 * tx) * (1.0 - tz) + (y01 * (1.0 - tx) + y11 * tx) * tz

        coast_x = -17.0 - 0.18 * z
        if x < coast_x - 3.5:
            return 0.0
        elif x < coast_x + 2.5:
            t = max(0.0, min(1.0, (x - (coast_x - 3.5)) / 6.0))
            return 2.0 * (t * t * (3.0 - 2.0 * t))
        return 2.0

    def _init_safe_parks(self) -> None:
        park_specs = [
            ("Parque Kennedy (Zona Segura)", -0.8, 1.4, 2.8),
            ("Parque Reducto (Zona Segura Este)", 18.0, 14.0, 3.2),
            ("Parque María Reiche (Malecón Norte)", -20.0, -16.0, 3.0),
            ("Parque Grau / Faro (Malecón Oeste)", -24.0, -24.0, 2.8),
            ("Parque Clorinda Matto (Aurora)", 32.0, -12.0, 3.0),
        ]
        self.safe_parks = []
        for name, px, pz, rad in park_specs:
            py = self.get_terrain_y(px, pz)
            self.safe_parks.append(SafeParkZone(name=name, center=np.array([px, py, pz], dtype=np.float32), radius=rad))

    def reset(self, skip_intro: bool = False) -> None:
        if self.audio is not None and hasattr(self.audio, "stop_quake_rumble"):
            self.audio.stop_quake_rumble()
        if self.audio is not None and hasattr(self.audio, "stop_all_unit_sirens"):
            self.audio.stop_all_unit_sirens()
        if self.audio is not None and hasattr(self.audio, "stop_heli_rotor"):
            self.audio.stop_heli_rotor()

        self.phase = self.PHASE_NORMAL if skip_intro else self.PHASE_INTRO
        self.phase_label = "ESPERANDO INICIO" if not skip_intro else "NORMAL (T-8.0s AL SISMO)"
        self.elapsed_time = 0.0
        self.sim_time = 0.0
        self.game_time_remaining = self.MAX_GAME_DURATION
        self.pre_quake_countdown = 8.0
        self.quake_duration = 60.0
        self.quake_elapsed = 0.0
        self.quake_intensity = 0.0

        self.igp_station_pos = np.array([-14.5, self.get_terrain_y(-14.5, 4.5), 4.5], dtype=np.float32)

        self.noise_wave_radius = 0.0
        self.p_wave_radius = 0.0
        self.s_wave_radius = 0.0
        self.tsunami_wave_radius = 0.0
        self.active_wave_stage = 0
        self.active_wave_name = "ESTACIÓN IGP MALECÓN: CALMA (0.00 g)"
        self.current_pga_g = 0.002

        self.p_wave_warned = False
        self.s_wave_warned = False
        self.p_arrival_sim_time: Optional[float] = None
        self.seismic_p_elapsed: float = 0.0
        self._rock_sound_cooldown = 0.0

        # Estado de reglas, puntuación, victoria y derrota ("Tres personas hacen un tigre")
        self.score = 0
        self.credibility = 100          # Credibilidad operativa de la Central 911 (0% = Derrota)
        self.rescued_count = 0
        self.resolved_tigers = 0        # Emergencias reales (3/3 reportes) resueltas con éxito
        self.target_tigers_to_win = 4   # Meta para ganar la partida
        self.missed_tigers = 0          # Emergencias reales vencidas sin atención (2 = Derrota)
        self.false_dispatches = 0       # Despachos precipitados a rumores 1/3 sin verificar
        self.incidents_spawned = False

        self.game_over = False
        self.victory = False
        self.end_title = ""
        self.end_reason = ""

        self.tsunami_alert_active = False
        self.heli_alert_active = False
        self.evacuation_order_active = False

        self.falling_rocks: List[FallingRock] = []
        self.incidents: List[Incident] = []
        self.selected_incident: Optional[Incident] = None
        self.seismogram_history.clear()
        for k in range(120):
            self.seismogram_history.append((-6.0 + k * 0.05, 0.002 * math.sin(k * 0.7), 0))

        self.status_banner = (
            "CENTRAL 911: Recuerda 'Tres personas hacen un tigre'. Verifica 3/3 reportes antes de despachar unidades."
        )

        self._init_safe_parks()
        self._init_units()
        self._init_pedestrians()
        self._init_vehicles()
        self._init_helicopters()

    def _init_units(self) -> None:
        # Bases descentralizadas en distintos cuadrantes de Miraflores (lejos de Parque Kennedy)
        u1_pos = np.array([28.0, self.get_terrain_y(28.0, 14.0), 14.0], dtype=np.float32)    # Bomberos Este
        u2_pos = np.array([-10.0, self.get_terrain_y(-10.0, -28.0), -28.0], dtype=np.float32)  # SAMU Norte
        u3_pos = np.array([-14.0, self.get_terrain_y(-14.0, 16.0), 16.0], dtype=np.float32)   # Serenazgo Oeste
        self.units = [
            EmergencyUnit(1, "Bomba Miraflores 28", u1_pos.copy(), u1_pos.copy()),
            EmergencyUnit(2, "Ambulancia SAMU-01", u2_pos.copy(), u2_pos.copy()),
            EmergencyUnit(3, "Patrulla Serenazgo 911", u3_pos.copy(), u3_pos.copy()),
        ]

    def _random_point_in_kennedy(self) -> np.ndarray:
        for _ in range(25):
            px = self.rng.uniform(-2.8, 1.6)
            pz = self.rng.uniform(-2.2, 3.6)
            if not self._is_inside_building(px, pz):
                return np.array([px, self.get_terrain_y(px, pz), pz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_malecon(self) -> np.ndarray:
        for _ in range(30):
            mz = self.rng.uniform(-44.0, 42.0)
            coast_x = -17.0 - 0.18 * mz
            mx = coast_x + self.rng.uniform(3.0, 5.8)
            if not self._is_inside_building(mx, mz):
                return np.array([mx, self.get_terrain_y(mx, mz), mz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_larco(self) -> np.ndarray:
        for _ in range(25):
            lz = self.rng.uniform(-6.0, 32.0)
            lx = 2.2 + self.rng.uniform(-1.1, 1.1)
            if not self._is_inside_building(lx, lz):
                return np.array([lx, self.get_terrain_y(lx, lz), lz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_benavides(self) -> np.ndarray:
        for _ in range(25):
            bx = self.rng.uniform(-4.0, 42.0)
            bz = 5.0 + self.rng.uniform(-1.1, 1.1)
            if not self._is_inside_building(bx, bz):
                return np.array([bx, self.get_terrain_y(bx, bz), bz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_pardo(self) -> np.ndarray:
        for _ in range(25):
            px = self.rng.uniform(-14.5, -1.0)
            pz = -1.5 + self.rng.uniform(-1.05, 1.05)
            if not self._is_inside_building(px, pz):
                return np.array([px, self.get_terrain_y(px, pz), pz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_arequipa(self) -> np.ndarray:
        for _ in range(25):
            az = self.rng.uniform(-46.0, -2.5)
            ax = -1.2 + self.rng.uniform(-1.1, 1.1)
            if not self._is_inside_building(ax, az):
                return np.array([ax, self.get_terrain_y(ax, az), az], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_espinar(self) -> np.ndarray:
        for _ in range(25):
            ez = self.rng.uniform(-42.0, -2.0)
            ex = -8.2 + self.rng.uniform(-1.1, 1.1)
            if not self._is_inside_building(ex, ez):
                return np.array([ex, self.get_terrain_y(ex, ez), ez], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_angamos(self) -> np.ndarray:
        for _ in range(25):
            ax = self.rng.uniform(-14.5, 42.0)
            az = -14.5 + self.rng.uniform(-1.1, 1.1)
            if not self._is_inside_building(ax, az):
                return np.array([ax, self.get_terrain_y(ax, az), az], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_ricardo_palma(self) -> np.ndarray:
        for _ in range(25):
            rx = self.rng.uniform(-2.0, 40.0)
            rz = -2.2 + self.rng.uniform(-1.05, 1.05)
            if not self._is_inside_building(rx, rz):
                return np.array([rx, self.get_terrain_y(rx, rz), rz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_28_julio(self) -> np.ndarray:
        for _ in range(25):
            jx = self.rng.uniform(-14.5, 42.0)
            jz = 12.2 + self.rng.uniform(-1.1, 1.1)
            if not self._is_inside_building(jx, jz):
                return np.array([jx, self.get_terrain_y(jx, jz), jz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_reducto(self) -> np.ndarray:
        for _ in range(25):
            rz = self.rng.uniform(-36.0, 36.0)
            rx = 16.5 + self.rng.uniform(-1.1, 1.1)
            if not self._is_inside_building(rx, rz):
                return np.array([rx, self.get_terrain_y(rx, rz), rz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_av_armendariz(self) -> np.ndarray:
        for _ in range(30):
            az = self.rng.uniform(18.0, 44.0)
            coast_x = -17.0 - 0.18 * az
            ax = self.rng.uniform(coast_x + 3.0, 18.0)
            if not self._is_inside_building(ax, az):
                return np.array([ax, self.get_terrain_y(ax, az), az], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_ovalo_gutierrez(self) -> np.ndarray:
        for _ in range(30):
            gz = self.rng.uniform(-48.0, -24.0)
            coast_x = -17.0 - 0.18 * gz
            gx = self.rng.uniform(coast_x + 3.0, 12.0)
            if not self._is_inside_building(gx, gz):
                return np.array([gx, self.get_terrain_y(gx, gz), gz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_reducto_aurora(self) -> np.ndarray:
        for _ in range(30):
            gz = self.rng.uniform(-48.0, 48.0)
            gx = self.rng.uniform(18.0, 58.0)
            if not self._is_inside_building(gx, gz):
                return np.array([gx, self.get_terrain_y(gx, gz), gz], dtype=np.float32)
        return self._random_point_in_city_grid()

    def _random_point_in_city_grid(self) -> np.ndarray:
        for _ in range(50):
            gz = self.rng.uniform(-62.0, 58.0)
            coast_x = -17.0 - 0.18 * gz
            gx = self.rng.uniform(coast_x + 2.5, 58.0)
            if not self._is_inside_building(gx, gz):
                return np.array([gx, self.get_terrain_y(gx, gz), gz], dtype=np.float32)
        return np.array([2.2, self.get_terrain_y(2.2, 4.0), 4.0], dtype=np.float32)

    def _random_point_for_zone(self, zone: str) -> np.ndarray:
        dispatch = {
            "PARQUE_KENNEDY": self._random_point_in_kennedy,
            "MALECON": self._random_point_in_malecon,
            "AV_LARCO": self._random_point_in_av_larco,
            "AV_BENAVIDES": self._random_point_in_av_benavides,
            "AV_PARDO": self._random_point_in_av_pardo,
            "AV_AREQUIPA": self._random_point_in_av_arequipa,
            "AV_ESPINAR": self._random_point_in_av_espinar,
            "AV_ANGAMOS": self._random_point_in_av_angamos,
            "AV_RICARDO_PALMA": self._random_point_in_av_ricardo_palma,
            "AV_28_JULIO": self._random_point_in_av_28_julio,
            "AV_REDUCTO": self._random_point_in_av_reducto,
            "AV_ARMENDARIZ": self._random_point_in_av_armendariz,
            "OVALO_GUTIERREZ": self._random_point_in_ovalo_gutierrez,
            "REDUCTO_AURORA": self._random_point_in_reducto_aurora,
            "CIUDAD_GENERAL": self._random_point_in_city_grid,
        }
        fn = dispatch.get(zone, self._random_point_in_city_grid)
        return fn()

    def _init_pedestrians(self) -> None:
        self.pedestrians: List[PedestrianAvatar] = []
        outfit_colors = [
            [0.96, 0.30, 0.26],
            [0.20, 0.68, 0.98],
            [0.98, 0.82, 0.18],
            [0.22, 0.88, 0.56],
            [0.92, 0.42, 0.88],
            [0.98, 0.98, 1.00],
            [0.98, 0.56, 0.16],
            [0.32, 0.90, 0.92],
        ]
        zone_counts = [
            ("PARQUE_KENNEDY", 16),
            ("MALECON", 40),
            ("AV_LARCO", 20),
            ("AV_BENAVIDES", 24),
            ("AV_PARDO", 18),
            ("AV_AREQUIPA", 24),
            ("AV_ESPINAR", 22),
            ("AV_ANGAMOS", 26),
            ("AV_RICARDO_PALMA", 20),
            ("AV_28_JULIO", 22),
            ("AV_REDUCTO", 26),
            ("AV_ARMENDARIZ", 28),
            ("OVALO_GUTIERREZ", 30),
            ("REDUCTO_AURORA", 44),
            ("CIUDAD_GENERAL", 60),
        ]
        idx = 0
        for zone_name, count in zone_counts:
            for _ in range(count):
                p = self._random_point_for_zone(zone_name)
                t = self._random_point_for_zone(zone_name)
                self.pedestrians.append(
                    PedestrianAvatar(
                        zone=zone_name,
                        pos=p.copy(),
                        target_pos=t,
                        color=outfit_colors[idx % len(outfit_colors)],
                        speed=self.rng.uniform(0.55, 0.95),
                        walk_phase=self.rng.uniform(0.0, math.tau),
                    )
                )
                idx += 1

    def _init_vehicles(self) -> None:
        self.vehicles: List[CivilianVehicle] = []
        civil_palette = [
            ("AUTO", [0.82, 0.85, 0.90]),
            ("AUTO", [0.22, 0.26, 0.34]),
            ("AUTO", [0.58, 0.62, 0.68]),
            ("SUV",  [0.16, 0.34, 0.54]),
            ("SUV",  [0.48, 0.18, 0.20]),
            ("TAXI", [0.95, 0.80, 0.14]),
            ("BUS",  [0.20, 0.52, 0.78]),
        ]
        corridors = [
            ("Av. José Larco", "Z", 2.2, -3.5, 28.0, 7),
            ("Av. Alfredo Benavides", "X", 5.0, -2.5, 30.0, 7),
            ("Av. José Pardo", "X", -1.5, -14.5, -1.5, 5),
            ("Av. Arequipa", "Z", -1.2, -35.0, -2.5, 6),
            ("Av. Comandante Espinar", "Z", -8.2, -30.0, -2.0, 5),
            ("Av. Angamos", "X", -14.5, -14.0, 30.0, 6),
            ("Av. Ricardo Palma", "X", -2.2, -1.5, 29.0, 5),
            ("Av. 28 de Julio", "X", 12.2, -15.5, 28.0, 6),
            ("Av. Reducto / Paseo República", "Z", 16.5, -26.0, 28.0, 6),
            ("Malecón de la Reserva", "Z", -12.6, -20.0, 24.0, 5),
        ]
        idx = 0
        for road_name, axis, base_coord, s_min, s_max, count in corridors:
            for k in range(count):
                direction = 1.0 if (k % 2 == 0) else -1.0
                lane_offset = 0.42 * direction
                lane_coord = base_coord + lane_offset
                span_pos = s_min + ((k + 0.5) / count) * (s_max - s_min)
                if axis == "X":
                    vx, vz = span_pos, lane_coord
                else:
                    vx, vz = lane_coord, span_pos
                vy = self.get_terrain_y(vx, vz)
                vkind, vcol = civil_palette[idx % len(civil_palette)]
                spd = self.rng.uniform(2.6, 4.4) if vkind != "BUS" else self.rng.uniform(2.0, 2.8)
                self.vehicles.append(
                    CivilianVehicle(
                        road_name=road_name,
                        axis=axis,
                        direction=direction,
                        lane_coord=lane_coord,
                        pos=np.array([vx, vy, vz], dtype=np.float32),
                        speed=spd,
                        base_speed=spd,
                        color=list(vcol),
                        vehicle_kind=vkind,
                    )
                )
                idx += 1

    def _init_helicopters(self) -> None:
        # Helipuerto en La Aurora / Reducto Este (42.0, y, 22.0)
        self.helipad_center = np.array([42.0, self.get_terrain_y(42.0, 22.0), 22.0], dtype=np.float32)
        base1 = np.array([40.0, self.get_terrain_y(40.0, 20.0) + 0.60, 20.0], dtype=np.float32)
        base2 = np.array([44.0, self.get_terrain_y(44.0, 20.0) + 0.60, 20.0], dtype=np.float32)
        base3 = np.array([42.0, self.get_terrain_y(42.0, 24.5) + 0.60, 24.5], dtype=np.float32)
        self.helicopters = [
            MonitoringHelicopter(
                callsign="HELI-RESCATE-01 (Rescate Aéreo)",
                base_pos=base1.copy(),
                pos=base1.copy(),
                orbit_center=np.array([-18.0, 0.0, 26.0], dtype=np.float32),
                orbit_radius=14.0,
                orbit_angle=0.5,
                cruise_altitude=13.5,
                active=False,
                state="EN BASE — LISTO POST-SISMO",
                rotor_angle=0.0,
            ),
            MonitoringHelicopter(
                callsign="HELI-BOMBEROS-02 (Búsqueda y Fuego)",
                base_pos=base2.copy(),
                pos=base2.copy(),
                orbit_center=np.array([38.0, 0.0, -6.0], dtype=np.float32),
                orbit_radius=16.0,
                orbit_angle=2.4,
                cruise_altitude=15.0,
                active=False,
                state="EN BASE — LISTO POST-SISMO",
                rotor_angle=0.0,
            ),
            MonitoringHelicopter(
                callsign="HELI-FAP-03 (Monitoreo Aéreo)",
                base_pos=base3.copy(),
                pos=base3.copy(),
                orbit_center=np.array([-14.0, 0.0, -38.0], dtype=np.float32),
                orbit_radius=18.0,
                orbit_angle=4.1,
                cruise_altitude=16.5,
                active=False,
                state="EN BASE — LISTO POST-SISMO",
                rotor_angle=0.0,
            ),
        ]

    def _finish_game(self, victory: bool, title: str, reason: str) -> None:
        if self.game_over:
            return
        self.game_over = True
        self.victory = victory
        self.end_title = title
        self.end_reason = reason
        if self.audio is not None and hasattr(self.audio, "stop_quake_rumble"):
            self.audio.stop_quake_rumble()
        if self.audio is not None and hasattr(self.audio, "stop_heli_rotor"):
            self.audio.stop_heli_rotor()
        if self.audio is not None and hasattr(self.audio, "stop_all_unit_sirens"):
            self.audio.stop_all_unit_sirens()
        if self.audio is not None and hasattr(self.audio, "stop_heli_rotor"):
            self.audio.stop_heli_rotor()
        self._play_audio("resolved" if victory else "error_buzz")
        self.status_banner = f"{title}: {reason}"

    def start_simulation(self) -> None:
        if self.phase == self.PHASE_INTRO:
            self._play_audio("ui_click")
            self.phase = self.PHASE_NORMAL
            self.sim_time = 0.0
            self.pre_quake_countdown = 8.0
            self.p_wave_warned = False
            self.phase_label = "NORMAL — T-8.0s AL SISMO"
            self.status_banner = "Actividad normal en Miraflores. Ruptura marina 8.0 Mw iniciará en 8 segundos..."

    def order_evacuation_to_parks(self, play_sound: bool = True) -> None:
        first_activation = not self.evacuation_order_active
        self.evacuation_order_active = True
        if play_sound:
            self._play_audio("p_wave_alert")
        if first_activation:
            self.score += 150
        if not self.safe_parks:
            self._init_safe_parks()

        for ped in self.pedestrians:
            ped.evacuating = True
            ped.speed = max(ped.speed, 0.95)
            nearest_park = min(
                self.safe_parks,
                key=lambda pk: float(np.hypot(pk.center[0] - ped.pos[0], pk.center[2] - ped.pos[2])),
            )
            ang = self.rng.uniform(0.0, math.tau)
            dist = self.rng.uniform(0.2, nearest_park.radius * 0.72)
            tx = float(nearest_park.center[0] + math.cos(ang) * dist)
            tz = float(nearest_park.center[2] + math.sin(ang) * dist)
            ped.target_pos = np.array([tx, self.get_terrain_y(tx, tz), tz], dtype=np.float32)
            ped.target_park_name = nearest_park.name

        self.status_banner = (
            "ORDEN DE EVACUACIÓN ACTIVA (+150 pts): Población dirigiéndose a parques seguros de Miraflores."
        )

    def trigger_alert_and_helicopters(self) -> None:
        if self.phase != self.PHASE_POST:
            self._play_audio("ui_click")
            self.status_banner = (
                "Protocolo aéreo: los helicópteros esperan orden [V] al finalizar el sismo (Post-Sismo)."
            )
            return

        target_inc = self.selected_incident if self.selected_incident is not None else (self.incidents[0] if self.incidents else None)
        self.tsunami_alert_active = True
        if self.audio is not None and hasattr(self.audio, "start_heli_rotor"):
            self.audio.start_heli_rotor()

        if not self.heli_alert_active:
            self.heli_alert_active = True
            self.score += 100
            for idx_h, h in enumerate(self.helicopters):
                h.active = True
                h.state = "DESPEGANDO"
                if idx_h == 0:
                    h.target_incident = target_inc
            if target_inc is not None:
                self.status_banner = (
                    f"ORDEN AÉREA (+100 pts): {self.helicopters[0].callsign} despegando para confirmar '{target_inc.title}'."
                )
            else:
                self.status_banner = "ORDEN AÉREA (+100 pts): Helicópteros despegando desde Helipuerto Este."
        else:
            self.helicopters[0].target_incident = target_inc
            if target_inc is not None:
                self.helicopters[0].state = "EN_RUTA"
                self.status_banner = f"CONFIRMACIÓN AÉREA: {self.helicopters[0].callsign} volando hacia '{target_inc.title}'."
            else:
                self.status_banner = "ALERTA AÉREA ACTIVA: Helicópteros patrullando Miraflores."

    def _trigger_earthquake(self) -> None:
        self.phase = self.PHASE_QUAKE
        self.quake_elapsed = 0.0
        self.quake_intensity = 1.0

        self.noise_wave_radius = 2.0
        self.p_wave_radius = 0.0
        self.s_wave_radius = 0.0
        self.tsunami_wave_radius = 0.0
        self.s_wave_warned = False

        self.phase_label = "RUPTURA MARINA 8.0 Mw — ONDAS EN PROPAGACIÓN"
        if self.audio is not None and hasattr(self.audio, "start_quake_rumble"):
            self.audio.start_quake_rumble()
            self.audio.set_quake_volume(0.25)

        self.status_banner = (
            "¡RUPTURA MARINA 8.0 Mw! [1] Ruido Sísmico (Amarillo) -> [2] Onda P (Naranja) -> [3] Onda S (Rojo)."
        )

    @staticmethod
    def _build_context_hint(
        disaster_kind: str,
        report_count: int,
        is_real: bool,
        rumor_exposed: bool = False,
    ) -> str:
        if not is_real:
            if rumor_exposed:
                return "Sin más testigos: es un rumor. Pulsa [X] para descartar."
            if report_count >= 2:
                return "2 mensajes reenviados sin fotos ni confirmación."
            return "Solo 1 llamada anónima sin corroboración."

        hints = {
            "DERRUMBE_MALECON": {
                1: "1 llamada reporta caída de rocas en Bajada Armendáriz.",
                2: "2 transeúntes reportan bloqueo vial en Malecón Sur.",
                3: "3 vecinos distintos confirman derrumbe en Malecón Sur.",
            },
            "DERRUMBE_EDIFICIO": {
                1: "1 llamada anónima reporta polvo en Av. Pardo / Espinar.",
                2: "2 reportes indican colapso parcial de fachada.",
                3: "3 testigos confirman edificio colapsado con heridos.",
            },
            "EXPLOSION_GAS": {
                1: "1 llamada menciona olor fuerte a gas en Benavides / Reducto.",
                2: "2 vecinos escucharon estruendo y ven humo denso.",
                3: "3 vecinos distintos reportan humo y llamas activas.",
            },
        }
        kind_map = hints.get(disaster_kind, {})
        return kind_map.get(min(3, max(1, report_count)), "Reporte ciudadano recibido en la Central 911.")

    def _spawn_initial_incidents(self) -> None:
        if self.incidents_spawned:
            return
        self.incidents_spawned = True

        # 4 emergencias reales + 3 rumores falsos en los 4 extremos de Miraflores (lejos de Parque Kennedy)
        spots = [
            (
                "Derrumbe en el Malecón",
                "Malecón de la Reserva / Larcomar (Oeste-Sur)",
                np.array([-18.0, self.get_terrain_y(-18.0, 26.0), 26.0], dtype=np.float32),
                3,
                "DERRUMBE_MALECON",
                True,
                2,      # Ya inicia con 2/3 testigos -> falta 1 para confirmar
                5.0,
                125.0,
            ),
            (
                "Rumor: Tsunami en Óvalo Gutiérrez",
                "Extremo Norte / Óvalo Gutiérrez - Av. Santa Cruz",
                np.array([-14.0, self.get_terrain_y(-14.0, -46.0), -46.0], dtype=np.float32),
                3,
                "FALSO_RUMOR",
                False,  # FALSO RUMOR (1/3 testigo; dura 60s)
                1,
                999.0,
                60.0,
            ),
            (
                "Derrumbe de Edificio Multifamiliar",
                "Sector Suroeste / Malecón Cisneros - Faro",
                np.array([-26.0, self.get_terrain_y(-26.0, -18.0), -18.0], dtype=np.float32),
                2,
                "DERRUMBE_EDIFICIO",
                True,
                1,
                7.0,
                135.0,
            ),
            (
                "Rumor: Caída de Puente Angamos",
                "Extremo Noreste / Av. Angamos Este - Vía Expresa",
                np.array([38.0, self.get_terrain_y(38.0, -38.0), -38.0], dtype=np.float32),
                1,
                "FALSO_RUMOR",
                False,  # FALSO RUMOR (1/3 testigo; dura 68s)
                1,
                999.0,
                68.0,
            ),
            (
                "Explosión de Gas en Avenida",
                "Extremo Sureste / Av. Benavides - Reducto Sur",
                np.array([44.0, self.get_terrain_y(44.0, 36.0), 36.0], dtype=np.float32),
                1,
                "EXPLOSION_GAS",
                True,
                1,
                9.0,
                145.0,
            ),
            (
                "Incendio en Subestación Eléctrica",
                "Sector Este / Av. Rep. de Panamá - La Aurora",
                np.array([48.0, self.get_terrain_y(48.0, -6.0), -6.0], dtype=np.float32),
                1,
                "EXPLOSION_GAS",
                True,
                1,
                11.0,
                155.0,
            ),
            (
                "Rumor: Deslizamiento en Quebrada",
                "Extremo Sur / Bajada Armendáriz - Quebrada",
                np.array([-6.0, self.get_terrain_y(-6.0, 48.0), 48.0], dtype=np.float32),
                3,
                "FALSO_RUMOR",
                False,  # FALSO RUMOR (2/3 testigos; dura 64s)
                2,
                999.0,
                64.0,
            ),
        ]
        self.incidents = [
            Incident(
                title=t,
                zone=z,
                pos=p,
                required_unit=u,
                disaster_kind=dk,
                is_real_emergency=is_real,
                report_count=rep,
                tiger_formed=(rep >= 3),
                next_report_in=nxt,
                timer=tmr,
                context_hint=self._build_context_hint(dk, rep, is_real),
            )
            for (t, z, p, u, dk, is_real, rep, nxt, tmr) in spots
        ]
        self.selected_incident = self.incidents[0]

    def verify_selected_incident(self) -> None:
        """Corrobora un reporte buscando más testigos ([C] VERIFICAR / CORROBORAR)."""
        if self.selected_incident is None and self.incidents:
            self.selected_incident = self.incidents[0]
        inc = self.selected_incident
        if inc is None:
            self._play_audio("error_buzz")
            self.status_banner = "No hay reportes ciudadanos seleccionados para verificar."
            return

        if not inc.is_real_emergency:
            inc.rumor_exposed = True
            inc.context_hint = self._build_context_hint(
                inc.disaster_kind, inc.report_count, False, rumor_exposed=True
            )
            self._play_audio("ui_click")
            self.status_banner = (
                f"VERIFICACIÓN '{inc.title}': Sin más testigos: es un rumor. Pulsa [X] DESCARTAR RUMOR (+150 pts)."
            )
            return

        if inc.report_count < 3:
            inc.report_count += 1
            inc.context_hint = self._build_context_hint(inc.disaster_kind, inc.report_count, True)
            if inc.report_count >= 3:
                inc.tiger_formed = True
                self._play_audio("tiger_alert")
                if inc.disaster_kind == "EXPLOSION_GAS":
                    self._play_audio("siren_fire")
                self.status_banner = (
                    f"¡3/3 TIGRE CONFIRMADO! '{inc.title}' verificado por 3 testigos. ¡Despacha la unidad ahora!"
                )
            else:
                self._play_audio("incoming_call")
                self.status_banner = (
                    f"CORROBORACIÓN ({inc.report_count}/3): Falta 1 testigo más para confirmar '{inc.title}'."
                )
        else:
            self._play_audio("ui_click")
            self.status_banner = f"'{inc.title}' ya está confirmado (3/3). Despacha la unidad recomendada en el Paso 3."

    def discard_selected_incident(self) -> None:
        """Descarta un falso rumor 1/3 o 2/3 ([X] DESCARTAR RUMOR). Penaliza si es emergencia real."""
        if self.selected_incident is None and self.incidents:
            self.selected_incident = self.incidents[0]
        inc = self.selected_incident
        if inc is None:
            self._play_audio("error_buzz")
            self.status_banner = "No hay reportes ciudadanos seleccionados para descartar."
            return

        if not inc.is_real_emergency:
            self.incidents.remove(inc)
            self.score += 150
            self.credibility = min(100, self.credibility + 5)
            self._play_audio("resolved")
            self.status_banner = (
                f"RUMOR DESCARTADO (+150 pts): '{inc.title}' ({inc.report_count}/3) era una falsa alarma."
            )
            self.selected_incident = self.incidents[0] if self.incidents else None
            return

        # Descartar una emergencia real penaliza -30% de credibilidad
        self.credibility = max(0, self.credibility - 30)
        self._play_audio("error_buzz")
        self.status_banner = (
            f"¡ERROR! '{inc.title}' es una emergencia real en curso — NO descartar. Credibilidad -30% ({self.credibility}%)."
        )
        if self.credibility <= 0:
            self._finish_game(
                False,
                "DERROTA — COLAPSO OPERATIVO EN CENTRAL 911",
                "Descartaste emergencias reales y agotaste la credibilidad operativa.",
            )

    def dispatch_unit(self, unit_type: int) -> None:
        if self.selected_incident is None and self.incidents:
            self.selected_incident = self.incidents[0]
        if self.selected_incident is None:
            self._play_audio("error_buzz")
            self.status_banner = "No hay alertas activas para despachar unidades en este momento."
            return

        inc = self.selected_incident

        # Regla central: "Tres personas hacen un tigre" -> No despachar a rumores sin 3/3 fuentes
        if not inc.is_real_emergency or inc.report_count < 3:
            self.false_dispatches += 1
            self.credibility = max(0, self.credibility - 25)
            self.score = max(0, self.score - 100)
            self._play_audio("error_buzz")
            if not inc.is_real_emergency:
                self.incidents.remove(inc)
                self.selected_incident = self.incidents[0] if self.incidents else None
                self.status_banner = (
                    f"¡FALSA ALARMA! Despachaste a un rumor ({inc.report_count}/3) sin descartar. Credibilidad -25% ({self.credibility}%)."
                )
            else:
                self.status_banner = (
                    f"¡AÚN NO CONFIRMADO ({inc.report_count}/3)! Requiere 3/3 testigos antes de despachar. Credibilidad -25%."
                )
            if self.credibility <= 0:
                self._finish_game(
                    False,
                    "DERROTA — COLAPSO OPERATIVO EN CENTRAL 911",
                    "Despachaste unidades a rumores sin confirmar y agotaste la credibilidad operativa.",
                )
            return

        if inc.assigned_unit is not None:
            self._play_audio("ui_click")
            self.status_banner = f"Ya hay una unidad en camino hacia '{inc.title}'."
            return

        for u in self.units:
            if u.unit_type == unit_type and u.is_available:
                u.is_available = False
                u.target_incident = inc
                u.work_timer = 3.2
                u.arrived_at_scene = False
                inc.assigned_unit = unit_type
                if self.audio is not None and hasattr(self.audio, "start_unit_siren"):
                    self.audio.start_unit_siren(unit_type)
                else:
                    siren_map = {1: "siren_fire", 2: "siren_ambulance", 3: "siren_police"}
                    self._play_audio(siren_map.get(unit_type, "dispatch_ok"))
                self.status_banner = f"DESPACHO 911: {u.name} en camino hacia '{inc.title}' [3/3 CONFIRMADO]."
                return

        self._play_audio("error_buzz")
        self.status_banner = "Esa unidad ya está atendiendo una emergencia. Espera a que regrese o quede libre."

    def update(self, dt: float) -> None:
        self.elapsed_time += dt
        if self._rock_sound_cooldown > 0.0:
            self._rock_sound_cooldown = max(0.0, self._rock_sound_cooldown - dt)

        for idx_h, h in enumerate(self.helicopters):
            if not h.active:
                h.rotor_angle = 0.0
                h.pos = h.base_pos.copy()
                h.state = "EN BASE — LISTO POST-SISMO"
                continue

            h.rotor_angle = (h.rotor_angle + dt * 32.0) % math.tau
            h.orbit_angle = (h.orbit_angle + dt * 0.48) % math.tau

            # Despegue vertical suave desde la base antes de desplazarse
            if h.state == "DESPEGANDO":
                h.pos[0] = h.base_pos[0]
                h.pos[2] = h.base_pos[2]
                h.pos[1] = min(h.cruise_altitude, float(h.pos[1]) + 5.0 * dt)
                if h.pos[1] >= h.cruise_altitude - 0.12:
                    h.pos[1] = h.cruise_altitude
                    h.state = "EN_RUTA"
                continue

            t_inc = getattr(h, "target_incident", None)
            if idx_h == 0 and t_inc is not None and t_inc in self.incidents:
                desired = np.array([t_inc.pos[0], h.cruise_altitude, t_inc.pos[2]], dtype=np.float32)
                h.state = "CONFIRMANDO"
                diff = desired - h.pos
                dist = float(np.linalg.norm(diff))
                if dist > 3.0:
                    step = min(dist, 18.0 * dt)
                    h.pos += (diff / dist) * step
                else:
                    # Confirmación visual desde el aire al llegar sobre la zona
                    if t_inc.is_real_emergency:
                        t_inc.report_count = 3
                        t_inc.tiger_formed = True
                        t_inc.context_hint = self._build_context_hint(t_inc.disaster_kind, 3, True)
                        self._play_audio("tiger_alert")
                        self.status_banner = (
                            f"CONFIRMACIÓN AÉREA (3/3 TIGRE): '{t_inc.title}' verificado desde el aire. ¡Despacha ayuda!"
                        )
                    else:
                        self.incidents.remove(t_inc)
                        self.score += 150
                        self._play_audio("resolved")
                        self.status_banner = (
                            f"[RUMOR DESCARTADO DESDE EL AIRE] (+150 pts): '{t_inc.title}' era falsa alarma."
                        )
                        if self.selected_incident == t_inc:
                            self.selected_incident = self.incidents[0] if self.incidents else None
                    h.target_incident = None
                    h.state = "PATRULLANDO"
            else:
                desired = np.array([
                    h.orbit_center[0] + math.cos(h.orbit_angle) * h.orbit_radius,
                    h.cruise_altitude,
                    h.orbit_center[2] + math.sin(h.orbit_angle) * h.orbit_radius,
                ], dtype=np.float32)
                diff = desired - h.pos
                dist = float(np.linalg.norm(diff))
                if dist > 0.15:
                    step = min(dist, 10.0 * dt)
                    h.pos += (diff / dist) * step
                    if dist < 3.0:
                        h.state = "PATRULLANDO"
                else:
                    h.state = "PATRULLANDO"

        for ped in self.pedestrians:
            ped.walk_phase = (ped.walk_phase + dt * (10.5 if ped.evacuating else 5.2)) % math.tau
            to_target = ped.target_pos - ped.pos
            to_target[1] = 0.0
            dist = float(np.linalg.norm(to_target))
            if dist < 0.25:
                if not ped.evacuating:
                    ped.target_pos = self._random_point_for_zone(ped.zone)
                else:
                    ang = self.rng.uniform(0.0, math.tau)
                    r = self.rng.uniform(0.15, 1.35)
                    nx = float(ped.target_pos[0] + math.cos(ang) * r * 0.35)
                    nz = float(ped.target_pos[2] + math.sin(ang) * r * 0.35)
                    ped.target_pos = np.array([nx, self.get_terrain_y(nx, nz), nz], dtype=np.float32)
            else:
                dir_xz = to_target / dist
                nx = float(ped.pos[0] + dir_xz[0] * ped.speed * dt)
                nz = float(ped.pos[2] + dir_xz[2] * ped.speed * dt)
                ped.pos[0] = nx
                ped.pos[2] = nz
            ped.pos[1] = self.get_terrain_y(float(ped.pos[0]), float(ped.pos[2]))

        for veh in getattr(self, "vehicles", []):
            slow_factor = 0.25 if getattr(self, "active_wave_stage", 0) == 3 else 1.0
            for inc in self.incidents:
                if inc.is_real_emergency and float(np.hypot(inc.pos[0] - veh.pos[0], inc.pos[2] - veh.pos[2])) < 4.2:
                    slow_factor = 0.0
                    break
            eff_speed = veh.base_speed * slow_factor
            if veh.axis == "X":
                veh.pos[0] += veh.direction * eff_speed * dt
                if veh.pos[0] > 31.0:
                    veh.pos[0] = -15.5
                elif veh.pos[0] < -15.5:
                    veh.pos[0] = 31.0
                veh.pos[2] = veh.lane_coord
            else:
                veh.pos[2] += veh.direction * eff_speed * dt
                if veh.pos[2] > 30.0:
                    veh.pos[2] = -34.0
                elif veh.pos[2] < -34.0:
                    veh.pos[2] = 30.0
                veh.pos[0] = veh.lane_coord
            veh.pos[1] = self.get_terrain_y(float(veh.pos[0]), float(veh.pos[2]))

        if self.phase == self.PHASE_INTRO or self.game_over:
            return

        self.sim_time += dt
        self.game_time_remaining = max(0.0, self.MAX_GAME_DURATION - self.sim_time)

        # Condición de derrota por límite máximo de tiempo (< 5 minutos)
        if self.game_time_remaining <= 0.0:
            self._finish_game(
                False,
                "DERROTA — TIEMPO LÍMITE DE 4:00 MIN AGOTADO",
                f"Se agotó el tiempo del simulacro. Resolviste {self.resolved_tigers}/{self.target_tigers_to_win} emergencias confirmadas.",
            )
            return

        if self.phase == self.PHASE_NORMAL:
            self.pre_quake_countdown = max(0.0, 8.0 - self.sim_time)
            self.phase_label = f"NORMAL — RUPTURA EN {self.pre_quake_countdown:0.1f}s"
            self.active_wave_stage = 0
            self.active_wave_name = "CALMA SÍSMICA (0.00 g)"
            self.current_pga_g = 0.002 * math.sin(self.sim_time * 9.0)
            self.seismogram_history.append((self.sim_time, self.current_pga_g, 0))

            if self.pre_quake_countdown <= 0.0:
                self._trigger_earthquake()
            return

        dist_igp = float(np.hypot(self.igp_station_pos[0] - self.quake_center[0], self.igp_station_pos[2] - self.quake_center[2]))

        if self.phase == self.PHASE_QUAKE:
            self.quake_elapsed += dt
            self.noise_wave_radius += 17.5 * dt
            if self.quake_elapsed >= 3.0:
                self.p_wave_radius += 10.5 * dt
            if self.quake_elapsed >= 7.0:
                self.s_wave_radius += 6.2 * dt

            if self.p_wave_radius >= dist_igp:
                self.seismic_p_elapsed += dt

            p_timer_str = f"{int(self.seismic_p_elapsed // 60):02d}:{self.seismic_p_elapsed % 60:04.1f}s"

            if self.seismic_p_elapsed < 18.0:
                self.quake_intensity = 1.0
            else:
                decay_t = (self.seismic_p_elapsed - 18.0) / max(1.0, self.quake_duration - 18.0)
                self.quake_intensity = max(0.0, 1.0 - 0.85 * (decay_t ** 1.25))

            if self.s_wave_radius >= dist_igp:
                self.active_wave_stage = 3
                self.active_wave_name = f"ESTACIÓN IGP MALECÓN: ONDA S — REMESÓN FUERTE | T+{p_timer_str}"
                self.phase_label = f"SISMO 8.0 Mw — ONDA S | TIGRES RESUELTOS: {self.resolved_tigers}/{self.target_tigers_to_win}"
                s_age = max(0.0, self.seismic_p_elapsed - 10.9)
                packet = 0.62 + 0.38 * math.sin(s_age * 2.8) * math.cos(s_age * 1.5)
                amp = 0.48 * packet * max(0.18, self.quake_intensity)
                sig = amp * (
                    0.58 * math.sin(self.quake_elapsed * 18.0)
                    + 0.30 * math.cos(self.quake_elapsed * 29.0)
                    + 0.22 * self.rng.uniform(-1.0, 1.0)
                )
                if not self.s_wave_warned:
                    self.s_wave_warned = True
                    self._play_audio("incoming_call")
                    self._spawn_initial_incidents()
                    self.status_banner = (
                        "¡LLAMADAS AL 911! Filtra rumores (1/3) y despacha unidades cuando 3 testigos confirmen ('3/3 TIGRE')."
                    )
            elif self.p_wave_radius >= dist_igp:
                self.active_wave_stage = 2
                self.active_wave_name = f"ESTACIÓN IGP MALECÓN: ONDA P — VIBRACIÓN LEVE | T+{p_timer_str}"
                self.phase_label = f"SISMO 8.0 Mw — ONDA P ALERTA SASPe | T+{p_timer_str}"
                amp = 0.082
                sig = amp * (0.75 * math.sin(self.quake_elapsed * 46.0) + 0.25 * math.cos(self.quake_elapsed * 62.0))
                if not self.p_wave_warned:
                    self.p_wave_warned = True
                    self.p_arrival_sim_time = self.sim_time
                    self._play_audio("p_wave_alert")
                    if not self.evacuation_order_active:
                        self.order_evacuation_to_parks(play_sound=False)
                    self.status_banner = (
                        "¡ONDA P EN EL MALECÓN! Evacuación iniciada hacia parques seguros. Prepárate para llamadas al 911."
                    )
            elif self.noise_wave_radius >= dist_igp:
                self.active_wave_stage = 1
                self.active_wave_name = "ESTACIÓN IGP MALECÓN: RUIDO SÍSMICO (SOLO SONIDO)"
                self.phase_label = "SISMO 8.0 Mw — RUIDO PRECURSOR EN MALECÓN"
                amp = 0.018
                sig = amp * (math.sin(self.quake_elapsed * 65.0) + 0.5 * math.cos(self.quake_elapsed * 83.0))
            else:
                self.active_wave_stage = 0
                self.active_wave_name = "ESTACIÓN IGP MALECÓN: EN ESPERA DE ONDAS"
                self.phase_label = "RUPTURA MARINA 8.0 Mw — ONDAS VIAJANDO HACIA EL MALECÓN"
                sig = 0.002 * math.sin(self.quake_elapsed * 12.0)

            self.current_pga_g = sig
            self.seismogram_history.append((self.sim_time, sig, self.active_wave_stage))

            if self.audio is not None and hasattr(self.audio, "set_quake_volume"):
                vol_by_stage = {0: 0.05, 1: 0.22, 2: 0.45, 3: 0.95}
                self.audio.set_quake_volume(vol_by_stage.get(self.active_wave_stage, 0.2) * max(0.25, self.quake_intensity))

            if self.active_wave_stage >= 2 and self.rng.random() < (0.10 if self.active_wave_stage == 2 else 0.35) and len(self.falling_rocks) < 35:
                rz = self.rng.uniform(-20.0, 28.0)
                rx = -17.0 - 0.18 * rz + self.rng.uniform(0.5, 2.2)
                ry = self.get_terrain_y(rx, rz)
                self.falling_rocks.append(
                    FallingRock(
                        pos=np.array([rx, ry, rz], dtype=np.float32),
                        vel=np.array([-self.rng.uniform(0.8, 1.8), -0.4, self.rng.uniform(-0.4, 0.4)], dtype=np.float32),
                        size=self.rng.uniform(0.22, 0.42),
                    )
                )
                if self._rock_sound_cooldown <= 0.0:
                    self._play_audio("rockfall")
                    self._rock_sound_cooldown = 1.6

            if self.seismic_p_elapsed >= self.quake_duration:
                self.phase = self.PHASE_POST
                self.quake_intensity = 0.0
                self.noise_wave_radius = 0.0
                self.p_wave_radius = 0.0
                self.s_wave_radius = 0.0
                self.tsunami_wave_radius = 0.0
                self.active_wave_stage = 4
                self.active_wave_name = "ESTACIÓN IGP MALECÓN: POST-SISMO (0.00 g)"
                if self.audio is not None and hasattr(self.audio, "stop_quake_rumble"):
                    self.audio.stop_quake_rumble()

                self.phase_label = f"POST-SISMO — RESUELVE LAS {self.target_tigers_to_win} EMERGENCIAS CONFIRMADAS"
                self.status_banner = (
                    "Post-Sismo: Pulsa [V] DESPEGAR HELI (CONFIRMAR) para enviar apoyo aéreo al reporte seleccionado."
                )

        elif self.phase == self.PHASE_POST:
            self.tsunami_wave_radius = 0.0
            self.active_wave_stage = 4
            self.active_wave_name = "ESTACIÓN IGP MALECÓN: POST-SISMO (0.00 g)"
            self.phase_label = f"POST-SISMO — EMERGENCIAS RESUELTAS: {self.resolved_tigers}/{self.target_tigers_to_win}"
            sig = 0.002 * math.sin(self.sim_time * 10.0)
            self.current_pga_g = sig
            self.seismogram_history.append((self.sim_time, sig, 4))

        for rock in list(self.falling_rocks):
            rock.vel[1] -= 4.5 * dt
            rock.pos += rock.vel * dt
            ground = self.get_terrain_y(float(rock.pos[0]), float(rock.pos[2]))
            if rock.pos[1] <= ground + 0.12:
                self.falling_rocks.remove(rock)

        # Movimiento de unidades despachadas
        for u in self.units:
            if not u.is_available and u.target_incident is not None:
                target = u.target_incident.pos
                diff = target - u.pos
                diff[1] = 0.0
                dist = float(np.linalg.norm(diff))
                if dist > 1.35:
                    u.heading = math.atan2(float(diff[0]), float(diff[2]))
                    u.pos += (diff / dist) * 9.0 * dt
                    u.pos[1] = self.get_terrain_y(float(u.pos[0]), float(u.pos[2]))
                else:
                    if not u.arrived_at_scene:
                        u.arrived_at_scene = True
                        if self.audio is not None and hasattr(self.audio, "stop_unit_siren"):
                            self.audio.stop_unit_siren(u.unit_type)
                        self._play_audio("dispatch_ok")
                    u.work_timer -= dt
                    if u.work_timer <= 0.0:
                        inc = u.target_incident
                        if inc in self.incidents:
                            self.incidents.remove(inc)
                            exact_unit = (u.unit_type == inc.required_unit)
                            bonus = 300 if exact_unit else 150
                            self.score += bonus
                            self.resolved_tigers += 1
                            self.rescued_count += self.rng.randint(5, 10)
                            self._play_audio("resolved")
                            unit_msg = "unidad especializada exacta" if exact_unit else "apoyo general"
                            self.status_banner = (
                                f"EMERGENCIA RESUELTA (+{bonus} pts, {unit_msg}): {inc.title} "
                                f"[{self.resolved_tigers}/{self.target_tigers_to_win}]."
                            )
                        u.target_incident = None
                        u.is_available = True
                        self.selected_incident = self.incidents[0] if self.incidents else None

        # Llegada progresiva de testigos ("Tres personas hacen un tigre") y temporizadores de incidentes
        for inc in list(self.incidents):
            inc.timer -= dt
            if inc.is_real_emergency and inc.report_count < 3:
                inc.next_report_in -= dt
                if inc.next_report_in <= 0.0:
                    inc.report_count += 1
                    inc.next_report_in = 5.5
                    inc.context_hint = self._build_context_hint(inc.disaster_kind, inc.report_count, True)
                    if inc.report_count >= 3:
                        inc.tiger_formed = True
                        self._play_audio("tiger_alert")
                        if inc.disaster_kind == "EXPLOSION_GAS":
                            self._play_audio("siren_fire")
                        self.status_banner = (
                            f"¡3/3 TIGRE CONFIRMADO! 3 testigos reportan '{inc.title}'. ¡Despacha la unidad requerida!"
                        )
                    else:
                        self._play_audio("incoming_call")

            if inc.timer <= 0.0:
                self.incidents.remove(inc)
                if inc.is_real_emergency:
                    self.missed_tigers += 1
                    self.credibility = max(0, self.credibility - 45)
                    self._play_audio("error_buzz")
                    self.status_banner = (
                        f"¡EMERGENCIA REAL NO ATENDIDA! {inc.title} colapsó. Credibilidad: {self.credibility}%."
                    )
                else:
                    self.status_banner = f"Rumor '{inc.title}' descartado automáticamente tras no recibir más testigos."
                if self.selected_incident == inc:
                    self.selected_incident = self.incidents[0] if self.incidents else None

        # Evaluar Condiciones de Victoria y Derrota
        if self.credibility <= 0 or self.missed_tigers >= 2:
            self._finish_game(
                False,
                "DERROTA — MIRAFLORES EN EMERGENCIA CRÍTICA",
                f"Se perdieron {self.missed_tigers} emergencias reales o la credibilidad 911 cayó a {self.credibility}%.",
            )
            return

        if self.incidents_spawned and self.resolved_tigers >= self.target_tigers_to_win:
            if not self.evacuation_order_active:
                self.order_evacuation_to_parks(play_sound=False)
            time_bonus = int(self.game_time_remaining) * 5
            self.score += time_bonus
            self._finish_game(
                True,
                "¡VICTORIA! — CENTRAL 911 MIRAFLORES TRIUNFA",
                f"Confirmaste y resolviste las {self.resolved_tigers}/{self.target_tigers_to_win} emergencias reales "
                f"filtrando rumores ('Tres personas hacen un tigre'). Bono tiempo: +{time_bonus} pts.",
            )
