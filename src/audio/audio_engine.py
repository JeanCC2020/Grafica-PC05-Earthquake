import numpy as np
import pygame


class SeismicAudioEngine:
    """
    Motor de audio procedural de alta claridad:
    - Retumbo sísmico con parada limpia inmediata al finalizar el sismo.
    - Alertas tipo Sistema de Alerta Temprana (SASPe / EWS) con armónicos y envolventes limpias.
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate
        self.enabled = False
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self.rumble_channel: pygame.mixer.Channel | None = None
        self.alert_channel: pygame.mixer.Channel | None = None

        try:
            pygame.mixer.pre_init(frequency=sample_rate, size=-16, channels=2, buffer=512)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(8)
            pygame.mixer.set_reserved(6)
            self.enabled = True
            self.rumble_channel = pygame.mixer.Channel(0)
            self.alert_channel = pygame.mixer.Channel(1)
            self.unit_siren_channels = {
                1: pygame.mixer.Channel(2),
                2: pygame.mixer.Channel(3),
                3: pygame.mixer.Channel(4),
            }
            self.heli_channel = pygame.mixer.Channel(5)
            self._synthesize_all()
        except pygame.error:
            self.enabled = False

    def _to_sound(self, mono_wave: np.ndarray) -> pygame.mixer.Sound:
        clipped = np.clip(mono_wave, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm, pcm))
        return pygame.sndarray.make_sound(stereo)

    def _env_adsr(self, n: int, attack: float = 0.03, release: float = 0.12) -> np.ndarray:
        env = np.ones(n, dtype=np.float32)
        att_n = max(1, int(self.sample_rate * attack))
        rel_n = max(1, int(self.sample_rate * release))
        if att_n < n:
            env[:att_n] = np.linspace(0.0, 1.0, att_n, dtype=np.float32)
        if rel_n < n:
            env[-rel_n:] = np.linspace(1.0, 0.0, rel_n, dtype=np.float32)
        return env

    def _synthesize_all(self) -> None:
        sr = self.sample_rate

        # 1. Retumbo sísmico profundo en bucle (sin clics en el borde)
        dur_rumble = 2.0
        t_r = np.linspace(0, dur_rumble, int(sr * dur_rumble), endpoint=False, dtype=np.float32)
        sub = (
            0.52 * np.sin(2.0 * np.pi * 34.0 * t_r)
            + 0.34 * np.sin(2.0 * np.pi * 51.0 * t_r)
            + 0.22 * np.sin(2.0 * np.pi * 68.0 * t_r)
        )
        rng = np.random.default_rng(101)
        filt_noise = np.convolve(rng.normal(0.0, 0.35, len(t_r)), np.ones(35) / 35.0, mode="same")
        mod = 0.78 + 0.22 * np.sin(2.0 * np.pi * 2.5 * t_r)
        rumble = (sub + filt_noise) * mod * 0.65
        self.sounds["quake_rumble"] = self._to_sound(rumble)

        # 2. Alerta Temprana de Sismo (SASPe / EWS: doble pulso de atención + tono descendente)
        dur_p = 1.15
        t_p = np.linspace(0, dur_p, int(sr * dur_p), endpoint=False, dtype=np.float32)
        freq_p = np.where(t_p < 0.35, 960.0, np.where(t_p < 0.50, 0.0, np.where(t_p < 0.85, 768.0, 640.0)))
        phase_p = np.cumsum(2.0 * np.pi * freq_p / sr)
        tone_p = 0.65 * np.sin(phase_p) + 0.25 * np.sin(2.0 * phase_p)
        tone_p[freq_p == 0.0] = 0.0
        self.sounds["p_wave_alert"] = self._to_sound(tone_p * self._env_adsr(len(t_p), 0.015, 0.08) * 0.68)

        # 3. Alerta de Tsunami DHN / INDECI (Sirena bitonal de emergencia clara y autoritativa)
        dur_tsu = 2.2
        t_tsu = np.linspace(0, dur_tsu, int(sr * dur_tsu), endpoint=False, dtype=np.float32)
        cycle = (t_tsu * 2.2) % 1.0
        f_tsu = np.where(cycle < 0.5, 660.0, 880.0)
        ph_tsu = np.cumsum(2.0 * np.pi * f_tsu / sr)
        wave_tsu = 0.62 * np.sin(ph_tsu) + 0.28 * np.sin(2.0 * ph_tsu) + 0.10 * np.sin(3.0 * ph_tsu)
        self.sounds["tsunami_alert"] = self._to_sound(wave_tsu * self._env_adsr(len(t_tsu), 0.04, 0.18) * 0.65)

        # 4. Llamada entrante central 911 (timbre suave de consola)
        dur_call = 0.42
        t_c = np.linspace(0, dur_call, int(sr * dur_call), endpoint=False, dtype=np.float32)
        f_c = np.where(t_c < 0.20, 740.0, 987.77)
        ph_c = np.cumsum(2.0 * np.pi * f_c / sr)
        call_wave = (0.65 * np.sin(ph_c) + 0.25 * np.sin(2.0 * ph_c)) * self._env_adsr(len(t_c), 0.015, 0.08) * 0.42
        self.sounds["incoming_call"] = self._to_sound(call_wave)

        # 5. Confirmación 3 fuentes ("Tres personas hacen un tigre": acorde mayor ascendente)
        dur_tig = 0.62
        t_g = np.linspace(0, dur_tig, int(sr * dur_tig), endpoint=False, dtype=np.float32)
        f_g = np.where(t_g < 0.18, 523.25, np.where(t_g < 0.36, 659.25, 783.99))
        ph_g = np.cumsum(2.0 * np.pi * f_g / sr)
        tiger_wave = (0.65 * np.sin(ph_g) + 0.25 * np.sin(2.0 * ph_g)) * self._env_adsr(len(t_g), 0.015, 0.14) * 0.50
        self.sounds["tiger_alert"] = self._to_sound(tiger_wave)

        # 6. Despacho de vehículo de emergencia (confirmación digital limpia)
        dur_d = 0.26
        t_d = np.linspace(0, dur_d, int(sr * dur_d), endpoint=False, dtype=np.float32)
        f_d = np.where(t_d < 0.12, 587.33, 880.0)
        ph_d = np.cumsum(2.0 * np.pi * f_d / sr)
        disp_wave = (0.7 * np.sin(ph_d) + 0.2 * np.sin(2.0 * ph_d)) * self._env_adsr(len(t_d), 0.01, 0.06) * 0.45
        self.sounds["dispatch_ok"] = self._to_sound(disp_wave)

        # 7. Emergencia resuelta (acorde cálido)
        dur_res = 0.58
        t_res = np.linspace(0, dur_res, int(sr * dur_res), endpoint=False, dtype=np.float32)
        chord = (
            np.sin(2.0 * np.pi * 523.25 * t_res)
            + 0.8 * np.sin(2.0 * np.pi * 659.25 * t_res)
            + 0.7 * np.sin(2.0 * np.pi * 783.99 * t_res)
        ) / 2.5
        self.sounds["resolved"] = self._to_sound(chord * self._env_adsr(len(t_res), 0.02, 0.22) * 0.48)

        # 8. Advertencia / Error suave
        dur_err = 0.30
        t_err = np.linspace(0, dur_err, int(sr * dur_err), endpoint=False, dtype=np.float32)
        err_wave = (0.6 * np.sin(2.0 * np.pi * 240.0 * t_err) + 0.3 * np.sin(2.0 * np.pi * 320.0 * t_err))
        self.sounds["error_buzz"] = self._to_sound(err_wave * self._env_adsr(len(t_err), 0.01, 0.08) * 0.45)

        # 9. Caída de rocas en el acantilado
        dur_rk = 0.48
        t_rk = np.linspace(0, dur_rk, int(sr * dur_rk), endpoint=False, dtype=np.float32)
        rk_noise = np.convolve(rng.normal(0.0, 0.55, len(t_rk)), np.ones(16) / 16.0, mode="same")
        rk_low = 0.42 * np.sin(2.0 * np.pi * 72.0 * t_rk)
        self.sounds["rockfall"] = self._to_sound((rk_noise + rk_low) * self._env_adsr(len(t_rk), 0.01, 0.25) * 0.48)

        # 10. Clic de interfaz
        dur_clk = 0.055
        t_clk = np.linspace(0, dur_clk, int(sr * dur_clk), endpoint=False, dtype=np.float32)
        clk_wave = np.sin(2.0 * np.pi * 1050.0 * t_clk) * np.exp(-t_clk * 65.0) * 0.32
        self.sounds["ui_click"] = self._to_sound(clk_wave)

        # 11. Sirena de Bomberos ("siren_fire": barrido wail 380->820->380 Hz + corneta neumática)
        dur_fire = 2.2
        t_fire = np.linspace(0, dur_fire, int(sr * dur_fire), endpoint=False, dtype=np.float32)
        f_wail = 600.0 - 220.0 * np.cos(2.0 * np.pi * t_fire / dur_fire)
        ph_wail = np.cumsum(2.0 * np.pi * f_wail / sr)
        wail = 0.58 * np.sin(ph_wail) + 0.28 * np.sin(2.0 * ph_wail) + 0.14 * np.sin(3.0 * ph_wail)
        horn_env = np.where(t_fire < 0.28, 1.0, 0.0) * np.exp(-np.maximum(0.0, t_fire - 0.18) * 14.0)
        horn = (
            0.55 * np.sin(2.0 * np.pi * 311.13 * t_fire)
            + 0.45 * np.sin(2.0 * np.pi * 369.99 * t_fire)
            + 0.25 * np.sin(2.0 * np.pi * 622.25 * t_fire)
        ) * horn_env
        fire_mix = (0.78 * wail + 0.45 * horn) * self._env_adsr(len(t_fire), 0.03, 0.22) * 0.56
        self.sounds["siren_fire"] = self._to_sound(fire_mix)

        # 12. Sirena de Policía / Serenazgo ("siren_police": bitonal rápido 680/920 Hz cada 0.22s)
        dur_pol = 2.0
        t_pol = np.linspace(0, dur_pol, int(sr * dur_pol), endpoint=False, dtype=np.float32)
        pol_step = np.floor(t_pol / 0.22).astype(np.int32)
        f_pol = np.where((pol_step % 2) == 0, 680.0, 920.0)
        ph_pol = np.cumsum(2.0 * np.pi * f_pol / sr)
        pol_wave = 0.62 * np.sin(ph_pol) + 0.26 * np.sin(2.0 * ph_pol) + 0.12 * np.sin(3.0 * ph_pol)
        self.sounds["siren_police"] = self._to_sound(pol_wave * self._env_adsr(len(t_pol), 0.02, 0.16) * 0.52)

        # 13. Sirena de Ambulancia SAMU ("siren_ambulance": yelp rápido 550<->980 Hz a 3.5 Hz)
        dur_amb = 2.0
        t_amb = np.linspace(0, dur_amb, int(sr * dur_amb), endpoint=False, dtype=np.float32)
        tri_mod = 2.0 * np.abs(2.0 * ((t_amb * 3.5) % 1.0) - 1.0) - 1.0
        f_amb = 765.0 + 215.0 * tri_mod
        ph_amb = np.cumsum(2.0 * np.pi * f_amb / sr)
        amb_wave = 0.62 * np.sin(ph_amb) + 0.26 * np.sin(2.0 * ph_amb) + 0.10 * np.sin(3.0 * ph_amb)
        self.sounds["siren_ambulance"] = self._to_sound(amb_wave * self._env_adsr(len(t_amb), 0.02, 0.16) * 0.52)

        # 14. Motor y rotor de helicóptero ("heli_rotor": golpe rítmico ~11.5 Hz + turbina ~440 Hz)
        dur_heli = 2.0
        t_h = np.linspace(0, dur_heli, int(sr * dur_heli), endpoint=False, dtype=np.float32)
        raw_h = rng.normal(0.0, 0.7, len(t_h))
        # Filtro pasa-bajas aproximado para banda grave (65–180 Hz)
        low_h = np.convolve(raw_h, np.ones(140) / 140.0, mode="same")
        blade_thump = 0.55 + 0.45 * np.sin(2.0 * np.pi * 11.5 * t_h)
        sub_rotor = 0.35 * np.sin(2.0 * np.pi * 68.0 * t_h) * blade_thump
        turbine = 0.08 * np.sin(2.0 * np.pi * 440.0 * t_h) + 0.04 * np.sin(2.0 * np.pi * 880.0 * t_h)
        heli_wave = (low_h * blade_thump * 2.4 + sub_rotor + turbine) * 0.55
        self.sounds["heli_rotor"] = self._to_sound(heli_wave)

    def start_quake_rumble(self) -> None:
        if self.enabled and self.rumble_channel and "quake_rumble" in self.sounds:
            self.rumble_channel.stop()
            self.rumble_channel.play(self.sounds["quake_rumble"], loops=-1, fade_ms=150)

    def set_quake_volume(self, intensity: float) -> None:
        if self.enabled and self.rumble_channel:
            self.rumble_channel.set_volume(float(np.clip(intensity * 0.85, 0.0, 0.90)))

    def stop_quake_rumble(self) -> None:
        if self.enabled and self.rumble_channel:
            self.rumble_channel.fadeout(120)
            self.rumble_channel.stop()
        # También detener cualquier sonido de caída de rocas en curso al terminar el sismo
        if self.enabled and "rockfall" in self.sounds:
            self.sounds["rockfall"].stop()

    def start_unit_siren(self, unit_type: int) -> None:
        if not self.enabled:
            return
        siren_map = {1: "siren_fire", 2: "siren_ambulance", 3: "siren_police"}
        sname = siren_map.get(unit_type)
        ch = getattr(self, "unit_siren_channels", {}).get(unit_type)
        if ch is not None and sname in self.sounds:
            ch.stop()
            ch.set_volume(0.55)
            ch.play(self.sounds[sname], loops=-1, fade_ms=120)

    def stop_unit_siren(self, unit_type: int) -> None:
        if not self.enabled:
            return
        ch = getattr(self, "unit_siren_channels", {}).get(unit_type)
        if ch is not None and ch.get_busy():
            ch.fadeout(350)

    def stop_all_unit_sirens(self) -> None:
        if not self.enabled:
            return
        for ch in getattr(self, "unit_siren_channels", {}).values():
            if ch.get_busy():
                ch.fadeout(200)

    def start_heli_rotor(self) -> None:
        if self.enabled and getattr(self, "heli_channel", None) is not None and "heli_rotor" in self.sounds:
            if not self.heli_channel.get_busy():
                self.heli_channel.set_volume(0.45)
                self.heli_channel.play(self.sounds["heli_rotor"], loops=-1, fade_ms=300)

    def stop_heli_rotor(self) -> None:
        if self.enabled and getattr(self, "heli_channel", None) is not None and self.heli_channel.get_busy():
            self.heli_channel.fadeout(500)

    def play(self, name: str) -> None:
        if not self.enabled or name not in self.sounds:
            return
        if name in ("p_wave_alert", "tsunami_alert") and self.alert_channel:
            self.alert_channel.play(self.sounds[name])
        else:
            self.sounds[name].play()