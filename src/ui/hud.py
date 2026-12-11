import numpy as np
import pygame


class EducationalHUD:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.is_fullscreen = False
        self.panel_hidden = False
        self._init_fonts()
        self.buttons = []

    def _init_fonts(self) -> None:
        pygame.font.init()
        self.font_title = pygame.font.SysFont("Segoe UI", 17, bold=True)
        self.font_panel_hdr = pygame.font.SysFont("Segoe UI", 15, bold=True)
        self.font_sub = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self.font_body = pygame.font.SysFont("Segoe UI", 13)
        self.font_small = pygame.font.SysFont("Segoe UI", 13)
        self.font_micro = pygame.font.SysFont("Segoe UI", 12)
        self.font_tag = pygame.font.SysFont("Segoe UI", 12, bold=True)

    def resize(self, width: int, height: int) -> None:
        self.width = max(800, width)
        self.height = max(500, height)

    def _project_to_screen(self, pos_3d: np.ndarray, view: np.ndarray, proj: np.ndarray):
        p = np.array([pos_3d[0], pos_3d[1], pos_3d[2], 1.0], dtype=np.float32)
        view_pos = p @ view
        if view_pos[2] >= -0.8:
            return None
        clip = view_pos @ proj
        w = float(clip[3])
        if w <= 0.001:
            return None
        ndc_x = clip[0] / w
        ndc_y = clip[1] / w
        ndc_z = clip[2] / w
        if abs(ndc_x) > 1.05 or abs(ndc_y) > 1.05 or ndc_z < -1.0 or ndc_z > 1.0:
            return None
        sx = int((ndc_x * 0.5 + 0.5) * self.width)
        sy = int((1.0 - (ndc_y * 0.5 + 0.5)) * self.height)
        return (sx, sy)

    def _draw_grounded_label(
        self,
        surf: pygame.Surface,
        text: str,
        ground_pt: tuple,
        bg_color=(12, 18, 28, 238),
        border_color=(90, 175, 235),
        text_color=(245, 250, 255),
    ) -> None:
        txt_surf = self.font_tag.render(text, True, text_color)
        tw, th = txt_surf.get_size()
        pin_h = 10
        rect = pygame.Rect(ground_pt[0] - tw // 2 - 7, ground_pt[1] - th - 6 - pin_h, tw + 14, th + 6)
        if rect.right < 0 or rect.left > self.width or rect.bottom < 0 or rect.top > self.height:
            return
        pygame.draw.line(surf, border_color, (ground_pt[0], ground_pt[1]), (ground_pt[0], rect.bottom), 2)
        pygame.draw.circle(surf, border_color, ground_pt, 3)

        pill = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        pygame.draw.rect(pill, bg_color, pill.get_rect(), border_radius=5)
        pygame.draw.rect(pill, border_color, pill.get_rect(), width=1, border_radius=5)
        pill.blit(txt_surf, (7, 3))
        surf.blit(pill, rect.topleft)

    def _draw_pill_label(
        self,
        surf: pygame.Surface,
        text: str,
        pos: tuple,
        bg_color=(12, 18, 28, 238),
        border_color=(90, 175, 235),
        text_color=(245, 250, 255),
    ) -> None:
        txt_surf = self.font_tag.render(text, True, text_color)
        tw, th = txt_surf.get_size()
        px, py = pos[0] - tw // 2 - 8, pos[1] - th // 2 - 4
        rect = pygame.Rect(px, py, tw + 16, th + 8)
        if rect.right < 0 or rect.left > self.width or rect.bottom < 0 or rect.top > self.height:
            return
        pill = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        pygame.draw.rect(pill, bg_color, pill.get_rect(), border_radius=6)
        pygame.draw.rect(pill, border_color, pill.get_rect(), width=2, border_radius=6)
        pill.blit(txt_surf, (8, 4))
        surf.blit(pill, rect.topleft)

    def _draw_crisp_button(
        self,
        surf: pygame.Surface,
        rect: pygame.Rect,
        text: str,
        fill_rgb: tuple,
        border_rgb: tuple,
        text_rgb: tuple = (255, 255, 255),
        font=None,
        align_left: bool = False,
    ) -> None:
        if font is None:
            font = self.font_sub
        pygame.draw.rect(surf, (*fill_rgb, 250), rect, border_radius=7)
        pygame.draw.rect(surf, (*border_rgb, 255), rect, width=2, border_radius=7)
        ts = font.render(text, True, text_rgb)
        if align_left:
            surf.blit(ts, (rect.x + 12, rect.centery - ts.get_height() // 2))
        else:
            surf.blit(ts, (rect.centerx - ts.get_width() // 2, rect.centery - ts.get_height() // 2))

    def _draw_seismogram_panel(self, surf: pygame.Surface, sim) -> None:
        """Dibuja el registro tiempo-historia (sismograma educativo) con código de colores por tipo de onda."""
        box_w = 430
        box_h = 162
        box_x = self.width - box_w - 14
        box_y = self.height - box_h - 72
        rect = pygame.Rect(box_x, box_y, box_w, box_h)

        bg = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        pygame.draw.rect(bg, (10, 15, 24, 246), bg.get_rect(), border_radius=10)
        pygame.draw.rect(bg, (85, 165, 235, 230), bg.get_rect(), width=2, border_radius=10)
        surf.blit(bg, rect.topleft)

        # Cabecera del sismograma
        hdr = self.font_sub.render("SISMOGRAMA TIEMPO-HISTORIA (ACELERACIÓN g)", True, (240, 248, 255))
        surf.blit(hdr, (box_x + 12, box_y + 8))

        stage = getattr(sim, "active_wave_stage", 0)
        stage_colors = {
            0: (145, 210, 175),
            1: (255, 225, 50),   # Amarillo: Ruido
            2: (255, 145, 35),   # Naranja: Onda P
            3: (255, 65, 65),    # Rojo: Onda S
            4: (75, 195, 255),   # Celeste: Post-sismo
        }
        st_col = stage_colors.get(stage, (220, 230, 240))
        st_lbl = self.font_micro.render(getattr(sim, "active_wave_name", "CALMA"), True, st_col)
        surf.blit(st_lbl, (box_x + 12, box_y + 26))

        # Área gráfica de la señal
        plot_rect = pygame.Rect(box_x + 12, box_y + 45, box_w - 24, 84)
        pygame.draw.rect(surf, (16, 24, 38, 255), plot_rect, border_radius=6)
        pygame.draw.rect(surf, (55, 85, 125, 255), plot_rect, width=1, border_radius=6)

        mid_y = plot_rect.centery
        # Líneas de referencia (0g y umbrales P / S)
        pygame.draw.line(surf, (60, 80, 105), (plot_rect.left + 2, mid_y), (plot_rect.right - 2, mid_y), 1)
        pygame.draw.line(surf, (80, 65, 45), (plot_rect.left + 2, mid_y - 14), (plot_rect.right - 2, mid_y - 14), 1)
        pygame.draw.line(surf, (80, 65, 45), (plot_rect.left + 2, mid_y + 14), (plot_rect.right - 2, mid_y + 14), 1)

        hist = list(getattr(sim, "seismogram_history", []))
        if len(hist) >= 2:
            n = len(hist)
            max_g = 0.55
            for i in range(1, n):
                _, val0, _ = hist[i - 1]
                _, val1, st1 = hist[i]
                x0 = plot_rect.left + int(((i - 1) / max(1, n - 1)) * (plot_rect.width - 8)) + 4
                x1 = plot_rect.left + int((i / max(1, n - 1)) * (plot_rect.width - 8)) + 4
                y0 = int(mid_y - np.clip(val0 / max_g, -1.0, 1.0) * (plot_rect.height * 0.44))
                y1 = int(mid_y - np.clip(val1 / max_g, -1.0, 1.0) * (plot_rect.height * 0.44))
                seg_col = stage_colors.get(st1, (140, 220, 180))
                pygame.draw.line(surf, seg_col, (x0, y0), (x1, y1), 2)

        # Leyenda educativa inferior
        leg_y = box_y + 135
        legends = [
            ("■ Ruido (Amarillo)", (255, 225, 50), box_x + 12),
            ("■ Onda P: Leve (Naranja)", (255, 145, 35), box_x + 136),
            ("■ Onda S: Fuerte (Rojo)", (255, 70, 70), box_x + 286),
        ]
        for ltxt, lcol, lx in legends:
            surf.blit(self.font_micro.render(ltxt, True, lcol), (lx, leg_y))

    def handle_click(self, pos: tuple, sim):
        for rect, action in self.buttons:
            if rect.collidepoint(pos):
                if hasattr(sim, "_play_audio") and action not in ("ALERT_HELI", "EVAC_PARKS") and not action.startswith("DISPATCH_"):
                    sim._play_audio("ui_click")
                if action == "START":
                    sim.start_simulation()
                    return True
                elif action == "RESET":
                    sim.reset(skip_intro=False)
                    return True
                elif action == "ALERT_HELI":
                    sim.trigger_alert_and_helicopters()
                    return True
                elif action == "EVAC_PARKS":
                    sim.order_evacuation_to_parks()
                    return True
                elif action == "TOGGLE_PANEL":
                    self.panel_hidden = not self.panel_hidden
                    return True
                elif action == "TOGGLE_FULLSCREEN":
                    return "TOGGLE_FULLSCREEN"
                elif action in ("CAL_LEFT", "CAL_RIGHT", "CAL_UP", "CAL_DOWN"):
                    return action
                elif action.startswith("DISPATCH_"):
                    unit_type = int(action.split("_")[1])
                    sim.dispatch_unit(unit_type)
                    return True
                elif action.startswith("SELECT_INC_"):
                    idx = int(action.split("_")[2])
                    if 0 <= idx < len(sim.incidents):
                        sim.selected_incident = sim.incidents[idx]
                    return True
        return False

    def draw(self, sim, view: np.ndarray, proj: np.ndarray, cam_dist: float) -> pygame.Surface:
        surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self.buttons = []

        # 1. Etiquetas de parques seguros y calles ancladas al suelo
        landmarks = [
            ("Parque Kennedy [ZONA SEGURA]", -0.8, 1.4, (110, 245, 165)),
            ("Parque 7 de Junio [ZONA SEGURA]", 0.4, -1.2, (110, 245, 165)),
            ("Parque del Amor — Malecón [ZONA SEGURA]", -13.5, 4.5, (110, 245, 165)),
            ("Parque Raimondi — Malecón [ZONA SEGURA]", -12.2, -9.5, (110, 245, 165)),
            ("Av. José Larco", 2.2, 11.5, (175, 220, 255)),
            ("Av. Alfredo Benavides", 14.0, 5.2, (175, 220, 255)),
            ("Av. José Pardo", -7.5, -1.5, (175, 220, 255)),
            ("Av. Arequipa", -1.2, -16.0, (175, 220, 255)),
            ("Av. Comandante Espinar", -8.2, -14.0, (175, 220, 255)),
            ("Av. Angamos", 8.0, -14.5, (175, 220, 255)),
            ("Av. 28 de Julio", 6.0, 12.2, (175, 220, 255)),
            ("Av. Reducto", 16.5, 4.0, (175, 220, 255)),
        ]
        if cam_dist < 85.0:
            for name, lx, lz, bcol in landmarks:
                ly = sim.get_terrain_y(lx, lz)
                if ly < 0.3:
                    continue
                ground_sc = self._project_to_screen(np.array([lx, ly + 0.05, lz], dtype=np.float32), view, proj)
                if ground_sc is not None:
                    self._draw_grounded_label(surf, name, ground_sc, border_color=bcol)

        # 1b. Etiqueta de la Estación Acelerográfica del IGP en el Malecón
        igp_pos = getattr(sim, "igp_station_pos", None)
        if igp_pos is not None:
            scr_igp = self._project_to_screen(igp_pos + np.array([0.0, 2.25, 0.0], dtype=np.float32), view, proj)
            if scr_igp is not None:
                stage_i = getattr(sim, "active_wave_stage", 0)
                b_col = (
                    (255, 85, 85) if stage_i == 3
                    else ((255, 165, 65) if stage_i == 2
                    else ((245, 220, 75) if stage_i == 1 else (80, 220, 150)))
                )
                self._draw_pill_label(
                    surf,
                    "ESTACIÓN IGP — MALECÓN",
                    scr_igp,
                    bg_color=(12, 24, 38, 238),
                    border_color=b_col,
                )

        # 2. Etiquetas aéreas de helicópteros
        for h in getattr(sim, "helicopters", []):
            if h.active:
                hsc = self._project_to_screen(h.pos + np.array([0.0, 1.5, 0.0], dtype=np.float32), view, proj)
                if hsc is not None:
                    self._draw_pill_label(
                        surf,
                        f"{h.callsign} [{h.state}]",
                        hsc,
                        bg_color=(12, 28, 48, 242),
                        border_color=(95, 220, 255),
                    )

        # 3. Marcadores de incidentes en pantalla
        for idx, inc in enumerate(sim.incidents):
            sc = self._project_to_screen(inc.pos + np.array([0.0, 2.0, 0.0], dtype=np.float32), view, proj)
            if sc is not None:
                is_sel = (inc == sim.selected_incident)
                tag = f"#{idx+1} {inc.title}"
                bcol = (255, 230, 70) if is_sel else (255, 95, 85)
                self._draw_pill_label(surf, tag, sc, bg_color=(36, 12, 16, 242), border_color=bcol)
                hit_rect = pygame.Rect(sc[0] - 80, sc[1] - 15, 160, 30)
                self.buttons.append((hit_rect, f"SELECT_INC_{idx}"))

        # 4. Barra superior de estado sísmico + botón permanente de Reiniciar Simulacro
        top_bar = pygame.Rect(14, 12, self.width - 28, 46)
        s_top = pygame.Surface((top_bar.width, top_bar.height), pygame.SRCALPHA)
        pygame.draw.rect(s_top, (10, 15, 24, 248), s_top.get_rect(), border_radius=10)
        pygame.draw.rect(s_top, (85, 165, 235, 230), s_top.get_rect(), width=2, border_radius=10)
        surf.blit(s_top, top_bar.topleft)

        phase_txt = getattr(sim, "phase_label", "MONITOREO")
        mag_txt = f"SISMO LIMA 8.0 Mw | {phase_txt}"
        surf.blit(self.font_title.render(mag_txt, True, (250, 252, 255)), (28, 23))

        score = getattr(sim, "score", 0)
        rescued = getattr(sim, "rescued_count", 0)
        alert_count = len(sim.incidents)
        kpi_txt = f"Alertas: {alert_count}  |  Rescatados: {rescued}  |  Puntaje 911: {score}"
        kpi_surf = self.font_sub.render(kpi_txt, True, (135, 245, 190))
        surf.blit(kpi_surf, (self.width // 2 - kpi_surf.get_width() // 2 + 25, 26))

        # Botón Reiniciar Simulacro [R] siempre visible
        btn_rst = pygame.Rect(self.width - 405, 19, 132, 32)
        self._draw_crisp_button(surf, btn_rst, "Reiniciar [R]", (165, 58, 48), (255, 165, 150), font=self.font_small)
        self.buttons.append((btn_rst, "RESET"))

        btn_h = pygame.Rect(self.width - 267, 19, 114, 32)
        h_label = "Mostrar [H]" if self.panel_hidden else "Ocultar [H]"
        self._draw_crisp_button(surf, btn_h, h_label, (28, 52, 82), (110, 190, 250), font=self.font_small)
        self.buttons.append((btn_h, "TOGGLE_PANEL"))

        btn_fs = pygame.Rect(self.width - 147, 19, 122, 32)
        fs_label = "Ventana [F11]" if self.is_fullscreen else "Full Screen [F11]"
        self._draw_crisp_button(surf, btn_fs, fs_label, (28, 52, 82), (110, 190, 250), font=self.font_small)
        self.buttons.append((btn_fs, "TOGGLE_FULLSCREEN"))

        # Cronómetro oficial de duración del sismo desde la llegada de la Onda P (Naranja) a la Estación IGP
        p_elapsed = getattr(sim, "seismic_p_elapsed", 0.0)
        p_warned = getattr(sim, "p_wave_warned", False)
        timer_w = 278
        timer_rect = pygame.Rect(self.width - timer_w - 14, 66, timer_w, 46)
        tsurf = pygame.Surface((timer_rect.width, timer_rect.height), pygame.SRCALPHA)
        t_bg = (42, 16, 18, 248) if getattr(sim, "active_wave_stage", 0) == 3 else (12, 22, 36, 246)
        t_bd = (255, 90, 85) if getattr(sim, "active_wave_stage", 0) == 3 else ((255, 165, 55) if p_warned else (90, 175, 235))
        pygame.draw.rect(tsurf, t_bg, tsurf.get_rect(), border_radius=9)
        pygame.draw.rect(tsurf, t_bd, tsurf.get_rect(), width=2, border_radius=9)
        t_lbl = self.font_micro.render("DURACIÓN SISMO (DESDE ONDA P IGP):", True, (215, 232, 248))
        mins = int(p_elapsed // 60)
        secs = p_elapsed % 60.0
        state_suffix = "EN CURSO" if (p_warned and getattr(sim, "phase", "") == getattr(sim, "PHASE_QUAKE", "")) else ("FINALIZADO" if p_warned else "ESPERANDO ONDA P")
        t_val = self.font_panel_hdr.render(f"{mins:02d}:{secs:05.2f} / 01:00.00  [{state_suffix}]", True, t_bd)
        tsurf.blit(t_lbl, (12, 5))
        tsurf.blit(t_val, (12, 22))
        surf.blit(tsurf, timer_rect.topleft)

        # Banner de Orden de Evacuación a Parques Seguros cuando está activo
        if getattr(sim, "evacuation_order_active", False):
            evac_w = min(690, self.width - 420)
            evac_rect = pygame.Rect(self.width // 2 - evac_w // 2 + 165, 66, evac_w, 34)
            esurf = pygame.Surface((evac_rect.width, evac_rect.height), pygame.SRCALPHA)
            pygame.draw.rect(esurf, (18, 125, 68, 248), esurf.get_rect(), border_radius=8)
            pygame.draw.rect(esurf, (150, 255, 190), esurf.get_rect(), width=2, border_radius=8)
            etxt = self.font_sub.render("ORDEN OFICIAL: EVACUAR HACIA PARQUES SEGUROS (KENNEDY / 7 DE JUNIO / DEL AMOR / RAIMONDI)", True, (255, 255, 255))
            esurf.blit(etxt, (evac_rect.width // 2 - etxt.get_width() // 2, 8))
            surf.blit(esurf, evac_rect.topleft)

        # 5. Panel lateral de Central de Emergencias 911 — NÍTIDO Y DE ALTO CONTRASTE
        if not self.panel_hidden:
            panel_w = 376
            panel_h = 595
            panel_rect = pygame.Rect(14, 66, panel_w, panel_h)
            p_surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
            pygame.draw.rect(p_surf, (10, 15, 24, 248), p_surf.get_rect(), border_radius=10)
            pygame.draw.rect(p_surf, (85, 165, 235, 230), p_surf.get_rect(), width=2, border_radius=10)
            surf.blit(p_surf, panel_rect.topleft)

            # Cabecera nítida de la Central 911
            hdr_band = pygame.Rect(16, 68, panel_w - 4, 34)
            pygame.draw.rect(surf, (20, 38, 62, 255), hdr_band, border_top_left_radius=8, border_top_right_radius=8)
            surf.blit(self.font_panel_hdr.render("CENTRAL DE EMERGENCIAS 911", True, (135, 220, 255)), (28, 75))

            # Botón 1: Ordenar Evacuación a Parques Seguros [E]
            evac_btn = pygame.Rect(26, 110, panel_w - 24, 34)
            evac_on = getattr(sim, "evacuation_order_active", False)
            self._draw_crisp_button(
                surf,
                evac_btn,
                "EVACUACIÓN A PARQUES ACTIVA [E]" if evac_on else "ORDENAR EVACUACIÓN A PARQUES [E]",
                (26, 148, 82) if evac_on else (196, 114, 18),
                (165, 255, 200) if evac_on else (255, 210, 120),
                font=self.font_small,
            )
            self.buttons.append((evac_btn, "EVAC_PARKS"))

            # Botón 2: Alertar y Activar Vuelo de Helicópteros [V]
            heli_btn = pygame.Rect(26, 150, panel_w - 24, 34)
            heli_active = getattr(sim, "heli_alert_active", False)
            self._draw_crisp_button(
                surf,
                heli_btn,
                "HELICÓPTEROS EN VUELO (REDIRIGIR) [V]" if heli_active else "ALERTAR Y ACTIVAR HELICÓPTEROS [V]",
                (20, 124, 168) if heli_active else (198, 68, 28),
                (155, 235, 255) if heli_active else (255, 185, 145),
                font=self.font_small,
            )
            self.buttons.append((heli_btn, "ALERT_HELI"))

            y_cursor = 192
            for h in getattr(sim, "helicopters", []):
                st_col = (130, 245, 185) if h.active else (232, 240, 248)
                surf.blit(self.font_small.render(f"• {h.callsign}: {h.state}", True, st_col), (28, y_cursor))
                y_cursor += 18

            pygame.draw.line(surf, (55, 85, 125), (26, y_cursor + 3), (panel_w - 2, y_cursor + 3), 1)
            y_cursor += 10
            surf.blit(self.font_sub.render("ALERTAS ACTIVAS EN MIRAFLORES:", True, (255, 215, 115)), (26, y_cursor))
            y_cursor += 22

            unit_names = {1: "Bomberos", 2: "Ambulancia SAMU", 3: "Serenazgo / Policía"}
            if not sim.incidents:
                if sim.phase == sim.PHASE_NORMAL:
                    msg = f"Sin emergencias aún. Ruptura en {sim.pre_quake_countdown:0.1f}s..."
                elif sim.phase == sim.PHASE_QUAKE:
                    msg = "Ondas propagándose desde el mar hacia la costa..."
                else:
                    msg = "No hay alertas pendientes en este momento."
                surf.blit(self.font_small.render(msg, True, (185, 235, 200)), (28, y_cursor))
                y_cursor += 26
            else:
                for idx, inc in enumerate(sim.incidents[:4]):
                    is_sel = (inc == sim.selected_incident)
                    card = pygame.Rect(26, y_cursor, panel_w - 24, 46)
                    c_bg = (68, 36, 46, 252) if is_sel else (20, 30, 46, 248)
                    c_bd = (255, 225, 85) if is_sel else (225, 92, 85)
                    pygame.draw.rect(surf, c_bg, card, border_radius=7)
                    pygame.draw.rect(surf, c_bd, card, width=2 if is_sel else 1, border_radius=7)

                    title_line = f"#{idx+1} {inc.title} ({int(max(0, inc.timer))}s)"
                    sub_line = f"Zona: {inc.zone} | Req: {unit_names.get(inc.required_unit, '911')}"
                    if inc.assigned_unit is not None:
                        sub_line += " [EN ATENCIÓN]"
                    surf.blit(self.font_small.render(title_line, True, (255, 248, 248)), (card.x + 10, card.y + 5))
                    surf.blit(self.font_micro.render(sub_line, True, (228, 242, 255)), (card.x + 10, card.y + 24))
                    self.buttons.append((card, f"SELECT_INC_{idx}"))
                    y_cursor += 50

            y_cursor = max(y_cursor + 6, 444)
            surf.blit(self.font_small.render("Despachar unidad terrestre a alerta seleccionada:", True, (215, 228, 242)), (26, y_cursor))
            y_cursor += 20

            dispatch_btns = [
                ("[1] Bomberos (Rescate / Incendio)", 1, (188, 44, 40), (255, 165, 160)),
                ("[2] Ambulancia SAMU (Heridos)", 2, (34, 134, 92), (160, 245, 205)),
                ("[3] Serenazgo / Policía PNP (Control)", 3, (28, 96, 188), (155, 215, 255)),
            ]
            for label, utype, col, bcol in dispatch_btns:
                brect = pygame.Rect(26, y_cursor, panel_w - 24, 30)
                self._draw_crisp_button(surf, brect, label, col, bcol, font=self.font_small, align_left=True)
                self.buttons.append((brect, f"DISPATCH_{utype}"))
                y_cursor += 35

            surf.blit(self.font_micro.render("Alinear Ortofoto [I/J/K/L] + [ / ]:", True, (218, 232, 248)), (26, y_cursor + 2))
            cal_specs = [("←", "CAL_LEFT", 26), ("→", "CAL_RIGHT", 72), ("↑", "CAL_UP", 118), ("↓", "CAL_DOWN", 164)]
            for sym, act, bx in cal_specs:
                crect = pygame.Rect(bx, y_cursor + 18, 38, 24)
                self._draw_crisp_button(surf, crect, sym, (28, 46, 70), (120, 195, 255), font=self.font_small)
                self.buttons.append((crect, act))

        # 6. Registro Tiempo-Historia (Sismograma Educativo)
        self._draw_seismogram_panel(surf, sim)

        # 7. Banner inferior
        bot_h = 56
        bot_rect = pygame.Rect(14, self.height - bot_h - 10, self.width - 28, bot_h)
        b_surf = pygame.Surface((bot_rect.width, bot_rect.height), pygame.SRCALPHA)
        pygame.draw.rect(b_surf, (10, 15, 24, 248), b_surf.get_rect(), border_radius=8)
        pygame.draw.rect(b_surf, (85, 165, 235, 220), b_surf.get_rect(), width=2, border_radius=8)
        surf.blit(b_surf, bot_rect.topleft)

        controls_txt = "Cámara: [Arrastrar] Rotar | [Rueda] Zoom | [WASD] Mover | [E] Evacuar Parques | [V] Helicópteros | [R] Reiniciar | [M] Noche/Día"
        surf.blit(self.font_micro.render(controls_txt, True, (218, 232, 248)), (26, bot_rect.y + 8))

        banner = getattr(sim, "status_banner", "Listo. Presiona [ESPACIO] para iniciar simulación.")
        surf.blit(self.font_sub.render(f"> {banner}", True, (135, 245, 185)), (26, bot_rect.y + 28))

        # 8. Modal inicial o final
        if getattr(sim, "phase", None) == getattr(sim, "PHASE_INTRO", "INTRO"):
            mw, mh = 610, 235
            mrect = pygame.Rect(self.width // 2 - mw // 2, self.height // 2 - mh // 2, mw, mh)
            msurf = pygame.Surface((mw, mh), pygame.SRCALPHA)
            pygame.draw.rect(msurf, (10, 15, 24, 250), msurf.get_rect(), border_radius=14)
            pygame.draw.rect(msurf, (95, 185, 250), msurf.get_rect(), width=2, border_radius=14)
            surf.blit(msurf, mrect.topleft)

            t1 = self.font_title.render("SIMULADOR EDUCATIVO DE SISMO 8.0 Mw — MIRAFLORES", True, (255, 255, 255))
            t2 = self.font_body.render("1) Ruido Sísmico (Amarillo)  ->  2) Onda P: Vibración Leve (Naranja)  ->  3) Onda S: Fuerte (Rojo)", True, (255, 215, 110))
            t3 = self.font_body.render("Observa el sismograma tiempo-historia, evacúa hacia parques y despacha ayuda 911.", True, (215, 230, 245))
            surf.blit(t1, (mrect.centerx - t1.get_width() // 2, mrect.y + 24))
            surf.blit(t2, (mrect.centerx - t2.get_width() // 2, mrect.y + 62))
            surf.blit(t3, (mrect.centerx - t3.get_width() // 2, mrect.y + 92))

            sbtn = pygame.Rect(mrect.centerx - 140, mrect.y + 144, 280, 46)
            self._draw_crisp_button(surf, sbtn, "INICIAR SIMULACRO [ESPACIO]", (32, 148, 92), (180, 255, 215), font=self.font_title)
            self.buttons.append((sbtn, "START"))

        elif getattr(sim, "game_over", False):
            mw, mh = 480, 185
            mrect = pygame.Rect(self.width // 2 - mw // 2, self.height // 2 - mh // 2, mw, mh)
            msurf = pygame.Surface((mw, mh), pygame.SRCALPHA)
            pygame.draw.rect(msurf, (10, 15, 24, 250), msurf.get_rect(), border_radius=14)
            pygame.draw.rect(msurf, (255, 185, 85), msurf.get_rect(), width=2, border_radius=14)
            surf.blit(msurf, mrect.topleft)

            t1 = self.font_title.render("SIMULACRO FINALIZADO", True, (255, 220, 120))
            t2 = self.font_sub.render(f"Personas rescatadas: {rescued} | Puntaje Final: {score}", True, (235, 245, 255))
            surf.blit(t1, (mrect.centerx - t1.get_width() // 2, mrect.y + 28))
            surf.blit(t2, (mrect.centerx - t2.get_width() // 2, mrect.y + 68))

            rbtn = pygame.Rect(mrect.centerx - 115, mrect.y + 112, 230, 42)
            self._draw_crisp_button(surf, rbtn, "REINICIAR SIMULACRO [R]", (45, 115, 195), (165, 220, 255), font=self.font_sub)
            self.buttons.append((rbtn, "RESET"))

        return surf
