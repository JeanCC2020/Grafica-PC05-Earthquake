import numpy as np
import pygame


class EducationalHUD:
    """HUD táctico y educativo de alta legibilidad para Central 911 Miraflores."""

    BG_DARK = (8, 12, 20, 252)
    BG_DARK_RGB = (8, 12, 20)
    SHADOW_RGB = (2, 4, 8)

    def __init__(self, width: int, height: int) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.is_fullscreen = False
        self.panel_hidden = False
        self.inc_scroll = 0
        self._hud_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self._init_fonts()
        self.buttons = []

    def _init_fonts(self) -> None:
        pygame.font.init()
        font_family = "Segoe UI"
        self.font_title = pygame.font.SysFont(font_family, 20, bold=True)
        self.font_panel_hdr = pygame.font.SysFont(font_family, 17, bold=True)
        self.font_sub = pygame.font.SysFont(font_family, 15, bold=True)
        self.font_body = pygame.font.SysFont(font_family, 14, bold=True)
        self.font_small = pygame.font.SysFont(font_family, 14, bold=False)
        self.font_micro = pygame.font.SysFont(font_family, 13, bold=True)
        self.font_tag = pygame.font.SysFont(font_family, 13, bold=True)
        self.font_modal_title = pygame.font.SysFont(font_family, 24, bold=True)
        self.font_modal_sub = pygame.font.SysFont(font_family, 17, bold=True)
        self.font_modal_rule = pygame.font.SysFont(font_family, 16, bold=True)

    def resize(self, width: int, height: int) -> None:
        new_w = max(1, int(width))
        new_h = max(1, int(height))
        if new_w != self.width or new_h != self.height or self._hud_surface.get_size() != (new_w, new_h):
            self.width = new_w
            self.height = new_h
            self._hud_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

    def _draw_text(
        self,
        surf: pygame.Surface,
        font: pygame.font.Font,
        text: str,
        color: tuple,
        pos: tuple,
        shadow: bool = False,
        max_width: int = 0,
    ) -> pygame.Surface:
        render_text = text
        if max_width > 0 and font.size(render_text)[0] > max_width:
            while len(render_text) > 4 and font.size(render_text + "...")[0] > max_width:
                render_text = render_text[:-1]
            render_text = render_text.rstrip() + "..."
        if shadow:
            sh = font.render(render_text, True, self.SHADOW_RGB)
            surf.blit(sh, (pos[0] + 1, pos[1] + 1))
        ts = font.render(render_text, True, color)
        surf.blit(ts, pos)
        return ts

    def _draw_rich_segments(
        self,
        surf: pygame.Surface,
        font: pygame.font.Font,
        segments: list,
        pos: tuple,
        max_x: int = 0,
    ) -> None:
        cx, cy = pos
        for text, col in segments:
            if max_x > 0 and cx >= max_x:
                break
            sh = font.render(text, True, self.SHADOW_RGB)
            ts = font.render(text, True, col)
            surf.blit(sh, (cx + 1, cy + 1))
            surf.blit(ts, (cx, cy))
            cx += ts.get_width()

    @staticmethod
    def _draw_star_icon(surf: pygame.Surface, cx: int, cy: int, r: int, color: tuple) -> None:
        """Dibuja una estrella vectorial de 5 puntas sin depender de glifos del sistema."""
        import math
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * (math.pi / 5)
            rad = r if i % 2 == 0 else r * 0.44
            pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
        pygame.draw.polygon(surf, color, pts)

    @staticmethod
    def _draw_padlock_icon(surf: pygame.Surface, x: int, y: int, color: tuple) -> None:
        """Dibuja un candado vectorial nítido (sin depender de glifos emoji del sistema)."""
        pygame.draw.arc(surf, color, pygame.Rect(x + 2, y, 8, 8), 0.0, 3.1416, 2)
        pygame.draw.rect(surf, color, pygame.Rect(x, y + 5, 12, 8), border_radius=2)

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
        bg_color=(8, 12, 20, 252),
        border_color=(90, 175, 235),
        text_color=(248, 252, 255),
    ) -> None:
        txt_surf = self.font_tag.render(text, True, text_color)
        tw, th = txt_surf.get_size()
        pin_h = 10
        rect = pygame.Rect(ground_pt[0] - tw // 2 - 8, ground_pt[1] - th - 6 - pin_h, tw + 16, th + 6)
        if rect.right < 0 or rect.left > self.width or rect.bottom < 0 or rect.top > self.height:
            return
        pygame.draw.line(surf, border_color, (ground_pt[0], ground_pt[1]), (ground_pt[0], rect.bottom), 2)
        pygame.draw.circle(surf, border_color, ground_pt, 3)

        pill = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        pygame.draw.rect(pill, bg_color, pill.get_rect(), border_radius=5)
        pygame.draw.rect(pill, border_color, pill.get_rect(), width=1, border_radius=5)
        pill.blit(txt_surf, (8, 3))
        surf.blit(pill, rect.topleft)

    def _draw_pill_label(
        self,
        surf: pygame.Surface,
        text: str,
        pos: tuple,
        bg_color=(8, 12, 20, 252),
        border_color=(90, 175, 235),
        text_color=(248, 252, 255),
    ) -> None:
        txt_surf = self.font_tag.render(text, True, text_color)
        tw, th = txt_surf.get_size()
        px, py = pos[0] - tw // 2 - 9, pos[1] - th // 2 - 4
        rect = pygame.Rect(px, py, tw + 18, th + 8)
        if rect.right < 0 or rect.left > self.width or rect.bottom < 0 or rect.top > self.height:
            return
        pill = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        pygame.draw.rect(pill, bg_color, pill.get_rect(), border_radius=6)
        pygame.draw.rect(pill, border_color, pill.get_rect(), width=2, border_radius=6)
        pill.blit(self.font_tag.render(text, True, self.SHADOW_RGB), (10, 5))
        pill.blit(txt_surf, (9, 4))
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
        border_width: int = 2,
        right_tag: str = "",
        right_tag_color: tuple = (255, 235, 130),
        locked: bool = False,
        starred: bool = False,
    ) -> None:
        if font is None:
            font = self.font_body
        pygame.draw.rect(surf, (*fill_rgb, 252), rect, border_radius=7)
        pygame.draw.rect(surf, (*border_rgb, 255), rect, width=border_width, border_radius=7)

        ts = font.render(text, True, text_rgb)
        sh = font.render(text, True, self.SHADOW_RGB)
        if align_left:
            tx = rect.x + 11
            ty = rect.centery - ts.get_height() // 2
        else:
            tx = rect.centerx - ts.get_width() // 2
            ty = rect.centery - ts.get_height() // 2
        surf.blit(sh, (tx + 1, ty + 1))
        surf.blit(ts, (tx, ty))

        if right_tag:
            rt = self.font_micro.render(right_tag, True, right_tag_color)
            rsh = self.font_micro.render(right_tag, True, self.SHADOW_RGB)
            rx = rect.right - rt.get_width() - 10
            ry = rect.centery - rt.get_height() // 2
            if locked:
                self._draw_padlock_icon(surf, rx - 16, rect.centery - 6, right_tag_color)
            elif starred:
                self._draw_star_icon(surf, rx - 10, rect.centery, 6, right_tag_color)
            surf.blit(rsh, (rx + 1, ry + 1))
            surf.blit(rt, (rx, ry))

    def _draw_seismogram_panel(self, surf: pygame.Surface, sim) -> None:
        box_w = 454
        box_h = 170
        box_x = 14
        box_y = self.height - box_h - 68
        rect = pygame.Rect(box_x, box_y, box_w, box_h)

        bg = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        pygame.draw.rect(bg, self.BG_DARK, bg.get_rect(), border_radius=10)
        pygame.draw.rect(bg, (85, 165, 235, 235), bg.get_rect(), width=2, border_radius=10)
        surf.blit(bg, rect.topleft)

        self._draw_text(
            surf,
            self.font_sub,
            "SISMOGRAMA TIEMPO-HISTORIA (ACELERACIÓN g)",
            (242, 248, 255),
            (box_x + 12, box_y + 8),
            shadow=True,
        )

        stage = getattr(sim, "active_wave_stage", 0)
        stage_colors = {
            0: (145, 215, 180),
            1: (255, 225, 60),
            2: (255, 150, 45),
            3: (255, 75, 75),
            4: (85, 200, 255),
        }
        st_col = stage_colors.get(stage, (225, 235, 245))
        self._draw_text(
            surf,
            self.font_micro,
            getattr(sim, "active_wave_name", "CALMA"),
            st_col,
            (box_x + 12, box_y + 29),
            max_width=box_w - 24,
        )

        plot_rect = pygame.Rect(box_x + 12, box_y + 50, box_w - 24, 88)
        pygame.draw.rect(surf, (12, 18, 30, 255), plot_rect, border_radius=6)
        pygame.draw.rect(surf, (60, 95, 140, 255), plot_rect, width=1, border_radius=6)

        mid_y = plot_rect.centery
        pygame.draw.line(surf, (60, 82, 110), (plot_rect.left + 2, mid_y), (plot_rect.right - 2, mid_y), 1)
        pygame.draw.line(surf, (80, 65, 45), (plot_rect.left + 2, mid_y - 15), (plot_rect.right - 2, mid_y - 15), 1)
        pygame.draw.line(surf, (80, 65, 45), (plot_rect.left + 2, mid_y + 15), (plot_rect.right - 2, mid_y + 15), 1)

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

        leg_y = box_y + 144
        legends = [
            ("■ Ruido (Amarillo)", (255, 225, 60), box_x + 12),
            ("■ Onda P (Naranja)", (255, 150, 45), box_x + 162),
            ("■ Onda S (Rojo)", (255, 75, 75), box_x + 312),
        ]
        for ltxt, lcol, lx in legends:
            surf.blit(self.font_micro.render(ltxt, True, lcol), (lx, leg_y))

    def handle_click(self, pos: tuple, sim):
        for rect, action in self.buttons:
            if rect.collidepoint(pos):
                if hasattr(sim, "_play_audio") and action not in (
                    "ALERT_HELI",
                    "EVAC_PARKS",
                    "VERIFY_INC",
                    "DISCARD_INC",
                ) and not action.startswith("DISPATCH_"):
                    sim._play_audio("ui_click")
                if action == "START":
                    sim.start_simulation()
                    return True
                elif action == "RESET":
                    self.inc_scroll = 0
                    sim.reset(skip_intro=False)
                    return True
                elif action == "ALERT_HELI":
                    sim.trigger_alert_and_helicopters()
                    return True
                elif action == "EVAC_PARKS":
                    sim.order_evacuation_to_parks()
                    return True
                elif action == "VERIFY_INC":
                    if hasattr(sim, "verify_selected_incident"):
                        sim.verify_selected_incident()
                    return True
                elif action == "DISCARD_INC":
                    if hasattr(sim, "discard_selected_incident"):
                        sim.discard_selected_incident()
                    return True
                elif action == "SCROLL_UP":
                    self.inc_scroll = max(0, self.inc_scroll - 1)
                    return True
                elif action == "SCROLL_DOWN":
                    self.inc_scroll += 1
                    return True
                elif action == "TOGGLE_PANEL":
                    self.panel_hidden = not self.panel_hidden
                    return True
                elif action == "TOGGLE_FULLSCREEN":
                    return "TOGGLE_FULLSCREEN"
                elif action.startswith("DISPATCH_"):
                    unit_type = int(action.split("_")[1])
                    sim.dispatch_unit(unit_type)
                    return True
                elif action.startswith("SELECT_INC_"):
                    idx = int(action.split("_")[2])
                    if 0 <= idx < len(sim.incidents):
                        sim.selected_incident = sim.incidents[idx]
                        if idx < self.inc_scroll:
                            self.inc_scroll = idx
                        elif idx >= self.inc_scroll + 3:
                            self.inc_scroll = max(0, idx - 2)
                    return True
        return False

    def _draw_incident_card(self, surf: pygame.Surface, rect: pygame.Rect, idx: int, inc, is_sel: bool) -> None:
        rep = getattr(inc, "report_count", 3)
        confirmed = rep >= 3
        exposed = getattr(inc, "rumor_exposed", False)

        if is_sel:
            c_bg = (42, 16, 22, 252) if confirmed else ((46, 32, 14, 252) if rep == 2 else (24, 30, 44, 252))
            c_bd = (255, 225, 75)
        else:
            c_bg = (28, 12, 16, 252) if confirmed else (8, 12, 20, 252)
            c_bd = (235, 72, 72) if confirmed else ((235, 145, 50) if rep == 2 else (130, 145, 165))

        pygame.draw.rect(surf, c_bg, rect, border_radius=8)
        pygame.draw.rect(surf, c_bd, rect, width=2 if is_sel else 1, border_radius=8)

        # Badge grande y diferenciado según 1/3, 2/3, 3/3
        if confirmed:
            badge_txt = "3/3 TESTIGOS • ¡TIGRE CONFIRMADO!"
            badge_bg = (195, 28, 34)
            badge_bd = (255, 140, 130)
            badge_fg = (255, 255, 255)
            sub_txt = "EMERGENCIA REAL — ENVIAR AYUDA"
            sub_col = (255, 175, 165)
        elif rep == 2:
            badge_txt = "2/3 TESTIGOS • EN VERIFICACIÓN"
            badge_bg = (178, 86, 16)
            badge_bd = (255, 175, 75)
            badge_fg = (255, 248, 235)
            sub_txt = "Sin más testigos — Pulsa [X] para descartar" if exposed else "Falta 1 testigo para confirmar"
            sub_col = (255, 215, 115) if exposed else (255, 192, 120)
        else:
            badge_txt = "1/3 TESTIGO • POSIBLE RUMOR"
            badge_bg = (98, 76, 30)
            badge_bd = (220, 178, 72)
            badge_fg = (255, 242, 200)
            sub_txt = "Sin más testigos — Pulsa [X] para descartar" if exposed else "Faltan 2 testigos — NO despachar aún"
            sub_col = (255, 220, 120)

        if inc.assigned_unit is not None:
            sub_txt = "UNIDAD DESPACHADA EN CAMINO"
            sub_col = (130, 255, 175)

        badge_w = self.font_micro.size(badge_txt)[0] + 14
        badge_rect = pygame.Rect(rect.x + 8, rect.y + 4, badge_w, 20)
        pygame.draw.rect(surf, badge_bg, badge_rect, border_radius=5)
        pygame.draw.rect(surf, badge_bd, badge_rect, width=1, border_radius=5)
        self._draw_text(surf, self.font_micro, badge_txt, badge_fg, (badge_rect.x + 7, badge_rect.y + 1), shadow=True)

        timer_txt = f"{int(max(0, inc.timer))}s"
        tw = self.font_body.size(timer_txt)[0]
        timer_col = (255, 130, 120) if inc.timer <= 20 else (210, 228, 248)
        self._draw_text(surf, self.font_body, timer_txt, timer_col, (rect.right - tw - 10, rect.y + 4), shadow=True)

        title_line = f"#{idx + 1} {inc.title}"
        self._draw_text(
            surf,
            self.font_body,
            title_line,
            (250, 252, 255),
            (rect.x + 10, rect.y + 25),
            shadow=True,
            max_width=rect.width - 20,
        )
        self._draw_text(
            surf,
            self.font_small,
            sub_txt,
            sub_col,
            (rect.x + 10, rect.y + 45),
            max_width=rect.width - 20,
        )

    def _draw_central_panel(self, surf: pygame.Surface, sim) -> None:
        panel_w = 430
        panel_x = self.width - panel_w - 14
        panel_y = 110
        panel_h = max(440, self.height - panel_y - 68)
        panel_rect = pygame.Rect(panel_x, panel_y, panel_w, panel_h)

        p_surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        pygame.draw.rect(p_surf, self.BG_DARK, p_surf.get_rect(), border_radius=10)
        pygame.draw.rect(p_surf, (85, 165, 235, 235), p_surf.get_rect(), width=2, border_radius=10)
        surf.blit(p_surf, panel_rect.topleft)

        # Cabecera principal
        hdr_band = pygame.Rect(panel_x + 2, panel_y + 2, panel_w - 4, 30)
        pygame.draw.rect(surf, (18, 34, 58, 255), hdr_band, border_top_left_radius=8, border_top_right_radius=8)
        self._draw_text(
            surf,
            self.font_panel_hdr,
            "CENTRAL 911 — 3 PERSONAS HACEN UN TIGRE",
            (140, 222, 255),
            (panel_x + 12, panel_y + 5),
            shadow=True,
            max_width=panel_w - 24,
        )

        # Fila rápida: Evacuación + Helicópteros (sin botones Ortofoto I/J/K/L)
        inner_x = panel_x + 12
        inner_w = panel_w - 24  # 406px
        evac_btn = pygame.Rect(inner_x, panel_y + 36, 228, 28)
        evac_on = getattr(sim, "evacuation_order_active", False)
        self._draw_crisp_button(
            surf,
            evac_btn,
            "EVACUACIÓN ACTIVA [E]" if evac_on else "EVACUAR A PARQUES [E]",
            (22, 138, 76) if evac_on else (188, 108, 16),
            (165, 255, 200) if evac_on else (255, 212, 120),
            font=self.font_micro,
        )
        self.buttons.append((evac_btn, "EVAC_PARKS"))

        heli_btn = pygame.Rect(evac_btn.right + 8, panel_y + 36, inner_w - 236, 28)
        heli_active = getattr(sim, "heli_alert_active", False)
        is_post = getattr(sim, "phase", "") == getattr(sim, "PHASE_POST", "POST_SISMO_TSUNAMI")
        heli_lbl = "[V] REDIRIGIR HELI" if heli_active else ("[V] DESPEGAR HELI (CONF.)" if is_post else "HELIS EN BASE [V]")
        self._draw_crisp_button(
            surf,
            heli_btn,
            heli_lbl,
            (20, 120, 165) if heli_active else ((158, 64, 28) if is_post else (42, 56, 78)),
            (155, 235, 255) if heli_active else ((255, 185, 145) if is_post else (130, 165, 205)),
            font=self.font_micro,
        )
        self.buttons.append((heli_btn, "ALERT_HELI"))

        # Reservar espacio inferior fijo para PASO 2 y PASO 3 -> cero superposición
        step3_h = 130  # 18 hdr + 3*34 btns + 2*3 gaps + 4
        step2_h = 136  # 18 hdr + 74 detail + 5 + 34 btns + 5
        panel_bottom = panel_y + panel_h - 6
        step3_y = panel_bottom - step3_h
        step2_y = step3_y - step2_h - 6

        # PASO 1 — BANDEJA DE REPORTES ENTRANTES
        step1_hdr_y = panel_y + 68
        self._draw_text(
            surf,
            self.font_micro,
            "PASO 1 — BANDEJA DE REPORTES (Clic)",
            (135, 225, 255),
            (inner_x, step1_hdr_y),
            shadow=True,
            max_width=inner_w - 72,
        )

        cards_top = step1_hdr_y + 20
        avail_cards_h = max(66, step2_y - cards_top - 6)
        card_h = 66
        card_gap = 5
        max_visible = max(1, (avail_cards_h + card_gap) // (card_h + card_gap))

        total_inc = len(sim.incidents)
        max_scroll = max(0, total_inc - max_visible)
        self.inc_scroll = max(0, min(self.inc_scroll, max_scroll))

        if total_inc > max_visible:
            up_btn = pygame.Rect(panel_rect.right - 66, step1_hdr_y - 2, 26, 20)
            dn_btn = pygame.Rect(panel_rect.right - 36, step1_hdr_y - 2, 26, 20)
            self._draw_crisp_button(surf, up_btn, "▲", (26, 46, 72), (120, 195, 255), font=self.font_micro, border_width=1)
            self._draw_crisp_button(surf, dn_btn, "▼", (26, 46, 72), (120, 195, 255), font=self.font_micro, border_width=1)
            self.buttons.append((up_btn, "SCROLL_UP"))
            self.buttons.append((dn_btn, "SCROLL_DOWN"))

        if not sim.incidents:
            empty_box = pygame.Rect(inner_x, cards_top + 4, inner_w, 66)
            pygame.draw.rect(surf, (14, 22, 34, 252), empty_box, border_radius=8)
            pygame.draw.rect(surf, (75, 130, 185), empty_box, width=1, border_radius=8)
            if sim.phase == sim.PHASE_NORMAL:
                msg = f"Sin llamadas aún. Ruptura sísmica en {sim.pre_quake_countdown:0.1f}s..."
            elif sim.phase == sim.PHASE_QUAKE:
                msg = "Ondas sísmicas propagándose hacia el Malecón..."
            else:
                msg = "No hay reportes pendientes en este momento."
            self._draw_text(surf, self.font_small, msg, (185, 235, 205), (empty_box.x + 12, empty_box.y + 22), max_width=inner_w - 24)
        else:
            visible_slice = list(enumerate(sim.incidents))[self.inc_scroll : self.inc_scroll + max_visible]
            cy = cards_top
            for idx, inc in visible_slice:
                card = pygame.Rect(inner_x, cy, inner_w, card_h)
                self._draw_incident_card(surf, card, idx, inc, inc == sim.selected_incident)
                self.buttons.append((card, f"SELECT_INC_{idx}"))
                cy += card_h + card_gap

        # PASO 2 — FILTRAR REPORTE SELECCIONADO
        self._draw_text(
            surf,
            self.font_micro,
            "PASO 2 — FILTRAR REPORTE SELECCIONADO",
            (255, 222, 125),
            (inner_x, step2_y),
            shadow=True,
        )

        sel = sim.selected_incident
        detail_rect = pygame.Rect(inner_x, step2_y + 19, inner_w, 74)
        if sel is None:
            pygame.draw.rect(surf, self.BG_DARK, detail_rect, border_radius=8)
            pygame.draw.rect(surf, (75, 105, 145), detail_rect, width=1, border_radius=8)
            self._draw_text(
                surf,
                self.font_small,
                "Selecciona un reporte en el Paso 1 para inspeccionar.",
                (195, 215, 235),
                (detail_rect.x + 12, detail_rect.y + 27),
            )
        else:
            rep = getattr(sel, "report_count", 1)
            confirmed = rep >= 3
            det_bd = (245, 85, 80) if confirmed else ((255, 155, 55) if rep == 2 else (225, 180, 75))
            pygame.draw.rect(surf, (12, 18, 28, 252), detail_rect, border_radius=8)
            pygame.draw.rect(surf, det_bd, detail_rect, width=2, border_radius=8)

            self._draw_text(
                surf,
                self.font_body,
                sel.title,
                (250, 252, 255),
                (detail_rect.x + 10, detail_rect.y + 5),
                shadow=True,
                max_width=detail_rect.width - 20,
            )
            status_desc = (
                "3/3 TIGRE CONFIRMADO" if confirmed else ("2/3 EN VERIFICACIÓN" if rep == 2 else "1/3 POSIBLE RUMOR")
            )
            st_col = (255, 130, 120) if confirmed else ((255, 180, 90) if rep == 2 else (255, 222, 115))
            self._draw_text(
                surf,
                self.font_body,
                f"{sel.zone}  |  {status_desc}",
                st_col,
                (detail_rect.x + 10, detail_rect.y + 26),
                max_width=detail_rect.width - 20,
            )
            hint = getattr(sel, "context_hint", "") or "Inspeccionando llamadas de ciudadanos..."
            self._draw_text(
                surf,
                self.font_small,
                hint,
                (215, 236, 255),
                (detail_rect.x + 10, detail_rect.y + 47),
                max_width=detail_rect.width - 20,
            )

        btn_y = detail_rect.bottom + 5
        ver_btn = pygame.Rect(inner_x, btn_y, 214, 34)
        dis_btn = pygame.Rect(ver_btn.right + 8, btn_y, inner_w - 222, 34)
        self._draw_crisp_button(
            surf,
            ver_btn,
            "[C] VERIFICAR / CORROBORAR",
            (28, 92, 165),
            (130, 208, 255),
            font=self.font_micro,
        )
        self._draw_crisp_button(
            surf,
            dis_btn,
            "[X] DESCARTAR RUMOR",
            (158, 42, 46),
            (255, 150, 145),
            font=self.font_micro,
        )
        self.buttons.append((ver_btn, "VERIFY_INC"))
        self.buttons.append((dis_btn, "DISCARD_INC"))

        # PASO 3 — ENVIAR AYUDA (Solo cuando sea 3/3 TIGRE CONFIRMADO)
        is_confirmed_sel = bool(sel is not None and getattr(sel, "report_count", 0) >= 3 and getattr(sel, "is_real_emergency", False))
        if is_confirmed_sel:
            step3_hdr = "PASO 3 — ENVIAR AYUDA (3/3 Confirmado — Despacha ahora)"
            step3_col = (125, 255, 175)
        else:
            step3_hdr = "PASO 3 — ENVIAR AYUDA (Bloqueado: requiere 3/3 testigos)"
            step3_col = (180, 192, 210)
        self._draw_text(surf, self.font_micro, step3_hdr, step3_col, (inner_x, step3_y), shadow=True, max_width=inner_w)

        dispatch_btns = [
            ("[1] Bomberos (Incendio / Gas)", 1, (168, 42, 38), (245, 145, 140)),
            ("[2] Ambulancia SAMU (Derrumbe)", 2, (28, 124, 86), (140, 235, 195)),
            ("[3] Serenazgo / PNP (Malecón)", 3, (26, 88, 175), (140, 205, 255)),
        ]
        dy = step3_y + 19
        for label, utype, col, bcol in dispatch_btns:
            brect = pygame.Rect(inner_x, dy, inner_w, 34)
            if not is_confirmed_sel:
                self._draw_crisp_button(
                    surf,
                    brect,
                    label,
                    (28, 34, 44),
                    (78, 88, 105),
                    text_rgb=(140, 152, 170),
                    font=self.font_body,
                    align_left=True,
                    border_width=1,
                    right_tag="Requiere 3/3",
                    right_tag_color=(185, 195, 210),
                    locked=True,
                )
            elif sel.required_unit == utype:
                self._draw_crisp_button(
                    surf,
                    brect,
                    label,
                    (22, 132, 68),
                    (255, 218, 65),
                    text_rgb=(255, 255, 255),
                    font=self.font_body,
                    align_left=True,
                    border_width=3,
                    right_tag="IDEAL",
                    right_tag_color=(255, 232, 110),
                    starred=True,
                )
            else:
                self._draw_crisp_button(
                    surf,
                    brect,
                    label,
                    col,
                    bcol,
                    text_rgb=(238, 245, 255),
                    font=self.font_body,
                    align_left=True,
                )
            self.buttons.append((brect, f"DISPATCH_{utype}"))
            dy += 37

    def draw(self, sim, view: np.ndarray, proj: np.ndarray, cam_dist: float) -> pygame.Surface:
        if self._hud_surface.get_size() != (self.width, self.height):
            self._hud_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        surf = self._hud_surface
        surf.fill((0, 0, 0, 0))
        self.buttons = []

        # 1. Etiquetas de parques seguros y calles
        landmarks = [
            ("Parque Kennedy [ZONA SEGURA]", -0.8, 1.4, (110, 245, 165)),
            ("Parque Reducto [ZONA SEGURA]", 18.0, 14.0, (110, 245, 165)),
            ("Parque María Reiche [ZONA SEGURA]", -20.0, -16.0, (110, 245, 165)),
            ("Parque Grau / Faro [ZONA SEGURA]", -24.0, -24.0, (110, 245, 165)),
            ("Parque Clorinda Matto [ZONA SEGURA]", 32.0, -12.0, (110, 245, 165)),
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

        # 1b. Estación IGP Malecón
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
                    bg_color=self.BG_DARK,
                    border_color=b_col,
                )

        # 2. Helipuerto y Helicópteros
        helipad_c = getattr(sim, "helipad_center", None)
        helis = getattr(sim, "helicopters", [])
        if helipad_c is not None:
            pad_sc = self._project_to_screen(helipad_c + np.array([0.0, 2.2, 0.0], dtype=np.float32), view, proj)
            if pad_sc is not None:
                any_active = any(h.active for h in helis)
                pad_txt = "HELIPUERTO ESTE — BASE AÉREA" if any_active else "BASE AÉREA (HELIS EN ESPERA POST-SISMO)"
                self._draw_pill_label(
                    surf,
                    pad_txt,
                    pad_sc,
                    bg_color=self.BG_DARK,
                    border_color=(245, 200, 65) if not any_active else (95, 220, 255),
                )
        for h in helis:
            if h.active:
                hsc = self._project_to_screen(h.pos + np.array([0.0, 1.5, 0.0], dtype=np.float32), view, proj)
                if hsc is not None:
                    self._draw_pill_label(
                        surf,
                        f"{h.callsign} [{h.state}]",
                        hsc,
                        bg_color=self.BG_DARK,
                        border_color=(95, 220, 255),
                    )

        # 3. Marcadores de reportes en pantalla
        for idx, inc in enumerate(sim.incidents):
            sc = self._project_to_screen(inc.pos + np.array([0.0, 2.0, 0.0], dtype=np.float32), view, proj)
            if sc is not None:
                is_sel = (inc == sim.selected_incident)
                rep = getattr(inc, "report_count", 3)
                status_tag = "3/3 TIGRE CONFIRMADO" if rep >= 3 else f"{rep}/3 RUMOR"
                tag = f"#{idx+1} [{status_tag}] {inc.title}"
                bcol = (255, 230, 70) if is_sel else ((255, 85, 85) if rep >= 3 else (235, 165, 65))
                bgc = (44, 12, 16, 252) if rep >= 3 else self.BG_DARK
                self._draw_pill_label(surf, tag, sc, bg_color=bgc, border_color=bcol)
                hit_rect = pygame.Rect(sc[0] - 105, sc[1] - 16, 210, 32)
                self.buttons.append((hit_rect, f"SELECT_INC_{idx}"))

        # 4. Barra superior de estado sísmico + KPIs + Botones
        top_bar = pygame.Rect(14, 10, self.width - 28, 44)
        s_top = pygame.Surface((top_bar.width, top_bar.height), pygame.SRCALPHA)
        pygame.draw.rect(s_top, self.BG_DARK, s_top.get_rect(), border_radius=10)
        pygame.draw.rect(s_top, (85, 165, 235, 235), s_top.get_rect(), width=2, border_radius=10)
        surf.blit(s_top, top_bar.topleft)

        btn_fs = pygame.Rect(self.width - 162, 16, 138, 32)
        btn_h = pygame.Rect(btn_fs.x - 122, 16, 114, 32)
        btn_rst = pygame.Rect(btn_h.x - 134, 16, 126, 32)

        self._draw_crisp_button(surf, btn_rst, "Reiniciar [R]", (165, 52, 46), (255, 165, 150), font=self.font_body)
        self.buttons.append((btn_rst, "RESET"))

        h_label = "Mostrar [H]" if self.panel_hidden else "Ocultar [H]"
        self._draw_crisp_button(surf, btn_h, h_label, (24, 48, 78), (110, 190, 250), font=self.font_body)
        self.buttons.append((btn_h, "TOGGLE_PANEL"))

        fs_label = "Ventana [F11]" if self.is_fullscreen else "Full Screen [F11]"
        self._draw_crisp_button(surf, btn_fs, fs_label, (24, 48, 78), (110, 190, 250), font=self.font_body)
        self.buttons.append((btn_fs, "TOGGLE_FULLSCREEN"))

        score = getattr(sim, "score", 0)
        cred = getattr(sim, "credibility", 100)
        res_t = getattr(sim, "resolved_tigers", 0)
        tgt_t = getattr(sim, "target_tigers_to_win", 3)
        rem_t = getattr(sim, "game_time_remaining", 240.0)
        rem_m = int(rem_t // 60)
        rem_s = int(rem_t % 60)
        kpi_txt = f"Tigres 3/3: {res_t}/{tgt_t}  |  Cred: {cred}%  |  Pts: {score}  |  {rem_m:02d}:{rem_s:02d}"
        kpi_col = (135, 248, 190) if cred >= 50 else (255, 125, 115)
        kpi_w = self.font_sub.size(kpi_txt)[0]
        kpi_x = btn_rst.x - kpi_w - 18
        self._draw_text(surf, self.font_sub, kpi_txt, kpi_col, (kpi_x, 22), shadow=True)

        brand_ts = self._draw_text(surf, self.font_title, "MIRAFLORES 911", (250, 252, 255), (26, 18), shadow=True)
        phase_txt = getattr(sim, "phase_label", "MONITOREO")
        phase_x = 26 + brand_ts.get_width() + 12
        avail_phase_w = max(0, kpi_x - phase_x - 16)
        if avail_phase_w > 60:
            self._draw_text(
                surf,
                self.font_body,
                f"|  {phase_txt}",
                (170, 220, 255),
                (phase_x, 22),
                shadow=True,
                max_width=avail_phase_w,
            )

        # Cronómetro sísmico desde Onda P en Estación IGP (arriba a la derecha, sobre Central 911)
        p_elapsed = getattr(sim, "seismic_p_elapsed", 0.0)
        p_warned = getattr(sim, "p_wave_warned", False)
        timer_w = 430
        timer_rect = pygame.Rect(self.width - timer_w - 14, 58, timer_w, 46)
        tsurf = pygame.Surface((timer_rect.width, timer_rect.height), pygame.SRCALPHA)
        t_bg = (40, 12, 16, 252) if getattr(sim, "active_wave_stage", 0) == 3 else self.BG_DARK
        t_bd = (255, 90, 85) if getattr(sim, "active_wave_stage", 0) == 3 else ((255, 165, 55) if p_warned else (90, 175, 235))
        pygame.draw.rect(tsurf, t_bg, tsurf.get_rect(), border_radius=9)
        pygame.draw.rect(tsurf, t_bd, tsurf.get_rect(), width=2, border_radius=9)
        mins = int(p_elapsed // 60)
        secs = p_elapsed % 60.0
        state_suffix = "EN CURSO" if (p_warned and getattr(sim, "phase", "") == getattr(sim, "PHASE_QUAKE", "")) else ("FINALIZADO" if p_warned else "ESPERANDO")
        self._draw_text(tsurf, self.font_micro, "DURACIÓN SISMO (DESDE ONDA P IGP):", (215, 232, 248), (12, 3))
        self._draw_text(tsurf, self.font_panel_hdr, f"{mins:02d}:{secs:05.2f} / 01:00.00 [{state_suffix}]", t_bd, (12, 20), shadow=True)
        surf.blit(tsurf, timer_rect.topleft)

        # Banner de Orden de Evacuación (espacio libre izquierdo/superior)
        if getattr(sim, "evacuation_order_active", False):
            left_bound = 14
            right_bound = timer_rect.x - 14
            evac_w = min(560, max(240, right_bound - left_bound))
            evac_x = left_bound + max(0, (right_bound - left_bound - evac_w) // 2)
            evac_rect = pygame.Rect(evac_x, 58, evac_w, 36)
            esurf = pygame.Surface((evac_rect.width, evac_rect.height), pygame.SRCALPHA)
            pygame.draw.rect(esurf, (16, 118, 64, 252), esurf.get_rect(), border_radius=8)
            pygame.draw.rect(esurf, (150, 255, 190), esurf.get_rect(), width=2, border_radius=8)
            etxt_str = "EVACUACIÓN ACTIVA: POBLACIÓN HACIA PARQUES SEGUROS"
            tw_ev = self.font_sub.size(etxt_str)[0]
            self._draw_text(
                esurf,
                self.font_sub,
                etxt_str,
                (255, 255, 255),
                (max(10, (evac_rect.width - tw_ev) // 2), 8),
                shadow=True,
                max_width=evac_rect.width - 20,
            )
            surf.blit(esurf, evac_rect.topleft)

        # 5. Panel lateral derecho de Central 911
        if not self.panel_hidden:
            self._draw_central_panel(surf, sim)

        # 6. Sismograma Educativo (esquina inferior izquierda)
        self._draw_seismogram_panel(surf, sim)

        # 7. Banner inferior
        bot_h = 54
        bot_rect = pygame.Rect(14, self.height - bot_h - 8, self.width - 28, bot_h)
        b_surf = pygame.Surface((bot_rect.width, bot_rect.height), pygame.SRCALPHA)
        pygame.draw.rect(b_surf, self.BG_DARK, b_surf.get_rect(), border_radius=8)
        pygame.draw.rect(b_surf, (85, 165, 235, 230), b_surf.get_rect(), width=2, border_radius=8)
        surf.blit(b_surf, bot_rect.topleft)

        controls_txt = (
            "Controles: [C] Verificar | [X] Descartar Rumor | [1/2/3] Despachar | "
            "[E] Evacuar | [V] Helis | [M] Día/Noche | [R] Reiniciar"
        )
        self._draw_text(
            surf,
            self.font_micro,
            controls_txt,
            (215, 230, 248),
            (26, bot_rect.y + 6),
            max_width=bot_rect.width - 24,
        )

        banner = getattr(sim, "status_banner", "Listo. Presiona [ESPACIO] para iniciar.")
        self._draw_text(
            surf,
            self.font_sub,
            f"> {banner}",
            (135, 248, 188),
            (26, bot_rect.y + 27),
            shadow=True,
            max_width=bot_rect.width - 24,
        )

        # 8. Modal inicial con reglas claras y tema "Tres personas hacen un tigre"
        if getattr(sim, "phase", None) == getattr(sim, "PHASE_INTRO", "INTRO"):
            mw = min(880, self.width - 80)
            mh = min(440, self.height - 120)
            mrect = pygame.Rect(self.width // 2 - mw // 2, self.height // 2 - mh // 2, mw, mh)
            msurf = pygame.Surface((mw, mh), pygame.SRCALPHA)
            pygame.draw.rect(msurf, self.BG_DARK, msurf.get_rect(), border_radius=14)
            pygame.draw.rect(msurf, (95, 185, 250), msurf.get_rect(), width=2, border_radius=14)
            surf.blit(msurf, mrect.topleft)

            t1_str = "MIRAFLORES 911 — 'TRES PERSONAS HACEN UN TIGRE'"
            t2_str = "Proverbio: Si 3 testigos distintos reportan un hecho, se confirma como realidad."
            self._draw_text(
                surf,
                self.font_modal_title,
                t1_str,
                (255, 255, 255),
                (mrect.centerx - min(mw - 40, self.font_modal_title.size(t1_str)[0]) // 2, mrect.y + 22),
                shadow=True,
                max_width=mw - 40,
            )
            self._draw_text(
                surf,
                self.font_modal_sub,
                t2_str,
                (255, 228, 125),
                (mrect.centerx - min(mw - 48, self.font_modal_sub.size(t2_str)[0]) // 2, mrect.y + 60),
                shadow=True,
                max_width=mw - 48,
            )
            c_txt = (238, 245, 255)
            c_amber = (255, 212, 95)
            c_red = (255, 125, 115)
            c_cyan = (120, 220, 255)
            c_green = (125, 255, 175)
            rich_rules = [
                [("1. FILTRA RUMORES: ", c_amber), ("Inspecciona ", c_txt), ("[1/3 RUMOR]", c_amber), (". Pulsa ", c_txt), ("[C]", c_cyan), (" Verificar o ", c_txt), ("[X]", c_red), (" Descartar (+150 pts).", c_green)],
                [("2. DESPACHA (3/3): ", c_red), ("Solo si es ", c_txt), ("[3/3 TIGRE]", c_red), (", envía ", c_txt), ("[1/2/3]", c_cyan), (" (Bomberos, SAMU o Serenazgo).", c_txt)],
                [("3. EVACUACIÓN: ", c_green), ("Pulsa ", c_txt), ("[E]", c_green), (" para evacuar ciudadanos hacia los parques seguros de Miraflores.", c_txt)],
                [("4. VICTORIA (Máx. 4:00 min): ", c_cyan), (f"Resuelve las {tgt_t} emergencias confirmadas antes que acabe el tiempo.", c_txt)],
                [("5. DERROTA: ", c_red), ("Si despachas a rumores, descartas reales (-30% cred.) o pierdes 2 reales.", c_txt)],
            ]
            ry = mrect.y + 104
            for segs in rich_rules:
                self._draw_rich_segments(surf, self.font_modal_rule, segs, (mrect.x + 30, ry), max_x=mrect.right - 24)
                ry += 38

            sbtn = pygame.Rect(mrect.centerx - 170, mrect.bottom - 76, 340, 56)
            self._draw_crisp_button(surf, sbtn, "INICIAR SIMULACRO [ESPACIO]", (28, 146, 88), (180, 255, 215), font=self.font_title)
            self.buttons.append((sbtn, "START"))

        elif getattr(sim, "game_over", False):
            win = getattr(sim, "victory", False)
            mw = min(820, self.width - 80)
            mh = min(310, self.height - 120)
            mrect = pygame.Rect(self.width // 2 - mw // 2, self.height // 2 - mh // 2, mw, mh)
            msurf = pygame.Surface((mw, mh), pygame.SRCALPHA)
            pygame.draw.rect(msurf, (8, 22, 16, 252) if win else (28, 10, 14, 252), msurf.get_rect(), border_radius=14)
            pygame.draw.rect(msurf, (110, 250, 175) if win else (255, 105, 95), msurf.get_rect(), width=2, border_radius=14)
            surf.blit(msurf, mrect.topleft)

            end_title = getattr(sim, "end_title", "SIMULACRO FINALIZADO")
            end_reason = getattr(sim, "end_reason", "")
            stats = (
                f"Tigres 3/3 resueltos: {res_t}/{tgt_t}  |  Credibilidad 911: {cred}%  |  "
                f"Rescatados: {getattr(sim, 'rescued_count', 0)}  |  Puntaje: {score}"
            )
            self._draw_text(
                surf,
                self.font_modal_title,
                end_title,
                (135, 255, 190) if win else (255, 140, 130),
                (mrect.centerx - min(mw - 40, self.font_modal_title.size(end_title)[0]) // 2, mrect.y + 30),
                shadow=True,
                max_width=mw - 40,
            )
            self._draw_text(
                surf,
                self.font_modal_rule,
                end_reason,
                (242, 248, 255),
                (mrect.centerx - min(mw - 48, self.font_modal_rule.size(end_reason)[0]) // 2, mrect.y + 84),
                shadow=True,
                max_width=mw - 48,
            )
            self._draw_text(
                surf,
                self.font_modal_sub,
                stats,
                (255, 228, 125),
                (mrect.centerx - min(mw - 48, self.font_modal_sub.size(stats)[0]) // 2, mrect.y + 136),
                shadow=True,
                max_width=mw - 48,
            )

            rbtn = pygame.Rect(mrect.centerx - 145, mrect.bottom - 74, 290, 52)
            self._draw_crisp_button(surf, rbtn, "JUGAR DE NUEVO [R]", (38, 110, 192), (165, 220, 255), font=self.font_title)
            self.buttons.append((rbtn, "RESET"))

        return surf
