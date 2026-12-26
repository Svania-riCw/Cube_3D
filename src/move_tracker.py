#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-Time Visual Digital Twin (Cayley-Graph 1-Hop Move Inference).

Given a known full 54-sticker cube state S_t and a live webcam observation of
ANY visible face V in {U, R, F, D, L, B}, this module infers which of the 18
Singmaster moves (U/D/L/R/F/B x {1, ', 2}) the user just physically performed
by comparing the observed 9 sticker CIE Lab colors against all reachable 1-hop
neighbor states in the Rubik's Cube Cayley Graph.

Key advantage over mid-twist hand tracking:
  - Completely immune to two-hand occlusion during the twist! Even if fingers
    fully cover the cube while rotating a layer, the instant the face is shown
    briefly (~0.18s) after the twist, the exact move is inferred and synced to
    the 3D virtual cube.
"""

import time
from colordetection import color_detector
from cube_model import COLOR_NAME_ZH, COLOR_TO_FACE, FACE_ORDER, FACE_TO_COLOR, MOVE_MANUAL_ZH, apply_move
from helpers import bgr2lab, ciede2000

ALL_18_MOVES = [f + s for f in FACE_ORDER for s in ('', "'", '2')]
FACE_SLICE_OFFSET = {f: i * 9 for i, f in enumerate(FACE_ORDER)}


class LiveMoveTracker:
    """Tracks physical cube twists in real time and syncs them to the 3D virtual cube."""

    def __init__(self):
        self.active = False
        self.state = None           # Current known 54-char URFDLB state
        self.history = []           # List of detected move dicts
        self.event_seq = 0
        self.events = []

        self._cand_move = None
        self._cand_frames = 0
        self._confirm_frames = 5    # ~0.18s steady confirmation
        self._cooldown_until = 0.0
        self.flash_until = 0.0
        self.last_status_hint = '已开启实时跟转：正对任意一面拧动魔方，3D 魔方会实时同步！'

    def start(self, state54):
        if not isinstance(state54, str) or len(state54) != 54 or '?' in state54:
            return {'ok': False, 'error': '请先扫完 6 个面（或点击「重置复原态」），再开启实时跟转同步！'}
        self.state = state54
        self.active = True
        self.history = []
        self._cand_move = None
        self._cand_frames = 0
        self._cooldown_until = 0.0
        self.last_status_hint = '🪞 数字孪生已同步：对着镜头拧动魔方，停顿 0.2 秒即可看到 3D 魔方跟着转！'
        return {'ok': True}

    def sync_state(self, state54):
        """Update reference state when the user edits/resets/clicks moves in the 3D UI."""
        if not self.active:
            return
        if isinstance(state54, str) and len(state54) == 54 and '?' not in state54:
            self.state = state54
            self._cand_move = None
            self._cand_frames = 0

    def stop(self):
        self.active = False
        self._cand_move = None
        self._cand_frames = 0

    def _face_lab_cost(self, obs_labs, target_face_9, palette_labs):
        total = 0.0
        for i in range(9):
            if i == 4:
                continue  # center is fixed anchor for visible face V
            total += ciede2000(obs_labs[i], palette_labs[target_face_9[i]])
        return total

    def update(self, preview_colors, preview_raw_bgrs):
        """
        Inspect live visible face V and infer if a single Singmaster move was just
        performed from `self.state`. Returns detected move dict or None.
        """
        if not self.active or not self.state:
            return None

        now = time.time()
        if now < self._cooldown_until:
            return None

        visible_face = COLOR_TO_FACE.get(preview_colors[4])
        if not visible_face:
            self._cand_move = None
            self._cand_frames = 0
            return None

        offset = FACE_SLICE_OFFSET[visible_face]
        cur_face_9 = self.state[offset:offset + 9]
        obs_face_9 = ''.join(COLOR_TO_FACE.get(c, '?') for c in preview_colors)

        # Build Lab vectors for live observation & 6 calibrated reference colors
        obs_labs = [bgr2lab(bgr) for bgr in preview_raw_bgrs]
        palette_labs = {
            f: bgr2lab(color_detector.cube_color_palette[FACE_TO_COLOR[f]])
            for f in FACE_ORDER
        }

        cur_matches = sum(1 for i in range(9) if obs_face_9[i] == cur_face_9[i])
        cur_cost = self._face_lab_cost(obs_labs, cur_face_9, palette_labs)

        # If current visible face still cleanly matches unchanged state S_t, no move happened
        if cur_matches == 9:
            self._cand_move = None
            self._cand_frames = 0
            self.last_status_hint = f'🪞 已同步【{COLOR_NAME_ZH[visible_face]}面】(9/9) — 随时转动魔方，3D 将实时跟随'
            return None

        # Evaluate all 18 1-hop neighbor states in the Rubik's Cayley Graph
        scored = []
        for mv in ALL_18_MOVES:
            nxt_state = apply_move(self.state, mv)
            nxt_face_9 = nxt_state[offset:offset + 9]
            if nxt_face_9 == cur_face_9:
                continue  # move doesn't affect visible face V

            changed_idx = [i for i in range(9) if nxt_face_9[i] != cur_face_9[i]]
            matches = sum(1 for i in range(9) if obs_face_9[i] == nxt_face_9[i])
            changed_hits = sum(1 for i in changed_idx if obs_face_9[i] == nxt_face_9[i])
            cost = self._face_lab_cost(obs_labs, nxt_face_9, palette_labs)
            scored.append((cost, -matches, -changed_hits, mv, nxt_state, matches, changed_hits, len(changed_idx)))

        if not scored:
            return None

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        best = scored[0]
        second = scored[1] if len(scored) > 1 else None

        best_cost, _, _, best_mv, best_state, best_matches, best_ch_hits, best_ch_tot = best

        # Adaptive threshold depending on how many stickers on V actually change
        if best_ch_tot == 1:
            significantly_better_than_cur = (
                best_matches == 9
                and best_ch_hits == 1
                and best_cost < cur_cost - 12.0
            )
        else:
            min_gain = 1 if best_ch_tot == 2 else 2
            significantly_better_than_cur = (
                best_matches >= 7
                and best_matches >= cur_matches + min_gain
                and best_cost < cur_cost - 18.0
                and best_ch_hits >= max(2, int((best_ch_tot * 2 + 2) // 3))
            )

        unambiguous = True
        if second is not None:
            sec_cost, _, _, _sec_mv, _sec_state, sec_matches, _, _ = second
            # Either strictly more discrete matches OR meaningfully lower Lab distance
            if not (best_matches > sec_matches or (sec_cost - best_cost) >= 14.0):
                unambiguous = False

        if significantly_better_than_cur and unambiguous:
            if self._cand_move == best_mv:
                self._cand_frames += 1
            else:
                self._cand_move = best_mv
                self._cand_frames = 1

            self.last_status_hint = (
                f'🔄 识别到转动 {best_mv}（{MOVE_MANUAL_ZH.get(best_mv, "")}）'
                f'· 确认中 {self._cand_frames}/{self._confirm_frames}'
            )

            if self._cand_frames >= self._confirm_frames:
                self.state = best_state
                self._cand_move = None
                self._cand_frames = 0
                self._cooldown_until = now + 0.35
                self.flash_until = now + 0.45

                self.event_seq += 1
                ev = {
                    'seq': self.event_seq,
                    'move': best_mv,
                    'zh': MOVE_MANUAL_ZH.get(best_mv, best_mv),
                    'visible_face': visible_face,
                    'matches': best_matches,
                    'state': best_state,
                }
                self.history.append(ev)
                self.events.append(ev)
                if len(self.events) > 30:
                    self.events.pop(0)
                if len(self.history) > 80:
                    self.history.pop(0)

                self.last_status_hint = f'✅ 已同步动作 {best_mv}（{ev["zh"]}）！可继续转动下一手'
                return ev
        else:
            self._cand_move = None
            self._cand_frames = 0
            if cur_matches >= 7:
                self.last_status_hint = f'🪞 已同步【{COLOR_NAME_ZH[visible_face]}面】({cur_matches}/9) — 拧动任意层后展示正面即可跟随'
            else:
                self.last_status_hint = f'👀 正在观察【{COLOR_NAME_ZH[visible_face]}面】，请保持魔方端正（白面朝上）以识别转动'

        return None

    def get_status(self):
        return {
            'live_track_active': self.active,
            'live_track_hint': self.last_status_hint,
            'live_track_event_seq': self.event_seq,
            'live_track_events': list(self.events[-10:]),
            'live_track_history': [h['move'] for h in self.history[-20:]],
            'live_track_progress': round(min(1.0, self._cand_frames / float(self._confirm_frames)), 2),
        }
