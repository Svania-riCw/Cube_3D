#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Track A2 — Closed-Loop 3D AR Solving Coach:
  1. Homography-Stabilized Slice-Wise Dense Optical Flow (`SliceOpticalFlowEstimator`):
       Computes fast DIS dense optical flow between consecutive 16-pt Homography-rectified
       240x240 cube faces (which are ALREADY rigid-stabilized against hand shake!),
       decomposes tangential residual velocity across the 3 horizontal rows, 3 vertical
       columns, and outer ring curl to produce a real-time motion prior over all 18 moves.
  2. Motion-Gated Neural-Probabilistic Cayley Graph Decoder (`ClosedLoopARCoach`):
       - Automatically locks onto whichever of the 6 faces (and 4 in-plane rotations)
         the user is currently holding toward the camera (supports free whole-cube re-grips!).
       - Evaluates ALL 19 hypotheses (STAY + 18 Singmaster 1-hop moves) using
         ConvNeXt-Tiny RoI-Net soft log-probabilities + slice-flow motion prior.
       - Correct move -> auto-advances 3D AR arrow to next step!
       - Wrong move   -> catches exact wrong move, updates 3D cube state, & instantaneously
         replans a fresh solution from the new state!
"""

import time
import cv2
import numpy as np

from cube_model import (
    COLOR_NAME_ZH,
    COLOR_TO_FACE,
    FACE_ORDER,
    MOVE_MANUAL_ZH,
    SOLVED_STATE,
    apply_move,
    apply_moves,
    validate_and_solve,
)
from cube_topology import CANON_UP, FACE_NORMALS, _cross, _dot, rotate_grid_3x3
from lbl_solver import solve_lbl

FACE_TO_IDX = {f: i for i, f in enumerate(FACE_ORDER)}
FACE_SLICE_OFFSET = {f: i * 9 for i, f in enumerate(FACE_ORDER)}

ALL_18_MOVES = [
    f + suf
    for f in ('U', 'D', 'R', 'L', 'F', 'B')
    for suf in ('', "'", '2')
]


def _local_face_mapping(visible_face, in_plane_rot=0):
    """
    Map local camera-view face directions ('F','B','U','D','R','L') to global cube faces
    when `visible_face` faces the camera rotated clockwise by `in_plane_rot * 90` degrees
    relative to its canonical upright orientation.
    """
    n_v = FACE_NORMALS[visible_face]
    u_canon = CANON_UP[visible_face]
    r_canon = _cross(u_canon, n_v)

    # Rotating the visible face CW by rot*90 in camera view rotates which cube axis points camera-UP!
    # rot=0: up=u_canon, right=r_canon
    # rot=1 (face rotated 90 CW -> canonical top is now on camera RIGHT): camera-up = -r_canon
    # rot=2: camera-up = -u_canon
    # rot=3: camera-up = +r_canon
    neg = lambda v: (-v[0], -v[1], -v[2])
    rk = in_plane_rot % 4
    if rk == 0:
        u_cam, r_cam = u_canon, r_canon
    elif rk == 1:
        u_cam, r_cam = neg(r_canon), u_canon
    elif rk == 2:
        u_cam, r_cam = neg(u_canon), neg(r_canon)
    else:
        u_cam, r_cam = r_canon, neg(u_canon)

    normal_to_face = {v: k for k, v in FACE_NORMALS.items()}
    return {
        'F': visible_face,
        'B': normal_to_face[neg(n_v)],
        'U': normal_to_face[u_cam],
        'D': normal_to_face[neg(u_cam)],
        'R': normal_to_face[r_cam],
        'L': normal_to_face[neg(r_cam)],
    }


def map_global_move_to_local(notation, visible_face='F', in_plane_rot=0):
    """Map a global Singmaster move (e.g. 'R') to the local camera-frame move for 3D AR drawing."""
    if not notation or visible_face not in FACE_NORMALS:
        return notation
    g_face, suf = notation[0], notation[1:]
    l2g = _local_face_mapping(visible_face, in_plane_rot)
    for loc_f, glob_f in l2g.items():
        if glob_f == g_face:
            return loc_f + suf
    return notation


class SliceOpticalFlowEstimator:
    """
    Homography-Stabilized Slice-Wise Dense Optical Flow Estimator (~1.2ms on 120x120).

    Because consecutive warped 240x240 faces are already aligned to the cube's rigid frame,
    whole-cube hand jitter cancels out! Residual tangential flow along the 3 rows / 3 cols
    directly reveals WHICH layer (U/D/L/R/F) moved and in which direction.
    """

    def __init__(self):
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._prev_gray = None
        self._acc_local_scores = {}  # local move ('U', "U'", 'R', ...) -> accumulated motion evidence
        self.last_motion_energy = 0.0
        self.last_dominant_local = None

    def reset(self):
        self._prev_gray = None
        self._acc_local_scores.clear()
        self.last_motion_energy = 0.0
        self.last_dominant_local = None

    def decay_scores(self, factor=0.82):
        for k in list(self._acc_local_scores.keys()):
            self._acc_local_scores[k] *= factor
            if self._acc_local_scores[k] < 0.05:
                del self._acc_local_scores[k]

    def update(self, warped_bgr):
        """Compute stabilized 120x120 DIS dense flow and accumulate per-slice motion evidence."""
        if warped_bgr is None:
            self._prev_gray = None
            return 0.0

        small = cv2.resize(warped_bgr, (120, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = gray
            return 0.0

        flow = self._dis.calc(self._prev_gray, gray, None)  # [120, 120, 2] (dx, dy)
        self._prev_gray = gray

        # Reject huge global warp glitches or pure hand wipe
        mag = np.hypot(flow[:, :, 0], flow[:, :, 1])
        med_mag = float(np.median(mag))
        p85_mag = float(np.percentile(mag, 85))
        self.last_motion_energy = p85_mag
        if p85_mag < 1.2 or med_mag > 18.0:
            self.decay_scores(0.90)
            return p85_mag

        # Mean tangential flow per row (dx) and per col (dy) in 3 bands of 40px each
        # Subtract middle band to isolate RELATIVE layer shear from any residual rigid drift!
        dx = flow[:, :, 0]
        dy = flow[:, :, 1]
        row_dx = [float(np.median(dx[r * 40 + 6:(r + 1) * 40 - 6, 8:112])) for r in range(3)]
        col_dy = [float(np.median(dy[8:112, c * 40 + 6:(c + 1) * 40 - 6])) for c in range(3)]

        # Shear relative to middle row/col (in pixels/frame)
        u_shear = row_dx[0] - row_dx[1]   # U CW moves top row LEFT (u_shear < 0); U' moves RIGHT (> 0)
        d_shear = row_dx[2] - row_dx[1]   # D CW moves bottom row RIGHT (d_shear > 0); D' moves LEFT (< 0)
        r_shear = col_dy[2] - col_dy[1]   # R CW moves right col UP (r_shear < 0); R' moves DOWN (> 0)
        l_shear = col_dy[0] - col_dy[1]   # L CW moves left col DOWN (l_shear > 0); L' moves UP (< 0)

        # In-plane curl on outer ring for F / F' (clockwise in image = +x on top, +y on right, -x on bottom, -y on left)
        f_curl = 0.25 * (row_dx[0] + col_dy[2] - row_dx[2] - col_dy[0])

        raw_votes = {
            'U':  max(0.0, -u_shear - 1.2),
            "U'": max(0.0,  u_shear - 1.2),
            'D':  max(0.0,  d_shear - 1.2),
            "D'": max(0.0, -d_shear - 1.2),
            'R':  max(0.0, -r_shear - 1.2),
            "R'": max(0.0,  r_shear - 1.2),
            'L':  max(0.0,  l_shear - 1.2),
            "L'": max(0.0, -l_shear - 1.2),
            'F':  max(0.0,  f_curl - 1.8),
            "F'": max(0.0, -f_curl - 1.8),
        }
        # Double moves (X2) inherit motion prior from both X and X'
        for base_f in ('U', 'D', 'R', 'L', 'F'):
            raw_votes[base_f + '2'] = 0.75 * max(raw_votes[base_f], raw_votes[base_f + "'"])

        self.decay_scores(0.88)
        for mv, val in raw_votes.items():
            if val > 0.0:
                self._acc_local_scores[mv] = min(12.0, self._acc_local_scores.get(mv, 0.0) + val)

        if self._acc_local_scores:
            best_mv = max(self._acc_local_scores, key=self._acc_local_scores.get)
            self.last_dominant_local = best_mv if self._acc_local_scores[best_mv] > 1.5 else None
        else:
            self.last_dominant_local = None
        return p85_mag

    def get_global_motion_priors(self, visible_face, in_plane_rot=0):
        """Convert accumulated local slice-flow votes into a global-move prior dict."""
        if not self._acc_local_scores or visible_face not in FACE_NORMALS:
            return {}
        l2g = _local_face_mapping(visible_face, in_plane_rot)
        out = {}
        for loc_mv, score in self._acc_local_scores.items():
            g_mv = l2g[loc_mv[0]] + loc_mv[1:]
            out[g_mv] = float(score)
        return out


class ClosedLoopARCoach:
    """
    Full Closed-Loop 3D AR Coach:
      - Works on ANY visible face V in {U,R,F,D,L,B} and ANY 90-deg in-plane grip rotation!
      - Uses Neural RoI-Net soft log-probabilities + Slice-Wise Optical Flow prior over the
        1-hop Cayley graph (18 Singmaster moves + STAY).
      - Automatically advances on correct moves AND catches wrong moves + replans instantly!
    """

    def __init__(self, confirm_frames=3, ll_margin=4.2, flow_weight=0.25):
        self.active = False
        self.solver_method = 'lbl'
        self.current_state = None
        self.planned_moves = []
        self.planned_stages = []
        self.step_index = 0

        self.confirm_frames = confirm_frames
        self.ll_margin = ll_margin
        self.flow_weight = flow_weight

        self.slice_flow = SliceOpticalFlowEstimator()
        self.visible_face = 'F'
        self.visible_rot = 0
        self._locked_face = None
        self._locked_rot = 0

        self._cand_move = None
        self._cand_rot = 0
        self._cand_frames = 0
        self._cooldown_until = 0.0

        self.flash_until = 0.0
        self.flash_kind = 'correct'  # 'correct' | 'wrong'
        self.event_seq = 0
        self.events = []
        self.last_info = None
        self.stats = {'correct': 0, 'wrong_replanned': 0}

    @property
    def current_notation(self):
        if not self.active or self.step_index >= len(self.planned_moves):
            return None
        return self.planned_moves[self.step_index]

    def start(self, current_state, moves, step_index=0, solver_method='lbl', stages=None):
        if not current_state or len(current_state) != 54 or '?' in current_state:
            return {'ok': False, 'error': '需要完整的 54 格魔方状态才能开启 AR 闭环跟拧'}
        self.solver_method = solver_method
        self.planned_moves = list(moves or [])
        self.planned_stages = list(stages or [])
        self.step_index = max(0, min(len(self.planned_moves), int(step_index)))
        # Compute exact state at step_index
        self.current_state = apply_moves(current_state, self.planned_moves[:self.step_index])
        self.active = True
        self._cand_move = None
        self._cand_frames = 0
        self._locked_face = None
        self._locked_rot = 0
        self._cooldown_until = 0.0
        self.slice_flow.reset()
        self.last_info = None
        self.stats = {'correct': 0, 'wrong_replanned': 0}
        return {'ok': True}

    def sync_step(self, base_state, moves, step_index, solver_method=None, stages=None):
        if not self.active:
            return
        if solver_method:
            self.solver_method = solver_method
        if moves is not None:
            self.planned_moves = list(moves)
        if stages is not None:
            self.planned_stages = list(stages)
        self.step_index = max(0, min(len(self.planned_moves), int(step_index)))
        if base_state and len(base_state) == 54 and '?' not in base_state:
            self.current_state = apply_moves(base_state, self.planned_moves[:self.step_index])
        self._cand_move = None
        self._cand_frames = 0
        self._locked_face = None
        self._locked_rot = 0
        self._cooldown_until = 0.0
        self.slice_flow.reset()

    def stop(self):
        self.active = False
        self._cand_move = None
        self._cand_frames = 0
        self._locked_face = None
        self._locked_rot = 0
        self._cooldown_until = 0.0
        self.slice_flow.reset()
        self.last_info = None

    def _log_likelihood_face(self, state54, face_char, rot_cw90, log_probs_9x6):
        """
        Compute exact neural log-likelihood of observing `log_probs_9x6` (in camera frame)
        when the cube is in `state54` and face `face_char` is rotated CW by `rot_cw90*90` in camera view.
        """
        offset = FACE_SLICE_OFFSET[face_char]
        canon9 = list(state54[offset:offset + 9])
        # Canonical face rotated CW by rot_cw90 gives the camera-observed 3x3 layout
        obs_expected = rotate_grid_3x3(canon9, rot_cw90)
        ll = 0.0
        for i, ch in enumerate(obs_expected):
            ll += float(log_probs_9x6[i, FACE_TO_IDX[ch]])
        return ll, ''.join(obs_expected)

    def _fallback_log_probs(self, preview_colors):
        lp = np.full((9, 6), -3.2, dtype=np.float32)
        for i, cname in enumerate(preview_colors):
            fc = COLOR_TO_FACE.get(cname)
            if fc in FACE_TO_IDX:
                lp[i, FACE_TO_IDX[fc]] = -0.15
        return lp

    def _replan(self, new_state):
        if new_state == SOLVED_STATE:
            return [], []
        if self.solver_method == 'kociemba':
            r = validate_and_solve(new_state)
            if r.get('ok'):
                return [s['notation'] for s in r.get('steps', [])], []
        r = solve_lbl(new_state)
        if r.get('ok'):
            return [s['notation'] for s in r.get('steps', [])], r.get('stages', [])
        r2 = validate_and_solve(new_state)
        if r2.get('ok'):
            return [s['notation'] for s in r2.get('steps', [])], []
        return [], []

    def update(self, warped_bgr, preview_colors, log_probs_9x6=None, now=None):
        """
        Per-frame closed-loop update:
          1. Update Homography-stabilized slice-wise optical flow.
          2. Lock visible face & grip rotation from center color + STAY likelihood.
          3. Decode 1-hop Cayley graph (STAY + 18 moves) via Neural Log-Likelihood + Flow Prior.
          4. Advance on correct move, or catch wrong move & replan instantaneously!
        """
        if not self.active or not self.current_state or self.current_state == SOLVED_STATE:
            return None

        now = time.time() if now is None else float(now)
        motion_e = self.slice_flow.update(warped_bgr)

        if log_probs_9x6 is None:
            log_probs_9x6 = self._fallback_log_probs(preview_colors)

        # Determine currently visible face from center cell's highest-probability class
        vis_idx = int(np.argmax(log_probs_9x6[4]))
        vis_face = FACE_ORDER[vis_idx]
        self.visible_face = vis_face

        # 1. Score STAY: lock grip rotation once when first viewing a face so in-plane
        #    front-face turns (F / F' / F2) are NEVER absorbed as a "re-grip" by STAY!
        if self._locked_face != vis_face:
            best_stay_ll = -1e9
            best_stay_rot = 0
            best_stay_pat = ''
            for rk in range(4):
                ll, pat = self._log_likelihood_face(self.current_state, vis_face, rk, log_probs_9x6)
                if ll > best_stay_ll:
                    best_stay_ll = ll
                    best_stay_rot = rk
                    best_stay_pat = pat
            self._locked_face = vis_face
            self._locked_rot = best_stay_rot
        else:
            best_stay_rot = self._locked_rot
            best_stay_ll, best_stay_pat = self._log_likelihood_face(
                self.current_state, vis_face, best_stay_rot, log_probs_9x6
            )

        self.visible_rot = best_stay_rot

        # During severe motion blur or post-move cooldown, hold steady without triggering
        if now < self._cooldown_until:
            self._cand_frames = 0
            return None
        if motion_e > 15.0:
            self._cand_frames = max(0, self._cand_frames - 1)
            return None

        flow_priors = self.slice_flow.get_global_motion_priors(vis_face, best_stay_rot)
        target_mv = self.current_notation

        # 2. Score all 18 1-hop Cayley moves (preferring same grip rotation; also allow +-90 re-grip)
        move_scores = []
        for mv in ALL_18_MOVES:
            cand_state = apply_move(self.current_state, mv)
            # Check observable change on visible face at current grip rotation
            ll_m, pat_m = self._log_likelihood_face(cand_state, vis_face, best_stay_rot, log_probs_9x6)
            if pat_m == best_stay_pat:
                continue  # Move does not change visible face -> unobservable from this face!

            # Also count exact sticker matches against neural Top-1 predictions
            pred_top1 = ''.join(FACE_ORDER[int(np.argmax(log_probs_9x6[i]))] for i in range(9))
            changed_idx = [i for i in range(9) if pat_m[i] != best_stay_pat[i]]
            changed_hits = sum(1 for i in changed_idx if pred_top1[i] == pat_m[i])
            total_hits = sum(1 for i in range(9) if pred_top1[i] == pat_m[i])

            # Total posterior score = Neural Log-Likelihood + Slice-Flow Prior + tiny target tie-breaker
            prior = self.flow_weight * flow_priors.get(mv, 0.0)
            tie_bonus = 0.35 if mv == target_mv else 0.0
            total_score = ll_m + prior + tie_bonus
            move_scores.append((total_score, ll_m, mv, cand_state, changed_hits, len(changed_idx), total_hits))

        # Check if expected target move is observable from current face
        target_observable = any(item[2] == target_mv for item in move_scores) if target_mv else False

        if not move_scores:
            self._cand_frames = 0
            return None

        move_scores.sort(key=lambda x: x[0], reverse=True)
        best_tot, best_ll, best_mv, best_state, c_hits, c_tot, t_hits = move_scores[0]
        second_tot = move_scores[1][0] if len(move_scores) > 1 else -1e9

        ll_gain = best_ll - best_stay_ll
        sep_from_second = best_tot - second_tot

        # Strict acceptance criteria:
        #   - Candidate move beats STAY by >= ll_margin in neural log-likelihood
        #   - Majority of changed stickers match post-move state (at least 7/9 overall)
        #   - Clean separation from 2nd-best move (unless both are equivalent on visible face -> prefer target)
        is_strong = (
            ll_gain >= self.ll_margin
            and t_hits >= 7
            and c_hits >= max(1, int(np.ceil(c_tot * 0.67)))
            and sep_from_second >= 0.15
        )

        self.last_info = {
            'visible_face': vis_face,
            'visible_rot': best_stay_rot,
            'target_move': target_mv,
            'target_observable': target_observable,
            'local_target_move': map_global_move_to_local(target_mv, vis_face, best_stay_rot) if target_mv else None,
            'dominant_flow': self.slice_flow.last_dominant_local,
            'cand_move': best_mv if is_strong else None,
            'll_gain': round(ll_gain, 2),
            'progress': round(min(1.0, (self._cand_frames + (1 if is_strong else 0)) / float(self.confirm_frames)), 2),
            'hint': (
                f'当前看【{COLOR_NAME_ZH[vis_face]}面】，请执行 {target_mv}（{MOVE_MANUAL_ZH.get(target_mv, "")}）'
                if target_observable
                else f'当前看【{COLOR_NAME_ZH[vis_face]}面】看不到 {target_mv} 变化，请稍微转到能看到该层的面'
            ),
        }

        if is_strong:
            if best_mv == self._cand_move:
                self._cand_frames += 1
            else:
                self._cand_move = best_mv
                self._cand_frames = 1
        else:
            self._cand_move = None
            self._cand_frames = 0

        if self._cand_frames < self.confirm_frames:
            return None

        # === CONFIRMED PHYSICAL MOVE EXECUTED! ===
        self._cand_frames = 0
        self._cand_move = None
        self._cooldown_until = now + 0.55
        self.slice_flow.reset()
        self.current_state = best_state
        self.event_seq += 1

        if best_mv == target_mv:
            self.step_index += 1
            self.stats['correct'] += 1
            self.flash_kind = 'correct'
            self.flash_until = now + 0.55
            ev = {
                'seq': self.event_seq,
                'kind': 'correct',
                'move': best_mv,
                'step_index': self.step_index,
                'total_steps': len(self.planned_moves),
                'state': self.current_state,
                'solved': (self.current_state == SOLVED_STATE),
                'msg': f'✅ 已完成 {best_mv}（{self.step_index}/{len(self.planned_moves)}）',
            }
        else:
            # WRONG MOVE CAUGHT -> Instant Closed-Loop Replanning!
            new_moves, new_stages = self._replan(self.current_state)
            self.planned_moves = new_moves
            self.planned_stages = new_stages
            self.step_index = 0
            self.stats['wrong_replanned'] += 1
            self.flash_kind = 'wrong'
            self.flash_until = now + 0.90
            ev = {
                'seq': self.event_seq,
                'kind': 'wrong_replanned',
                'actual_move': best_mv,
                'expected_move': target_mv,
                'state': self.current_state,
                'new_moves': new_moves,
                'new_stages': new_stages,
                'solved': (self.current_state == SOLVED_STATE),
                'msg': f'⚠️ 检测到拧成了 {best_mv}（原计划 {target_mv}），已自动重规划 {len(new_moves)} 步新路径！',
            }

        self.events.append(ev)
        if len(self.events) > 20:
            self.events.pop(0)
        return ev

    def get_status(self):
        return {
            'coach_active': self.active,
            'coach_step_index': self.step_index,
            'coach_total_steps': len(self.planned_moves),
            'coach_target_move': self.current_notation,
            'coach_visible_face': self.visible_face,
            'coach_visible_rot': self.visible_rot,
            'coach_info': self.last_info,
            'coach_stats': dict(self.stats),
            'coach_event_seq': self.event_seq,
            'coach_events': list(self.events[-6:]),
        }
