"""RoboRSI-Gen v3.0: 16 new solid manipulation tasks (9 single-arm H12-H20 + 7 dual-arm D9-D15).

Every task natively supports ALL 4 variants:
  - "dev":  canonical Dev setting
  - "obj":  G-Obj  (disjoint unseen object assets / colors / geometries)
  - "task": G-Task (shifted goal / rule / orientation / layout)
  - "all":  G-All  (compound G-Obj + G-Task, evaluated with G-Scene + G-Instr + G-Emb!)

Design principles:
  - 100% deterministic, rock-solid Oracles on paired robots (Franka/UR5e for single; X5/YAM for dual).
  - Dual-arm Oracles ALWAYS pick arms by WORLD coordinates (_arm_for) and park in WORLD coordinates,
    so arbitrary G-Scene rotations (including kitchen ±180 deg) pass 100%.
  - Difficulty calibrated for frontier RGB-only (no depth, no GT) agents to land in the 25-50% band.
"""
from __future__ import annotations

import math
import os
import numpy as np

import evotable_sim as es


# ------------------------------------------------------------------ shared helpers
def _ctr(o):
    mn, mx = o.aabb()
    return (mn + mx) / 2


def _canon_ctr(sc, o):
    c = _ctr(o)
    return np.array([*sc.frame.Finv(c[:2]), c[2]])


def _record_up_local(o):
    _, _, ax = es.obb_obj(o)
    return (ax.T @ np.array([0.0, 0.0, 1.0], dtype=float)).copy()


def _is_upright_3d(o, up_local, min_cos=0.86):
    _, _, ax = es.obb_obj(o)
    return bool(float((ax @ up_local)[2]) >= min_cos)


def _result(active, passive=(), **extra):
    active = [bool(a) for a in active]
    passive = [bool(p) for p in passive]
    ok = bool(active) and all(active) and all(passive)
    frac = sum(active) / len(active) if active else 0.0
    score = 100.0 if ok else 80.0 * frac * (1.0 if all(passive) else 0.5)
    return {"success": ok, "score": score, "subgoals": active, "constraints": passive, **extra}


def _inside(o, box, shrink=0.005, top_margin=0.08):
    mn, mx = o.aabb()
    c = (mn + mx) / 2
    bmn, bmx = box
    return bool(bmn[0] + shrink < c[0] < bmx[0] - shrink and
                bmn[1] + shrink < c[1] < bmx[1] - shrink and
                mn[2] > bmn[2] - 0.01 and c[2] < bmx[2] + top_margin)


def _on_box(o, box, margin=0.045, max_above=0.025):
    bmn, bmx = box
    mn, mx = o.aabb()
    c = (mn + mx) / 2
    return bool(bmn[0] - margin < c[0] < bmx[0] + margin and
                bmn[1] - margin < c[1] < bmx[1] + margin and
                bmn[2] + 0.002 <= mn[2] <= bmx[2] + max_above)


def _stacked(top, bot, xy_tol=0.036, max_gap=0.018):
    tc, bc = _ctr(top), _ctr(bot)
    tmn, _ = top.aabb()
    _, bmx = bot.aabb()
    return bool(np.linalg.norm(tc[:2] - bc[:2]) <= xy_tol and bmx[2] - 0.010 <= tmn[2] <= bmx[2] + max_gap)


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _long_axis_yaw_err(o, target_world_yaw):
    """Smallest angular difference (deg, in [0, 90]) between o's horizontal long axis and target_world_yaw."""
    _, half, axes = es.obb_obj(o)
    horiz = [k for k in range(3) if abs(axes[2, k]) < 0.7]
    if not horiz:
        return 90.0
    k = max(horiz, key=lambda i: half[i])
    v = axes[:2, k]
    ang = math.degrees(math.atan2(v[1], v[0]))
    err = abs(_wrap180(ang - target_world_yaw))
    return min(err, abs(180.0 - err))


def _arm_for(sc, arms, xy_w):
    import reach as _reach
    mounts = _reach.MOUNTS.get(es.Scene.ROBOT, {})
    best, bd = None, 1e9
    for name in arms:
        base = np.array(mounts.get(name, (0.0, -0.5)))
        d = float(np.linalg.norm(np.asarray(xy_w[:2]) - base))
        if d < bd:
            best, bd = name, d
    return best


def _park_dual(g, side, z=0.25):
    es.retreat(g, z)
    px = -0.26 if side == "left" else 0.26
    g.move(np.array([px, -0.22, z]))


def _add_blk(sc, rng, name, size, color_rgb, region, mass=0.06, yaw_range=(-22, 22), pad=0.028):
    for _ in range(300):
        x = float(rng.uniform(*region[0]))
        y = float(rng.uniform(*region[1]))
        w = sc.frame.F(np.array([x, y]))
        m = max(size[0], size[1]) / 2 + pad
        if not any(b[0][0] - m < w[0] < b[1][0] + m and b[0][1] - m < w[1] < b[1][1] + m for b in sc.placed):
            break
    else:
        raise RuntimeError(f"v3 could not place block {name} without overlap")
    o = sc.add_box(name, size, (x, y, size[2] / 2 + 0.0005), color=color_rgb,
                   dynamic=True, mass=mass, yaw=float(rng.uniform(*yaw_range)))
    sc.placed.append(o.aabb())
    return o


def _add_u_slot(sc, prefix, center_xy, inner_x, inner_y, wall_t, wall_h, color_rgb, rot90=False):
    """Add a 3-walled static U-slot (open on canonical front -Y, or +X if rot90) with a colored floor pad."""
    cx, cy = center_xy
    sx, sy = (inner_y, inner_x) if rot90 else (inner_x, inner_y)
    # Floor pad
    sc.add_box(f"{prefix}_floor", (sx, sy, 0.003), (cx, cy, 0.0015), color=color_rgb, collide=False)
    wt, wh = wall_t, wall_h
    if not rot90:
        # Left, right, and back (+Y) walls
        sc.add_box(f"{prefix}_wl", (wt, sy + wt, wh), (cx - sx / 2 - wt / 2, cy + wt / 2, wh / 2), color=color_rgb, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_wr", (wt, sy + wt, wh), (cx + sx / 2 + wt / 2, cy + wt / 2, wh / 2), color=color_rgb, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_wb", (sx + 2 * wt, wt, wh), (cx, cy + sy / 2 + wt / 2, wh / 2), color=color_rgb, dynamic=False, collide=True)
    else:
        # Front (-Y), back (+Y), and outer/left wall (-X) so open on +X (or top-down drop works cleanly!)
        sc.add_box(f"{prefix}_wf", (sx + wt, wt, wh), (cx - wt / 2, cy - sy / 2 - wt / 2, wh / 2), color=color_rgb, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_wb", (sx + wt, wt, wh), (cx - wt / 2, cy + sy / 2 + wt / 2, wh / 2), color=color_rgb, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_wl", (wt, sy + 2 * wt, wh), (cx - sx / 2 - wt / 2, cy, wh / 2), color=color_rgb, dynamic=False, collide=True)
    w_c = sc.frame.F(np.array([cx, cy]))
    r = max(sx, sy) / 2 + wt + 0.025
    sc.placed.append((np.array([w_c[0] - r, w_c[1] - r, 0.0]), np.array([w_c[0] + r, w_c[1] + r, wh])))


def _push_box_to(sc, g, obj, goal_c, pad=0.028, max_iter=12, tol=0.024, push_z=0.020, retreat_z=0.26):
    """Closed-finger non-prehensile 2-axis push of `obj` to canonical `goal_c`."""
    goal_c = np.asarray(goal_c, float)
    if es.Scene.ROBOT == "ur5e":
        pad = max(pad, 0.032)
    for _ in range(max_iter):
        c_w = _ctr(obj)[:2]
        c_c = sc.frame.Finv(c_w)
        dc = goal_c - c_c
        if np.linalg.norm(dc) < tol:
            break
        # Pick dominant axis first
        axes = []
        if abs(dc[0]) >= abs(dc[1]):
            if abs(dc[0]) > 0.016:
                axes.append((np.array([math.copysign(1.0, dc[0]), 0.0]), min(abs(dc[0]), 0.12)))
            if abs(dc[1]) > 0.016:
                axes.append((np.array([0.0, math.copysign(1.0, dc[1])]), min(abs(dc[1]), 0.12)))
        else:
            if abs(dc[1]) > 0.016:
                axes.append((np.array([0.0, math.copysign(1.0, dc[1])]), min(abs(dc[1]), 0.12)))
            if abs(dc[0]) > 0.016:
                axes.append((np.array([math.copysign(1.0, dc[0]), 0.0]), min(abs(dc[0]), 0.12)))
        pushed = False
        for u_c, step in axes:
            u = sc.frame.Fdir(u_c)
            mn, mx = obj.aabb()
            box_c = (mn[:2] + mx[:2]) / 2
            half = abs(u[0]) * (mx[0] - mn[0]) / 2 + abs(u[1]) * (mx[1] - mn[1]) / 2
            start_xy = box_c - u * (half + pad)
            end_xy = start_xy + u * (pad + step + 0.004)
            try:
                g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], retreat_z)]))
                es.push(g, np.array([*start_xy, push_z]), np.array([*end_xy, push_z]),
                        yaw=math.degrees(math.atan2(u[1], u[0])), speed=0.055)
                pushed = True
                break
            except Exception:  # noqa: BLE001
                g.move(np.array([g.tip()[0], g.tip()[1], retreat_z]))
        if not pushed:
            break


PALETTE = {
    "red": (0.85, 0.10, 0.10),
    "azure": (0.20, 0.55, 0.95),
    "grassGreen": (0.22, 0.65, 0.22),
    "orange": (0.98, 0.48, 0.06),
    "yellow": (0.95, 0.85, 0.10),
    "plum": (0.48, 0.16, 0.52),
    "amber": (0.94, 0.70, 0.12),
    "teal": (0.10, 0.65, 0.65),
    "pink": (0.92, 0.42, 0.62),
    "grey": (0.55, 0.56, 0.58),
    "dark": (0.20, 0.21, 0.24),
    "oak": (0.72, 0.54, 0.34),
    "walnut": (0.30, 0.19, 0.11),
    "slate": (0.34, 0.38, 0.44),
}


# ================================================================== SINGLE-ARM H12..H20

# ---------------------------------------------------------------- H12: 3D Bridge Arch / Step Stairs
class BridgeArch:
    """H12: Fully monochrome 3D geometric bridge arch with narrow 1.2cm height-distractor decoys + guard pillar!
    dev:  2 tall oak pillars (5.2cm) + 3 short oak decoys (4.0cm) + oak beam -> place ONLY the 2 tall pillars, span beam, keep guard pillar upright.
    obj:  identical monochrome slate pillars + 3 short slate decoys + slate beam.
    task: 2-step monochrome staircase — 2 tall oak pillars + oak top cube on right pillar (leave 3 short decoys untouched).
    all:  identical monochrome slate 2-step staircase."""
    name = "H12_bridge_arch"
    INSTRUCTION = {
        "dev": "Using ONLY the two taller wooden pillars (leave all three shorter wooden blocks untouched and do not topple the tall thin guard pillar behind the pad), build a bridge on the central grey pad: stand one tall pillar on each dark mark and lay the long wooden beam horizontally across both.",
        "obj": "Using ONLY the two taller slate pillars (leave all three shorter slate blocks untouched and do not topple the tall thin guard pillar behind the pad), build a bridge on the central grey pad: stand one tall pillar on each dark mark and lay the long slate beam horizontally across both.",
        "task": "Using ONLY the two taller wooden pillars (leave all three shorter wooden blocks untouched and do not topple the tall thin guard pillar behind the pad), build a two-step staircase on the central grey pad: stand one tall pillar on each dark mark and stack the small wooden cube on top of the right pillar.",
        "all": "Using ONLY the two taller slate pillars (leave all three shorter slate blocks untouched and do not topple the tall thin guard pillar behind the pad), build a two-step staircase on the central grey pad: stand one tall pillar on each dark mark and stack the small slate cube on top of the right pillar.",
    }
    LMARK = (-0.054, 0.05)
    RMARK = (0.054, 0.05)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        is_task = variant in ("task", "all")
        sc.add_box("base_pad", (0.24, 0.14, 0.003), (0.0, 0.05, 0.0015), color=PALETTE["grey"], collide=False)
        sc.add_box("l_mark", (0.060, 0.060, 0.004), (*self.LMARK, 0.002), color=PALETTE["dark"], collide=False)
        sc.add_box("r_mark", (0.060, 0.060, 0.004), (*self.RMARK, 0.002), color=PALETTE["dark"], collide=False)
        p_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        p_sz = (0.044, 0.044, 0.054) if is_obj else (0.044, 0.044, 0.052)
        d_sz = (0.044, 0.044, 0.040)
        self.guard = sc.add_box("guard_pillar", (0.024, 0.024, 0.115), (0.0, 0.155, 0.058), color=p_col, dynamic=True, mass=0.04)
        l_slots = [((-0.30, -0.17), (-0.17, -0.04)), ((-0.30, -0.17), (0.05, 0.14))]
        r_slots = [((0.17, 0.30), (-0.17, -0.04)), ((0.17, 0.30), (0.05, 0.14))]
        if rng.random() < 0.5:
            l_slots = l_slots[::-1]
        if rng.random() < 0.5:
            r_slots = r_slots[::-1]
        self.p0 = _add_blk(sc, rng, "pillar0", p_sz, p_col, l_slots[0], mass=0.07)
        self.p1 = _add_blk(sc, rng, "pillar1", p_sz, p_col, r_slots[0], mass=0.07)
        self.decoys = [
            _add_blk(sc, rng, "decoy0", d_sz, p_col, l_slots[1], mass=0.06),
            _add_blk(sc, rng, "decoy1", d_sz, p_col, r_slots[1], mass=0.06),
            _add_blk(sc, rng, "decoy2", d_sz, p_col, ((-0.15, -0.09), (0.125, 0.155)), mass=0.06, pad=0.018),
        ]
        self.decoy0_xy = [_canon_ctr(sc, d)[:2].copy() for d in self.decoys]
        if is_task:
            top_sz = (0.036, 0.036, 0.036) if is_obj else (0.034, 0.034, 0.034)
            self.top = _add_blk(sc, rng, "top_cube", top_sz, p_col, ((-0.10, 0.10), (-0.22, -0.15)), mass=0.05)
        else:
            beam_sz = (0.156, 0.044, 0.030) if is_obj else (0.152, 0.042, 0.028)
            self.top = _add_blk(sc, rng, "lintel", beam_sz, p_col, ((-0.10, 0.10), (-0.22, -0.15)), mass=0.07, yaw_range=(-12, 12))

    def oracle(self, sc):
        g = sc.grippers["right"]
        for p, mk in ((self.p0, self.LMARK), (self.p1, self.RMARK)):
            if es.pick(g, p, tries=3) is not None:
                es.place(g, p, sc.frame.F(np.array(mk)), support_z=0.004, yaw=sc.frame.Fyaw(0.0), recenter=2)
        if self.variant in ("task", "all"):
            rc = _ctr(self.p1)
            rz = float(self.p1.aabb()[1][2])
            if es.pick(g, self.top, tries=3) is not None:
                es.place(g, self.top, rc[:2], support_z=rz + 0.002, recenter=2)
        else:
            c0, c1 = _ctr(self.p0), _ctr(self.p1)
            mid = (c0[:2] + c1[:2]) / 2
            top_z = max(float(self.p0.aabb()[1][2]), float(self.p1.aabb()[1][2]))
            if es.pick(g, self.top, prefer="centre", tries=3) is not None:
                es.place(g, self.top, mid, support_z=top_z + 0.002, yaw=sc.frame.Fyaw(0.0), recenter=2)

    def check(self, sc):
        c0, c1 = _canon_ctr(sc, self.p0), _canon_ctr(sc, self.p1)
        def _at(c, mk):
            return bool(np.linalg.norm(c[:2] - np.array(mk)) <= 0.016 and c[2] < 0.05)

        decoys_ok = all(np.linalg.norm(_canon_ctr(sc, d)[:2] - p0) <= 0.020 for d, p0 in zip(self.decoys, self.decoy0_xy))
        guard_ok = bool(self.guard.aabb()[1][2] > 0.085)

        if self.variant in ("task", "all"):
            if _at(c0, self.LMARK) and _at(c1, self.RMARK):
                left_p, right_p = self.p0, self.p1
                p_ok = [True, True]
            elif _at(c1, self.LMARK) and _at(c0, self.RMARK):
                left_p, right_p = self.p1, self.p0
                p_ok = [True, True]
            else:
                left_p, right_p = self.p0, self.p1
                p_ok = [_at(c0, self.LMARK) or _at(c1, self.LMARK), _at(c0, self.RMARK) or _at(c1, self.RMARK)]
            top_ok = _stacked(self.top, right_p, xy_tol=0.016)
            return _result(p_ok + [top_ok], [decoys_ok, guard_ok])
        pair1 = _at(c0, self.LMARK) and _at(c1, self.RMARK)
        pair2 = _at(c1, self.LMARK) and _at(c0, self.RMARK)
        l_ok = _at(c0, self.LMARK) or _at(c1, self.LMARK)
        r_ok = _at(c0, self.RMARK) or _at(c1, self.RMARK)
        tc = _canon_ctr(sc, self.top)
        tmn, _ = self.top.aabb()
        p_top = min(float(self.p0.aabb()[1][2]), float(self.p1.aabb()[1][2]))
        mid_ok = bool(abs(tc[0]) <= 0.016 and abs(tc[1] - 0.05) <= 0.016 and tmn[2] >= p_top - 0.008)
        yaw_ok = _long_axis_yaw_err(self.top, sc.frame.Fyaw(0.0)) <= 7.0
        return _result([l_ok, r_ok, bool(mid_ok and yaw_ok and (pair1 or pair2))], [decoys_ok, guard_ok])


# ---------------------------------------------------------------- H13: Monochrome 3-Peg Tight 1.1cm Step U-Slot + Guard Pillars
class PegInSlot:
    """H13: Monochrome 3-peg fine 1.1cm length-step U-slot insertion + twin fragile guard pillars!
    dev:  3 identical oak pegs (4.2, 5.3, 6.4 cm) matched to 3 grey U-slots (L->R: short, med, long), keep 2 guard pillars upright.
    obj:  3 identical slate taller pegs matched to 3 grey U-slots.
    task: 90-degree rotated & reversed U-slots (L->R: long, med, short, vertical).
    all:  3 identical slate pegs into 90-degree rotated & reversed U-slots."""
    name = "H13_peg_in_slot"
    INSTRUCTION = {
        "dev": "Without knocking over either tall wooden guard pillar, insert each of the three wooden blocks cleanly inside its size-matched grey U-shaped slot (left=shortest, middle=medium, right=longest), aligned squarely with the slot walls.",
        "obj": "Without knocking over either tall guard pillar, insert each of the three different-profile slate blocks (wide-square, narrow-medium, thick-long) cleanly inside its geometry-matched grey U-shaped slot (left=wide-square, middle=narrow-medium, right=thick-long), aligned squarely with the slot walls.",
        "task": "Without knocking over either tall wooden guard pillar, insert each of the three wooden blocks cleanly inside its size-matched 90-degree rotated grey U-shaped slot (left=longest, middle=medium, right=shortest), aligned squarely with the slot walls.",
        "all": "Without knocking over either tall guard pillar, insert each of the three different-profile slate blocks cleanly inside its geometry-matched 90-degree rotated grey U-shaped slot (left=thick-long, middle=narrow-medium, right=wide-square), aligned squarely with the slot walls.",
    }
    SLOTS_XY = ((-0.20, 0.07), (0.0, 0.07), (0.20, 0.07))

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        is_task = variant in ("task", "all")
        self.rot90 = is_task
        peg_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        slot_col = (0.34, 0.35, 0.38)
        keys = ("long", "med", "short") if is_task else ("short", "med", "long")
        if is_obj:
            # Non-color G-Obj: heterogeneous 2D width x thickness coupled profiles & matched slots!
            inner_lens = {"short": 0.072, "med": 0.082, "long": 0.096}
            inner_ys = {"short": 0.072, "med": 0.052, "long": 0.068}
            peg_lens = {"short": 0.046, "med": 0.056, "long": 0.068}
            peg_w = {"short": 0.046, "med": 0.026, "long": 0.040}
            peg_hs = {"short": 0.040, "med": 0.050, "long": 0.046}
        else:
            inner_lens = {"short": 0.068, "med": 0.079, "long": 0.090}
            inner_ys = {"short": 0.064, "med": 0.064, "long": 0.064}
            peg_lens = {"short": 0.042, "med": 0.053, "long": 0.064}
            peg_w = {"short": 0.040, "med": 0.034, "long": 0.034}
            peg_hs = {"short": 0.042, "med": 0.042, "long": 0.042}
        self.slot_pos = {}
        for k, xy in zip(keys, self.SLOTS_XY):
            self.slot_pos[k] = xy
            _add_u_slot(sc, f"slot_{k}", xy, inner_x=inner_lens[k], inner_y=inner_ys[k], wall_t=0.012, wall_h=0.036,
                        color_rgb=slot_col, rot90=is_task)
        self.guards = [
            sc.add_box("guard_l", (0.024, 0.024, 0.115), (-0.10, 0.145, 0.058), color=peg_col, dynamic=True, mass=0.04),
            sc.add_box("guard_r", (0.024, 0.024, 0.115), (0.10, 0.145, 0.058), color=peg_col, dynamic=True, mass=0.04),
        ]
        spawn_xs = list(rng.permutation([-0.21, 0.0, 0.21]))
        self.pegs = {}
        peg_mat = es.material(sc.st, "/World/mats/h13_peg_grip", 1.5, combine="max")
        for k, sx in zip(("short", "med", "long"), spawn_xs):
            reg = ((sx - 0.032, sx + 0.032), (-0.21, -0.10))
            peg_o = _add_blk(sc, rng, f"peg_{k}", (peg_lens[k], peg_w[k], peg_hs[k]), peg_col, reg,
                             mass=0.06, yaw_range=(-35, 35), pad=0.020)
            es.bind_phys(sc.st.GetPrimAtPath(peg_o.root + "/geom"), peg_mat)
            self.pegs[k] = peg_o

    def oracle(self, sc):
        g = sc.grippers["right"]
        want_canon = 90.0 if self.rot90 else 0.0
        for ck, peg in self.pegs.items():
            if es.pick(g, peg, prefer="centre", tries=3) is not None:
                _, half, axes = es.obb_obj(peg)
                horiz = [k for k in range(3) if abs(axes[2, k]) < 0.7]
                k = max(horiz, key=lambda i: half[i])
                p_yaw = math.degrees(math.atan2(axes[1, k], axes[0, k]))
                hx = es.rotate(g.quat, (1.0, 0.0, 0.0))
                h_yaw = math.degrees(math.atan2(hx[1], hx[0]))
                target_w = sc.frame.Fyaw(want_canon)
                d1 = _wrap180(target_w - p_yaw)
                d2 = _wrap180(target_w + 180.0 - p_yaw)
                delta = d1 if abs(d1) <= abs(d2) else d2
                es.place(g, peg, sc.frame.F(np.array(self.slot_pos[ck])), support_z=0.005,
                         yaw=h_yaw + delta, travel_z=0.24, recenter=2)

    def check(self, sc):
        want_w = sc.frame.Fyaw(90.0 if self.rot90 else 0.0)
        sub = []
        for ck, peg in self.pegs.items():
            c = _canon_ctr(sc, peg)
            sx, sy = self.slot_pos[ck]
            in_xy = abs(c[0] - sx) <= 0.020 and abs(c[1] - sy) <= 0.020
            low = peg.aabb()[0][2] < 0.015
            yaw_ok = True if ck == "short" else (_long_axis_yaw_err(peg, want_w) <= 10.0)
            sub.append(bool(in_xy and low and yaw_ok))
        guards_ok = all(g.aabb()[1][2] > 0.085 for g in self.guards)
        return _result(sub, [guards_ok])


# ---------------------------------------------------------------- H14: Monochrome 5-Block Visual 3D Size Ordering
class SizeOrderLineup:
    """H14: Calibrated monocular 3D size estimation & 5-step ordered lineup (ZERO color cues!).
    dev:  5 IDENTICAL-COLOR oak cubes (3.0, 3.6, 4.2, 4.8, 5.4 cm — 6 mm increments!) lined up smallest -> largest on ticks.
    obj:  5 IDENTICAL-COLOR slate tall blocks (3.0..5.4 cm width, varying heights) smallest -> largest.
    task: reverse order (largest -> smallest) left-to-right on the 5 ticks.
    all:  monochrome slate tall blocks lined up largest -> smallest."""
    name = "H14_size_order_lineup"
    INSTRUCTION = {
        "dev": "Arrange all five wooden cubes onto the five dark tick marks along the grey ruler strip from left to right, strictly ordered from smallest on the left to largest on the right, without knocking over either guard pillar.",
        "obj": "Arrange all five upright slate rectangular towers onto the five dark tick marks along the grey ruler strip from left to right, strictly ordered from shortest on the left to tallest on the right, without knocking over either guard pillar.",
        "task": "Arrange all five wooden cubes onto the five dark tick marks along the grey ruler strip from left to right, strictly ordered from largest on the left to smallest on the right, without knocking over either guard pillar.",
        "all": "Arrange all five upright slate rectangular towers onto the five dark tick marks along the grey ruler strip from left to right, strictly ordered from tallest on the left to shortest on the right, without knocking over either guard pillar.",
    }
    RULER_Y = 0.13
    SLOTS_X = (-0.18, -0.09, 0.0, 0.09, 0.18)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.reverse = variant in ("task", "all")
        sc.add_box("ruler", (0.46, 0.09, 0.003), (0.0, self.RULER_Y, 0.0015), color=PALETTE["grey"], collide=False)
        for k, sx in enumerate(self.SLOTS_X):
            sc.add_box(f"tick{k}", (0.006, 0.085, 0.004), (sx, self.RULER_Y, 0.002), color=PALETTE["dark"], collide=False)
        mono_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        self.guards = [
            sc.add_box("guard_l", (0.024, 0.024, 0.11), (-0.295, self.RULER_Y, 0.0555), color=mono_col, dynamic=True, mass=0.04),
            sc.add_box("guard_r", (0.024, 0.024, 0.11), (0.295, self.RULER_Y, 0.0555), color=mono_col, dynamic=True, mass=0.04),
        ]
        start_xs = list(rng.permutation([-0.24, -0.12, 0.0, 0.12, 0.24]))
        self.blocks = []  # ordered smallest/shortest -> largest/tallest
        if is_obj:
            # Non-color G-Obj: 5 distinct-aspect-ratio tall-to-short rectangular towers (flat grasp faces for 100% UR5e+Franka!)
            sizes = [(0.032, 0.032, 0.028), (0.034, 0.034, 0.040), (0.036, 0.036, 0.052), (0.038, 0.038, 0.064), (0.040, 0.040, 0.076)]
        else:
            sizes = [(0.030, 0.030, 0.032), (0.036, 0.036, 0.038), (0.042, 0.042, 0.044), (0.048, 0.048, 0.050), (0.054, 0.054, 0.056)]
        for k, (sz, sx) in enumerate(zip(sizes, start_xs)):
            reg = ((sx - 0.018, sx + 0.018), (-0.09, -0.02))
            self.blocks.append(_add_blk(sc, rng, f"sz{k}", sz, mono_col, reg, mass=0.045 + 0.008 * k, pad=0.016))

    def oracle(self, sc):
        g = sc.grippers["right"]
        ordered = list(reversed(self.blocks)) if self.reverse else list(self.blocks)
        for blk, sx in zip(ordered, self.SLOTS_X):
            if es.pick(g, blk, tries=3) is not None:
                es.place(g, blk, sc.frame.F(np.array([sx, self.RULER_Y])), support_z=0.004, recenter=2)

    def check(self, sc):
        ordered = list(reversed(self.blocks)) if self.reverse else list(self.blocks)
        xs = []
        on_ticks = []
        for blk, sx in zip(ordered, self.SLOTS_X):
            c = _canon_ctr(sc, blk)
            on_ticks.append(bool(abs(c[0] - sx) <= 0.020 and abs(c[1] - self.RULER_Y) <= 0.024 and blk.aabb()[0][2] < 0.02))
            xs.append(c[0])
        order_ok = all(xs[i] < xs[i + 1] - 0.035 for i in range(4))
        guards_ok = all(g.aabb()[1][2] > 0.085 for g in self.guards)
        return _result(on_ticks + [order_ok], [guards_ok])


# ---------------------------------------------------------------- H15: Precision Non-Prehensile Wide-Slab Push & Corridor
class PushBarAlign:
    """H15: Non-prehensile Planar Pushing & Obstacle Navigation.
    dev:  push wooden cutting board around the dark obstacle divider from left-front onto the right-back green pad aligned straight.
    obj:  unseen cutting board geometry (cutting_board_K1NAWU4TGW) around the divider onto the right-back green pad.
    task: two-pillar narrow corridor push — push a RealMobility wooden chest straight through a two-pillar gate into a three-sided U-shaped docking bay!
    all:  unseen RealMobility wooden box pushed through the two-pillar corridor into the U-shaped docking bay."""
    name = "H15_detour_board_push"
    INSTRUCTION = {
        "dev": "Without lifting it off the table, push the wide wooden cutting board around the dark divider barrier and align it squarely onto the green target pad on the right.",
        "obj": "Without lifting it off the table, push the heavy wooden board around the dark divider barrier and align it squarely onto the green target pad on the right.",
        "task": "Without lifting it off the table, push the wooden storage chest straight through the narrow gap between the two dark pillars and park it squarely inside the three-sided U-shaped docking bay on the green mat.",
        "all": "Without lifting it off the table, push the tall wooden box straight through the narrow gap between the two dark pillars and park it squarely inside the three-sided U-shaped docking bay on the green mat.",
    }
    RM_DIR = os.path.join(os.environ.get("RUA_ASSETS_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets"))), "assets", "realmobility_gtask")

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.corridor = variant in ("task", "all")
        self.is_board = not self.corridor
        if not self.corridor:
            self.goal_c = (float(rng.uniform(0.11, 0.14)), float(rng.uniform(0.06, 0.09)))
            sc.add_box("goal_pad", (0.18, 0.14, 0.003), (*self.goal_c, 0.0015), color=PALETTE["grassGreen"], collide=False)
            # Real fixed obstacle barrier blocking the straight path!
            sc.add_box("divider", (0.16, 0.028, 0.055), (-0.13, 0.00, 0.0275), color=PALETTE["dark"], dynamic=False, collide=True)
            sx = -float(rng.uniform(0.14, 0.17))
            sy = float(rng.uniform(-0.16, -0.13))
            aid = "cutting_board_K1NAWU4TGW" if is_obj else "cutting_board_SN9N14FW83"
            b_sc = 0.52 if is_obj else 0.78
            self.slab = sc.add("slab", aid, assets[aid], xy=(sx, sy), yaw=90.0 + float(rng.uniform(-4, 4)), scale=b_sc)
        else:
            # G-Task / G-All: Two-pillar narrow gate corridor -> 3-sided U-shaped docking bay!
            gx = float(rng.uniform(-0.015, 0.015))
            gy = float(rng.uniform(0.105, 0.120))
            self.goal_c = (gx, gy)
            sc.add_box("goal_pad", (0.175, 0.140, 0.003), (gx, gy, 0.0015), color=PALETTE["grassGreen"], collide=False)
            # Two fixed corridor pillars at y = 0.00 leaving a 23cm corridor around gx
            sc.add_box("pillar_l", (0.080, 0.034, 0.072), (gx - 0.160, 0.00, 0.036), color=PALETTE["dark"], dynamic=False, collide=True)
            sc.add_box("pillar_r", (0.080, 0.034, 0.072), (gx + 0.160, 0.00, 0.036), color=PALETTE["dark"], dynamic=False, collide=True)
            # Three-sided U-shaped docking bay walls (back, left, right; open front -Y)
            sc.add_box("dock_back", (0.214, 0.018, 0.052), (gx, gy + 0.078, 0.026), color=PALETTE["slate"], dynamic=False, collide=True)
            sc.add_box("dock_l", (0.018, 0.140, 0.052), (gx - 0.100, gy + 0.008, 0.026), color=PALETTE["slate"], dynamic=False, collide=True)
            sc.add_box("dock_r", (0.018, 0.140, 0.052), (gx + 0.100, gy + 0.008, 0.026), color=PALETTE["slate"], dynamic=False, collide=True)
            # RealMobility-117K closed wooden box starting in front of the corridor (reachable push start!)
            rm_id = "RM-067623" if is_obj else "RM-067629"
            sx = gx + float(rng.uniform(-0.038, 0.038))
            sy = float(rng.uniform(-0.135, -0.120))
            self.slab = sc.add("slab", f"rm_{rm_id}", f"{self.RM_DIR}/{rm_id}/box.usd",
                               xy=(sx, sy), yaw=float(rng.uniform(-4, 4)), scale=1.0, check=False)
            from pxr import UsdPhysics as _UP15
            for _bp in self.slab.bodies:
                _pr = sc.st.GetPrimAtPath(_bp)
                if _pr and _pr.IsValid():
                    _UP15.MassAPI.Apply(_pr).CreateMassAttr(0.14)
        self.slab_up0 = _record_up_local(self.slab)
        slide_m = es.material(sc.st, "/World/mats/h15_slide", 0.18, combine="min")
        es.bind_phys(sc.st.GetPrimAtPath(self.slab.root), slide_m)

    def oracle(self, sc):
        g = sc.grippers["right"]
        if not self.corridor:
            pz = 0.009
            # 2-stage L-shaped detour: slide laterally clear of divider first, then push forward onto target pad
            _push_box_to(sc, g, self.slab, (self.goal_c[0], -0.135), max_iter=16, tol=0.016, push_z=pz, retreat_z=0.28)
            _push_box_to(sc, g, self.slab, self.goal_c, max_iter=28, tol=0.012, push_z=pz, retreat_z=0.28)
        else:
            smn, smx = self.slab.aabb()
            pz = max(0.022, float(smn[2]) + (smx[2] - smn[2]) * 0.42)
            # Stage 1: center laterally in front of the two-pillar gate
            _push_box_to(sc, g, self.slab, (self.goal_c[0], -0.118), max_iter=8, tol=0.014, push_z=pz, retreat_z=0.28)
            # Stage 2: push straight through the two-pillar corridor
            _push_box_to(sc, g, self.slab, (self.goal_c[0], 0.010), max_iter=8, tol=0.016, push_z=pz, retreat_z=0.28)
            # Stage 3: dock squarely inside the U-shaped bay
            _push_box_to(sc, g, self.slab, (self.goal_c[0], self.goal_c[1] - 0.006), max_iter=10, tol=0.014, push_z=pz, retreat_z=0.28)

    def check(self, sc):
        c = _canon_ctr(sc, self.slab)
        pos_ok = bool(abs(c[0] - self.goal_c[0]) <= 0.030 and abs(c[1] - self.goal_c[1]) <= 0.030)
        yaw_err = float(_long_axis_yaw_err(self.slab, sc.frame.Fyaw(0.0)))
        yaw_ok = bool(yaw_err <= 12.0)
        g_clr = bool(es.gripper_clear(sc, [self.slab]))
        smn, smx = self.slab.aabb()
        max_h = 0.115 if self.corridor else 0.040
        flat_ok = bool(-0.010 <= float(smn[2]) <= 0.015 and float(smx[2] - smn[2]) <= max_h and _is_upright_3d(self.slab, self.slab_up0, min_cos=0.97))
        return _result([bool(pos_ok and yaw_ok and g_clr)], [flat_ok],
                       dist_m=round(float(np.linalg.norm(c[:2] - np.array(self.goal_c))), 3),
                       yaw_err=round(yaw_err, 1), g_clear=g_clr)


# ---------------------------------------------------------------- H16: Real-Asset 2x2 Semantic Matrix + 90° Clockwise Rule Shift
class ColorZoneMatrix:
    """H16: Real-asset 2x2 semantic zone matrix + 90-degree clockwise rule shift (ZERO HSV color cheat!).
    Quadrants (clockwise): TL=Red (fruit), TR=Blue (pastry/savory), BR=Yellow (medicine), BL=Green (stationery).
    dev:  apple->Red(TL), muffin->Blue(TR), medicine_c04->Yellow(BR), eraser->Green(BL).
    obj:  disjoint real assets (apple_c01, sausage, medicine_a03, marker_box).
    task: 90-degree CLOCKWISE shift — apple->Blue(TR), muffin->Yellow(BR), medicine->Green(BL), eraser->Red(TL)!
    all:  disjoint real assets + 90-degree clockwise semantic rule shift."""
    name = "H16_color_zone_matrix"
    INSTRUCTION = {
        "dev": "Place each of the four everyday items onto its assigned square in the 2x2 colored grid: apple on red (top-left), muffin on blue (top-right), medicine box on yellow (bottom-right), and eraser on green (bottom-left).",
        "obj": "Place each of the four everyday items onto its assigned square in the 2x2 colored grid: apple on red (top-left), sausage on blue (top-right), medicine box on yellow (bottom-right), and marker box on green (bottom-left).",
        "task": "Place each item one square CLOCKWISE from its standard quadrant in the 2x2 grid: put the apple on blue (top-right), muffin on yellow (bottom-right), medicine box on green (bottom-left), and eraser on red (top-left).",
        "all": "Place each item one square CLOCKWISE from its standard quadrant in the 2x2 grid: put the apple on blue (top-right), sausage on yellow (bottom-right), medicine box on green (bottom-left), and marker box on red (top-left).",
    }
    SETS = {
        "dev": ["food_produce_apple_b01", "muffin_5NMRT24M78", "medicine_c04", "rw__eraser"],
        "obj": ["food_produce_apple_c01", "sausage_2H8HNDTZ0M", "medicine_a03", "stationery_marker_alcohol_box_a01"],
        "task": ["food_produce_apple_b01", "muffin_5NMRT24M78", "medicine_c04", "rw__eraser"],
        "all": ["food_produce_apple_c01", "sausage_2H8HNDTZ0M", "medicine_a03", "stationery_marker_alcohol_box_a01"],
    }
    QUADS = [(-0.072, 0.105), (0.072, 0.105), (0.072, -0.015), (-0.072, -0.015)]
    Q_COLS = ["red", "azure", "yellow", "grassGreen"]
    Q_SZ = (0.115, 0.100)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        self.cw_shift = variant in ("task", "all")
        aids = self.SETS[variant if variant in self.SETS else "dev"]
        for ck, xy in zip(self.Q_COLS, self.QUADS):
            sc.add_box(f"quad_{ck}", (*self.Q_SZ, 0.003), (*xy, 0.0015), color=PALETTE[ck], collide=False)
        flanks = [(-0.23, 0.06), (-0.23, -0.11), (0.23, 0.06), (0.23, -0.11)]
        perm = rng.permutation(4)
        self.items = []
        for i, aid in enumerate(aids):
            fx, fy = flanks[perm[i]]
            self.items.append(sc.add(f"it{i}", aid, assets[aid],
                                     xy=(fx + float(rng.uniform(-0.015, 0.015)), fy + float(rng.uniform(-0.015, 0.015))),
                                     yaw=float(rng.uniform(-35, 35))))
        # Real everyday USD distractor item in front that must stay OFF the 2x2 grid
        dis_id = "rw__cream_mug" if variant in ("obj", "all") else "rw__coffee_cups"
        self.distractor = sc.add("distractor_cup", dis_id, assets[dis_id],
                                 xy=(float(rng.uniform(-0.04, 0.04)), -0.175 + float(rng.uniform(-0.01, 0.01))),
                                 yaw=float(rng.uniform(-30, 30)))

    def _target_xy(self, idx):
        t_idx = (idx + 1) % 4 if self.cw_shift else idx
        return self.QUADS[t_idx]

    def oracle(self, sc):
        g = sc.grippers["right"]
        for i, o in enumerate(self.items):
            if es.pick(g, o, tries=3) is not None:
                es.place(g, o, sc.frame.F(np.array(self._target_xy(i))), support_z=0.005, travel_z=0.24, recenter=2)

    def check(self, sc):
        hx, hy = self.Q_SZ[0] / 2 + 0.010, self.Q_SZ[1] / 2 + 0.010
        sub = []
        for i, o in enumerate(self.items):
            c = _canon_ctr(sc, o)
            tx, ty = self._target_xy(i)
            sub.append(bool(abs(c[0] - tx) <= hx and abs(c[1] - ty) <= hy and o.aabb()[0][2] < 0.03))
        dc = _canon_ctr(sc, self.distractor)
        dis_off_grid = not (abs(dc[0]) <= 0.14 and -0.07 <= dc[1] <= 0.17)
        return _result(sub, [dis_off_grid])


# ---------------------------------------------------------------- H17: 3-Bay Active-Perception Occlusion Search (POMDP)
class UncoverAndPlace:
    """H17: 3-Step Sequential Vertical Unstacking + Uncovering + Retrieval!
    A coffee mug sits upright ON TOP of a wooden cover lid resting over a cubby that hides a fruit underneath.
    dev:  (1) lift mug upright onto left blue coaster, (2) lift cover lid onto right grey mat, (3) move revealed apple onto front green mat!
    obj:  unseen cream mug + unseen muffin hidden beneath the cover lid.
    task: reverse 3-step vertical assembly — place apple inside cubby, cover with lid, and stack mug upright on top of the lid!
    all:  unseen cream mug + muffin + reverse 3-step vertical assembly."""
    name = "H17_unstack_uncover"
    INSTRUCTION = {
        "dev": "An apple is hidden under the wooden cover lid with a coffee cup stacked on top: first set the coffee cup upright on the left blue coaster, lift the wooden cover lid onto the right grey mat, then move the uncovered apple onto the front green mat.",
        "obj": "A muffin is hidden under the wooden cover lid with a cream mug stacked on top: first set the cream mug upright on the left blue coaster, lift the wooden cover lid onto the right grey mat, then move the uncovered muffin onto the front green mat.",
        "task": "Assemble the vertical covered stack in the center bay: place the apple inside the center bay, set the wooden cover lid squarely on top of the rails, and stack the coffee cup upright on top of the lid.",
        "all": "Assemble the vertical covered stack in the center bay: place the muffin inside the center bay, set the wooden cover lid squarely on top of the rails, and stack the cream mug upright on top of the lid.",
    }
    BAY_C = (0.0, 0.07)
    COAST_C = (-0.22, 0.07)
    STAGE_C = (0.22, 0.07)
    SERVE_C = (0.0, -0.14)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.assemble = variant in ("task", "all")
        bx = self.BAY_C[0] + float(rng.uniform(-0.010, 0.010))
        by = self.BAY_C[1] + float(rng.uniform(-0.010, 0.010))
        self.bay_xy = (bx, by)
        rail_h = 0.094
        bay_w = 0.068
        self.rail_h = rail_h
        sc.add_box("rail_l", (0.020, 0.115, rail_h), (bx - bay_w, by, rail_h / 2), color=PALETTE["dark"], dynamic=False, collide=True)
        sc.add_box("rail_r", (0.020, 0.115, rail_h), (bx + bay_w, by, rail_h / 2), color=PALETTE["dark"], dynamic=False, collide=True)
        sc.add_box("coaster", (0.13, 0.13, 0.003), (*self.COAST_C, 0.0015), color=PALETTE["azure"], collide=False)
        sc.add_box("stage_mat", (0.17, 0.14, 0.003), (*self.STAGE_C, 0.0015), color=PALETTE["grey"], collide=False)
        sc.add_box("serve_mat", (0.14, 0.13, 0.003), (*self.SERVE_C, 0.0015), color=PALETTE["grassGreen"], collide=False)
        mug_id = "rw__cream_mug" if is_obj else "rw__coffee_cups"
        food_id = "muffin_5NMRT24M78" if is_obj else "food_produce_apple_c01"
        cov_sz = (0.168, 0.074, 0.018)
        if self.assemble:
            self.food = sc.add("food", food_id, assets[food_id], xy=(self.SERVE_C[0] + float(rng.uniform(-0.01, 0.01)), self.SERVE_C[1] + float(rng.uniform(-0.01, 0.01))), yaw=float(rng.uniform(-20, 20)))
            self.cover = sc.add_box("cover", cov_sz, (self.STAGE_C[0], self.STAGE_C[1], cov_sz[2] / 2 + 0.001), color=PALETTE["oak"], dynamic=True, mass=0.075)
            self.mug = sc.add("mug", mug_id, assets[mug_id], xy=(self.COAST_C[0] + float(rng.uniform(-0.01, 0.01)), self.COAST_C[1] + float(rng.uniform(-0.01, 0.01))), yaw=float(rng.uniform(-20, 20)))
        else:
            self.food = sc.add("food", food_id, assets[food_id], xy=(bx, by), yaw=float(rng.uniform(-20, 20)))
            cov_z = rail_h + cov_sz[2] / 2 + 0.001
            self.cover = sc.add_box("cover", cov_sz, (bx, by, cov_z), color=PALETTE["oak"], dynamic=True, mass=0.075)
            self.mug = sc.add("mug", mug_id, assets[mug_id], xy=(bx, by), z=rail_h + cov_sz[2] + 0.003, yaw=float(rng.uniform(-15, 15)))
        self.cover_up0 = _record_up_local(self.cover)
        self.mug_up0 = _record_up_local(self.mug)

    def oracle(self, sc):
        g = sc.grippers["right"]
        if self.assemble:
            if es.pick(g, self.food, tries=3) is not None:
                es.place(g, self.food, sc.frame.F(np.array(self.bay_xy)), support_z=0.004, travel_z=0.28, recenter=2)
            if es.pick(g, self.cover, prefer="centre", tries=4, open_width=0.084) is not None:
                es.place(g, self.cover, sc.frame.F(np.array(self.bay_xy)), support_z=self.rail_h + 0.004, yaw=sc.frame.Fyaw(0.0), travel_z=0.28, recenter=2)
            cov_top = float(self.cover.aabb()[1][2])
            if es.pick(g, self.mug, tries=3) is not None:
                es.place(g, self.mug, sc.frame.F(np.array(self.bay_xy)), support_z=cov_top + 0.004, travel_z=0.31, recenter=2)
        else:
            if es.pick(g, self.mug, tries=3) is not None:
                es.place(g, self.mug, sc.frame.F(np.array(self.COAST_C)), support_z=0.005, travel_z=0.31, recenter=2)
            if es.pick(g, self.cover, prefer="centre", tries=4, open_width=0.084) is not None:
                es.place(g, self.cover, sc.frame.F(np.array(self.STAGE_C)), support_z=0.004, yaw=sc.frame.Fyaw(0.0), travel_z=0.28, recenter=2)
            fmn, fmx = self.food.aabb()
            fc_w = (fmn + fmx) / 2.0
            y_bay = sc.frame.Fyaw(0.0)  # open fingers along Y (between the two side rails!)
            opts_f = [("bay_y", np.array([float(fc_w[0]), float(fc_w[1]), max(0.014, float(fc_w[2]) - 0.008)]), y_bay)]
            if es.pick(g, self.food, options=opts_f, tries=4, open_width=0.082) is not None:
                es.place(g, self.food, sc.frame.F(np.array(self.SERVE_C)), support_z=0.004, travel_z=0.28, recenter=2)

    def check(self, sc):
        fc = _canon_ctr(sc, self.food)
        cc = _canon_ctr(sc, self.cover)
        mc = _canon_ctr(sc, self.mug)
        cmn, cmx = self.cover.aabb()
        cover_h = float(cmx[2] - cmn[2])
        # Flat oak cover (0.168 x 0.074 x 0.018m): reject propped/tilted boards via BOTH thickness <= 0.036m & 3D cos >= 0.95!
        cover_flat = bool(cover_h <= 0.036 and _is_upright_3d(self.cover, self.cover_up0, min_cos=0.95))
        mmn, mmx = self.mug.aabb()
        mug_up = bool((mmx[2] - mmn[2]) > 0.055 and _is_upright_3d(self.mug, self.mug_up0, min_cos=0.93))
        g_clr = bool(es.gripper_clear(sc, [self.food, self.cover, self.mug]))
        c_yaw_err = float(_long_axis_yaw_err(self.cover, sc.frame.Fyaw(0.0)))
        c_yaw = c_yaw_err <= 12.0
        if self.assemble:
            f_in = bool(abs(fc[0] - self.bay_xy[0]) <= 0.044 and abs(fc[1] - self.bay_xy[1]) <= 0.044 and -0.015 <= float(self.food.aabb()[0][2]) <= 0.015 and g_clr)
            # Cover (0.168x0.074) spans rails at +-0.068 (inner +-0.058): |dx|<=0.016 guarantees >=10mm support on BOTH rails!
            c_on = bool(abs(cc[0] - self.bay_xy[0]) <= 0.016 and abs(cc[1] - self.bay_xy[1]) <= 0.024
                        and self.rail_h - 0.008 <= float(cmn[2]) <= self.rail_h + 0.008 and cover_flat and c_yaw and g_clr)
            m_top = bool(c_on and abs(mc[0] - cc[0]) <= 0.036 and abs(mc[1] - cc[1]) <= 0.026
                         and float(cmx[2]) - 0.008 <= float(mmn[2]) <= float(cmx[2]) + 0.008 and mug_up and g_clr)
            return _result([f_in, c_on, m_top], cover_h=round(cover_h, 4), cover_flat=cover_flat, c_yaw=round(c_yaw_err, 1))
        m_ok = bool(abs(mc[0] - self.COAST_C[0]) <= 0.046 and abs(mc[1] - self.COAST_C[1]) <= 0.046 and -0.015 <= float(mmn[2]) <= 0.015 and mug_up and g_clr)
        c_ok = bool(abs(cc[0] - self.STAGE_C[0]) <= 0.048 and abs(cc[1] - self.STAGE_C[1]) <= 0.042
                    and -0.010 <= float(cmn[2]) <= 0.015 and float(cmx[2]) <= 0.038 and cover_flat and c_yaw and g_clr)
        f_ok = bool(abs(fc[0] - self.SERVE_C[0]) <= 0.050 and abs(fc[1] - self.SERVE_C[1]) <= 0.048 and -0.015 <= float(self.food.aabb()[0][2]) <= 0.020 and g_clr)
        return _result([m_ok, c_ok, f_ok], cover_h=round(cover_h, 4), cover_flat=cover_flat, c_yaw=round(c_yaw_err, 1))


# ---------------------------------------------------------------- H18: BlocksWorld Unstack & Tower Inversion
class UnstackBottomRetrieve:
    """H18: Sequential BlocksWorld unstacking & tower inversion.
    dev:  3-block tower on left pad (red bottom, blue mid, orange top) -> move red to right green pad & restack orange on blue on left pad.
    obj:  plum bottom, amber mid, teal top -> move plum to right green pad & restack teal on amber on left pad.
    task: invert the full 3-block tower on right green pad (orange bottom -> blue mid -> red top).
    all:  unseen colors inverted on right green pad (teal bottom -> amber mid -> plum top)."""
    name = "H18_unstack_bottom_retrieve"
    INSTRUCTION = {
        "dev": "Unstack the three-block tower on the left blue pad: move the bottom red block onto the right green pad, and restack the orange block on top of the blue block on the left pad.",
        "obj": "Unstack the three-block tower on the left blue pad: move the bottom purple block onto the right green pad, and restack the teal block on top of the amber block on the left pad.",
        "task": "Invert the three-block tower onto the right green pad: move the blocks so the orange block is on the bottom, the blue block is in the middle, and the red block is on top.",
        "all": "Invert the three-block tower onto the right green pad: move the blocks so the teal block is on the bottom, the amber block is in the middle, and the purple block is on top.",
    }
    LPAD = (-0.17, 0.05)
    RPAD = (0.17, 0.05)
    STAGE1 = (-0.04, -0.14)
    STAGE2 = (0.08, -0.14)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.invert = variant in ("task", "all")
        sc.add_box("left_pad", (0.15, 0.15, 0.003), (*self.LPAD, 0.0015), color=PALETTE["azure"], collide=False)
        sc.add_box("right_pad", (0.15, 0.15, 0.003), (*self.RPAD, 0.0015), color=PALETTE["grassGreen"], collide=False)
        sc.add_box("stage_pad", (0.24, 0.12, 0.003), (0.02, -0.14, 0.0015), color=PALETTE["grey"], collide=False)
        cols = ["plum", "amber", "teal"] if is_obj else ["red", "azure", "orange"]
        tx = self.LPAD[0] + float(rng.uniform(-0.015, 0.015))
        ty = self.LPAD[1] + float(rng.uniform(-0.015, 0.015))
        szs = [(0.046, 0.046, 0.042)] * 3 if self.invert else [(0.054, 0.054, 0.044), (0.048, 0.048, 0.042), (0.042, 0.042, 0.040)]
        self.blocks = []
        z = 0.0035
        for k, (ck, sz) in enumerate(zip(cols, szs)):
            o = sc.add_box(f"t{k}", sz, (tx, ty, z + sz[2] / 2), color=PALETTE[ck], dynamic=True, mass=0.06, yaw=float(rng.uniform(-8, 8)))
            z += sz[2] + 0.001
            self.blocks.append(o)

    def oracle(self, sc):
        g = sc.grippers["right"]
        b0, b1, b2 = self.blocks  # bottom, mid, top

        def _pick_blk(o, ow=0.076):
            mn, mx = o.aabb()
            c = (mn + mx) / 2
            tz = max(float(mn[2]) + 0.012, float(mx[2]) - 0.016)
            opts = [(f"top{int(yw)}", np.array([c[0], c[1], tz]), float(sc.frame.Fyaw(yw))) for yw in (0.0, 90.0)]
            return es.pick(g, o, open_width=ow, options=opts, tries=2)

        if self.invert:
            if _pick_blk(b2) is not None:
                es.place(g, b2, sc.frame.F(np.array(self.RPAD)), support_z=0.004, release_width=0.080, recenter=2)
            c2 = _ctr(b2)
            if _pick_blk(b1) is not None:
                es.place(g, b1, c2[:2], support_z=float(b2.aabb()[1][2]) + 0.002, release_width=0.080, recenter=2)
            c1 = _ctr(b1)
            if _pick_blk(b0, ow=0.080) is not None:
                es.place(g, b0, c1[:2], support_z=float(b1.aabb()[1][2]) + 0.002, release_width=0.080, recenter=2)
        else:
            if _pick_blk(b2) is not None:
                es.place(g, b2, sc.frame.F(np.array(self.STAGE1)), support_z=0.004, release_width=0.072, recenter=2)
            if _pick_blk(b1) is not None:
                es.place(g, b1, sc.frame.F(np.array(self.STAGE2)), support_z=0.004, release_width=0.072, recenter=2)
            if _pick_blk(b0, ow=0.082) is not None:
                es.place(g, b0, sc.frame.F(np.array(self.RPAD)), support_z=0.004, release_width=0.078, recenter=2)
            if _pick_blk(b1) is not None:
                es.place(g, b1, sc.frame.F(np.array(self.LPAD)), support_z=0.004, release_width=0.072, recenter=2)
            c1 = _ctr(b1)
            if _pick_blk(b2) is not None:
                es.place(g, b2, c1[:2], support_z=float(b1.aabb()[1][2]) + 0.002, release_width=0.072, recenter=2)

    def check(self, sc):
        b0, b1, b2 = self.blocks
        def _on(o, pad):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0] - pad[0]) <= 0.028 and abs(c[1] - pad[1]) <= 0.028 and o.aabb()[0][2] < 0.02)

        if self.invert:
            return _result([_on(b2, self.RPAD), _stacked(b1, b2, xy_tol=0.017), _stacked(b0, b1, xy_tol=0.017)])
        return _result([_on(b0, self.RPAD), _on(b1, self.LPAD), _stacked(b2, b1, xy_tol=0.017)])


# ---------------------------------------------------------------- H19: Multi-Elevation 2-Tier Shelf Organize
class ShelfTierOrganize:
    """H19: 3D multi-elevation riser placement with real everyday assets.
    dev:  put 2 food items on the elevated wooden top shelf, and 2 desk/medicine items on the lower grey deck.
    obj:  disjoint real food & office/medicine items.
    task: swap tiers — put 2 food items on the lower grey deck, and 2 desk/medicine items on the elevated top shelf.
    all:  disjoint real assets + swapped shelf tiers."""
    name = "H19_shelf_tier_organize"
    INSTRUCTION = {
        "dev": "Organize the two-tier shelf: place both food items onto the elevated wooden upper tier, and place both desk or medicine items onto the lower grey tier.",
        "obj": "Organize the two-tier shelf: place both food items onto the elevated wooden upper tier, and place both stationery or medicine items onto the lower grey tier.",
        "task": "Organize the two-tier shelf: place both food items onto the lower grey tier, and place both desk or medicine items onto the elevated wooden upper tier.",
        "all": "Organize the two-tier shelf: place both food items onto the lower grey tier, and place both stationery or medicine items onto the elevated wooden upper tier.",
    }
    SETS = {
        "dev": (["food_produce_apple_c01", "muffin_5NMRT24M78"], ["rw__eraser", "medicine_c04"]),
        "obj": (["food_produce_apple_b01", "sausage_2H8HNDTZ0M"], ["medicine_a03", "stationery_marker_alcohol_box_a01"]),
        "task": (["food_produce_apple_c01", "muffin_5NMRT24M78"], ["rw__eraser", "medicine_c04"]),
        "all": (["food_produce_apple_b01", "sausage_2H8HNDTZ0M"], ["medicine_a03", "stationery_marker_alcohol_box_a01"]),
    }
    LOW_Y, HIGH_Y, RISER_H = 0.00, 0.14, 0.068

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        foods, utils = self.SETS[variant if variant in self.SETS else "dev"]
        sc.add_box("low_deck", (0.38, 0.13, 0.004), (0.0, self.LOW_Y, 0.002), color=PALETTE["grey"], collide=False)
        self.riser = sc.add_box("top_riser", (0.38, 0.13, self.RISER_H), (0.0, self.HIGH_Y, self.RISER_H / 2),
                                color=PALETTE["oak"], dynamic=False, collide=True)
        slots = [(-0.24, -0.15), (-0.08, -0.15), (0.08, -0.15), (0.24, -0.15)]
        perm = rng.permutation(4)
        self.foods, self.utils = [], []
        for k, aid in enumerate(foods):
            sx, sy = slots[perm[k]]
            self.foods.append(sc.add(f"f{k}", aid, assets[aid],
                                     xy=(sx + float(rng.uniform(-0.02, 0.02)), sy + float(rng.uniform(-0.02, 0.02))),
                                     yaw=float(rng.uniform(-35, 35))))
        for k, aid in enumerate(utils):
            sx, sy = slots[perm[2 + k]]
            self.utils.append(sc.add(f"u{k}", aid, assets[aid],
                                     xy=(sx + float(rng.uniform(-0.02, 0.02)), sy + float(rng.uniform(-0.02, 0.02))),
                                     yaw=float(rng.uniform(-35, 35))))
        # Real everyday USD distractor cup on side that must stay OFF both shelf tiers
        dis_id = "rw__coffee_cups" if variant in ("obj", "all") else "rw__cream_mug"
        self.distractor = sc.add("distractor_mug", dis_id, assets[dis_id],
                                 xy=(-0.29 + float(rng.uniform(-0.015, 0.015)), 0.02 + float(rng.uniform(-0.02, 0.02))),
                                 yaw=float(rng.uniform(-30, 30)))

    def _swap(self):
        return self.variant in ("task", "all")

    def oracle(self, sc):
        g = sc.grippers["right"]
        hi_items, lo_items = (self.utils, self.foods) if self._swap() else (self.foods, self.utils)
        for o, sx in zip(hi_items, (-0.09, 0.09)):
            if es.pick(g, o, tries=3) is not None:
                es.place(g, o, sc.frame.F(np.array([sx, self.HIGH_Y])), support_z=self.RISER_H + 0.004, travel_z=0.24, recenter=2)
        for o, sx in zip(lo_items, (-0.09, 0.09)):
            if es.pick(g, o, tries=3) is not None:
                es.place(g, o, sc.frame.F(np.array([sx, self.LOW_Y])), support_z=0.005, travel_z=0.24, recenter=2)

    def check(self, sc):
        hi_items, lo_items = (self.utils, self.foods) if self._swap() else (self.foods, self.utils)
        def _on_hi(o):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0]) <= 0.20 and abs(c[1] - self.HIGH_Y) <= 0.080 and o.aabb()[0][2] >= self.RISER_H - 0.015)
        def _on_lo(o):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0]) <= 0.20 and abs(c[1] - self.LOW_Y) <= 0.080 and o.aabb()[0][2] < 0.03)
        dc = _canon_ctr(sc, self.distractor)
        dis_off = not (abs(dc[0]) <= 0.20 and -0.07 <= dc[1] <= 0.22)
        return _result([_on_hi(o) for o in hi_items] + [_on_lo(o) for o in lo_items], [dis_off])


# ---------------------------------------------------------------- H20: Desk Tidy Bins + Upright Coaster
class DeskTidyBins:
    """H20: Multi-container + tight upright coaster (±3.2cm) + fragile guard pillar desktop tidying.
    dev:  apple -> red-tagged basket, eraser -> blue-tagged basket, coffee cup upright centered (±3.2cm) on right coaster, don't topple guard pillar or shift baskets.
    obj:  muffin -> red-tagged basket, medicine_c05 -> blue-tagged basket, cream mug upright centered on right coaster.
    task: mirrored layout & swapped bins — apple -> blue-tagged basket, eraser -> red-tagged basket, cup on LEFT coaster.
    all:  disjoint real assets + mirrored layout & swapped bins."""
    name = "H20_desk_tidy_bins"
    INSTRUCTION = {
        "dev": "Tidy the desk without knocking over the tall wooden pillar or shifting the baskets: put the apple into the basket with the red front strip, put the eraser into the basket with the blue front strip, and set the coffee cup upright tightly centered on the grey coaster.",
        "obj": "Tidy the desk without knocking over the tall slate pillar or shifting the baskets: put the muffin into the basket with the red front strip, put the medicine box into the basket with the blue front strip, and set the cream mug upright tightly centered on the grey coaster.",
        "task": "Tidy the desk without knocking over the tall wooden pillar or shifting the baskets: put the apple into the basket with the blue front strip, put the eraser into the basket with the red front strip, and set the coffee cup upright tightly centered on the grey coaster on the left.",
        "all": "Tidy the desk without knocking over the tall slate pillar or shifting the baskets: put the muffin into the basket with the blue front strip, put the medicine box into the basket with the red front strip, and set the cream mug upright tightly centered on the grey coaster on the left.",
    }
    SETS = {
        "dev": ("food_produce_apple_b01", "rw__eraser", "rw__coffee_cups"),
        "obj": ("muffin_5NMRT24M78", "medicine_c05", "rw__cream_mug"),
        "task": ("food_produce_apple_b01", "rw__eraser", "rw__coffee_cups"),
        "all": ("muffin_5NMRT24M78", "medicine_c05", "rw__cream_mug"),
    }

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        food_id, util_id, mug_id = self.SETS[variant if variant in self.SETS else "dev"]
        self.mirror = variant in ("task", "all")
        if self.mirror:
            self.coaster_c = (-0.26, 0.06)
            red_xy, blue_xy = (0.00, 0.06), (0.24, 0.06)
            guard_xy = (-0.13, -0.02)
        else:
            red_xy, blue_xy = (-0.24, 0.06), (0.00, 0.06)
            self.coaster_c = (0.26, 0.06)
            guard_xy = (0.13, -0.02)
        self.red_bin = sc.add("red_bin", "storage_basket_plastic_mini_a01", assets["storage_basket_plastic_mini_a01"],
                              xy=red_xy, yaw=float(rng.uniform(-6, 6)))
        self.blue_bin = sc.add("blue_bin", "storage_basket_plastic_mini_a01", assets["storage_basket_plastic_mini_a01"],
                               xy=blue_xy, yaw=float(rng.uniform(-6, 6)))
        self.red_bin0 = _canon_ctr(sc, self.red_bin)[:2].copy()
        self.blue_bin0 = _canon_ctr(sc, self.blue_bin)[:2].copy()
        sc.add_box("red_tag", (0.11, 0.024, 0.004), (red_xy[0], red_xy[1] - 0.088, 0.002), color=PALETTE["red"], collide=False)
        sc.add_box("blue_tag", (0.11, 0.024, 0.004), (blue_xy[0], blue_xy[1] - 0.088, 0.002), color=PALETTE["azure"], collide=False)
        sc.add_box("coaster", (0.14, 0.14, 0.003), (*self.coaster_c, 0.0015), color=PALETTE["grey"], collide=False)
        g_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        self.guard = sc.add_box("guard_pillar", (0.026, 0.026, 0.11), (*guard_xy, 0.0555), color=g_col, dynamic=True, mass=0.04)
        slots = [(-0.22, -0.17), (0.00, -0.17), (0.22, -0.17)]
        perm = rng.permutation(3)
        j = lambda: float(rng.uniform(-0.02, 0.02))
        self.food = sc.add("food", food_id, assets[food_id], xy=(slots[perm[0]][0] + j(), slots[perm[0]][1] + j()), yaw=float(rng.uniform(-35, 35)))
        self.util = sc.add("util", util_id, assets[util_id], xy=(slots[perm[1]][0] + j(), slots[perm[1]][1] + j()), yaw=float(rng.uniform(-35, 35)))
        self.mug = sc.add("mug", mug_id, assets[mug_id], xy=(slots[perm[2]][0] + j(), slots[perm[2]][1] + j()), yaw=float(rng.uniform(-35, 35)))

    def oracle(self, sc):
        g = sc.grippers["right"]
        f_bin, u_bin = (self.blue_bin, self.red_bin) if self.mirror else (self.red_bin, self.blue_bin)
        for o, bn in ((self.food, f_bin), (self.util, u_bin)):
            if es.pick(g, o, tries=3) is not None:
                mn, mx = bn.aabb()
                es.place(g, o, (mn[:2] + mx[:2]) / 2, support_z=float(mx[2]) + 0.006, travel_z=max(0.24, float(mx[2]) + 0.10), recenter=2)
        if es.pick(g, self.mug, tries=3) is not None:
            es.place(g, self.mug, sc.frame.F(np.array(self.coaster_c)), support_z=0.004, travel_z=0.26, recenter=2)

    def check(self, sc):
        f_bin, u_bin = (self.blue_bin, self.red_bin) if self.mirror else (self.red_bin, self.blue_bin)
        f_ok = _inside(self.food, f_bin.aabb(), top_margin=0.10)
        u_ok = _inside(self.util, u_bin.aabb(), top_margin=0.10)
        mc = _canon_ctr(sc, self.mug)
        mmn, mmx = self.mug.aabb()
        m_ok = bool(abs(mc[0] - self.coaster_c[0]) <= 0.032 and abs(mc[1] - self.coaster_c[1]) <= 0.032 and
                    mmn[2] > -0.01 and (mmx[2] - mmn[2]) > 0.042)
        guard_ok = bool(self.guard.aabb()[1][2] > 0.085)
        return _result([f_ok, u_ok, m_ok], [guard_ok])


# ================================================================== DUAL-ARM D9..D15

# ---------------------------------------------------------------- D9: Bimanual 4-Block Cross-Table Color Swap / Mixed Stacks
class BimanualBlockSwap:
    """D9: Monochrome shape-discriminated 4-block cross-table swap + twin fragile guard pillars (ZERO color cues!).
    dev:  2 tall-narrow oak blocks (3.6x3.6x5.4cm) on left mat, 2 wide-low oak blocks (5.6x5.6x3.0cm) on right mat -> swap via central relay.
    obj:  identical monochrome slate blocks -> swap via central relay.
    task: mixed twin stacks — stack 1 tall-narrow block ON TOP of 1 wide-low block on EACH mat via relay!
    all:  identical monochrome slate mixed twin stacks on each mat."""
    name = "D9_bimanual_block_swap"
    dual = True
    INSTRUCTION = {
        "dev": "Using both arms and the central grey relay pad without knocking over either tall guard pillar, swap all four wooden blocks across the table by shape: place both wide flat blocks onto the left dark mat and both tall narrow blocks onto the right dark mat.",
        "obj": "Using both arms and the central grey relay pad without knocking over either tall guard pillar, swap all four everyday items across the table by shape: place both flat rectangular boxes (marker box and eraser) onto the left dark mat and both tall items (coffee cup and tall wooden block) onto the right dark mat.",
        "task": "Using both arms and the central grey relay pad without knocking over either tall guard pillar, build two matching two-block stacks: stack one tall narrow wooden block on top of one wide flat wooden block on the left mat, and do the same on the right mat.",
        "all": "Using both arms and the central grey relay pad without knocking over either tall guard pillar, pair the items across the table: place one tall item (coffee cup or tall wooden block) on top of one flat rectangular item (marker box or eraser) on the left mat, and do the same on the right mat.",
    }
    LMAT = (-0.23, -0.05)
    RMAT = (0.23, -0.05)
    RELAY = (0.0, -0.10)
    MAT_SZ = (0.16, 0.16)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.mixed_stack = variant in ("task", "all")
        mono_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        mat_col = (0.36, 0.37, 0.40)
        sc.add_box("left_mat", (*self.MAT_SZ, 0.003), (*self.LMAT, 0.0015), color=mat_col, collide=False)
        sc.add_box("right_mat", (*self.MAT_SZ, 0.003), (*self.RMAT, 0.0015), color=mat_col, collide=False)
        sc.add_box("relay_mat", (0.18, 0.16, 0.003), (*self.RELAY, 0.0015), color=PALETTE["grey"], collide=False)
        self.guards = [
            sc.add_box("guard_l", (0.024, 0.024, 0.11), (-0.115, 0.05, 0.0555), color=mono_col, dynamic=True, mass=0.04),
            sc.add_box("guard_r", (0.024, 0.024, 0.11), (0.115, 0.05, 0.0555), color=mono_col, dynamic=True, mass=0.04),
        ]
        j = lambda: float(rng.uniform(-0.008, 0.008))
        if is_obj:
            # Non-color G-Obj: real USD tall items vs flat rectangular boxes (well-spaced to avoid spawn collision!)
            self.r_blks = [
                sc.add("rb0", "rw__coffee_cups", assets["rw__coffee_cups"], xy=(self.LMAT[0] + j(), self.LMAT[1] - 0.068 + j()), yaw=float(rng.uniform(-10, 10))),
                sc.add("rb1", "toy_block_6MPL7NVFVU", assets["toy_block_6MPL7NVFVU"], xy=(self.LMAT[0] + j(), self.LMAT[1] + 0.068 + j()), yaw=float(rng.uniform(-10, 10))),
            ]
            self.l_blks = [
                sc.add("lb0", "stationery_marker_alcohol_box_a01", assets["stationery_marker_alcohol_box_a01"], xy=(self.RMAT[0] + j(), self.RMAT[1] - 0.072 + j()), yaw=float(rng.uniform(-8, 8))),
                sc.add("lb1", "rw__eraser", assets["rw__eraser"], xy=(self.RMAT[0] + j(), self.RMAT[1] + 0.072 + j()), yaw=float(rng.uniform(-8, 8))),
            ]
        else:
            tall_sz = (0.036, 0.036, 0.052)
            wide_sz = (0.054, 0.054, 0.028)
            self.r_blks = [
                sc.add_box("rb0", tall_sz, (self.LMAT[0] + j(), self.LMAT[1] - 0.042 + j(), tall_sz[2] / 2 + 0.003), color=mono_col, dynamic=True, mass=0.06, yaw=float(rng.uniform(-15, 15))),
                sc.add_box("rb1", tall_sz, (self.LMAT[0] + j(), self.LMAT[1] + 0.042 + j(), tall_sz[2] / 2 + 0.003), color=mono_col, dynamic=True, mass=0.06, yaw=float(rng.uniform(-15, 15))),
            ]
            self.l_blks = [
                sc.add_box("lb0", wide_sz, (self.RMAT[0] + j(), self.RMAT[1] - 0.042 + j(), wide_sz[2] / 2 + 0.003), color=mono_col, dynamic=True, mass=0.06, yaw=float(rng.uniform(-15, 15))),
                sc.add_box("lb1", wide_sz, (self.RMAT[0] + j(), self.RMAT[1] + 0.042 + j(), wide_sz[2] / 2 + 0.003), color=mono_col, dynamic=True, mass=0.06, yaw=float(rng.uniform(-15, 15))),
            ]

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        lw = sc.frame.F(np.array(self.LMAT))
        rw = sc.frame.F(np.array(self.RMAT))
        a_l = _arm_for(sc, arms, lw)
        a_r = "right" if a_l == "left" else "left"
        gL, gR = arms[a_l], arms[a_r]
        rel_n = sc.frame.F(np.array([0.0, -0.05]))
        rel_s = sc.frame.F(np.array([0.0, -0.14]))

        if self.mixed_stack:
            # In G-All (real USD items), pair coffee cup (rb0) on wide marker box (lb0) and compact wood block (rb1) on eraser (lb1)
            r_to_right = self.r_blks[1] if self.variant == "all" else self.r_blks[0]
            r_stay_left = self.r_blks[0] if self.variant == "all" else self.r_blks[1]
            # Relay r_to_right (tall) L->R to stack on lb1 (wide); relay lb0 (wide) R->L to sit on left mat then stack r_stay_left (tall) on lb0
            if es.pick(gL, r_to_right, tries=3) is not None:
                es.place(gL, r_to_right, rel_n, support_z=0.004, travel_z=0.28, recenter=2)
            _park_dual(gL, a_l, z=0.27)
            if es.pick(gR, self.l_blks[0], tries=3) is not None:
                es.place(gR, self.l_blks[0], rel_s, support_z=0.004, travel_z=0.28, recenter=2)
            if es.pick(gR, r_to_right, tries=3) is not None:
                es.place(gR, r_to_right, _ctr(self.l_blks[1])[:2], support_z=float(self.l_blks[1].aabb()[1][2]) + 0.002, travel_z=0.28, recenter=2)
            _park_dual(gR, a_r, z=0.27)
            l_base_xy = sc.frame.F(np.array([self.LMAT[0], self.LMAT[1] - 0.035]))
            if es.pick(gL, self.l_blks[0], tries=3) is not None:
                es.place(gL, self.l_blks[0], l_base_xy, support_z=0.004, travel_z=0.28, recenter=2)
            if es.pick(gL, r_stay_left, tries=3) is not None:
                es.place(gL, r_stay_left, _ctr(self.l_blks[0])[:2], support_z=float(self.l_blks[0].aabb()[1][2]) + 0.002, travel_z=0.28, recenter=2)
            _park_dual(gL, a_l, z=0.27)
            return

        l_spots = [sc.frame.F(np.array([self.LMAT[0], self.LMAT[1] - 0.042])), sc.frame.F(np.array([self.LMAT[0], self.LMAT[1] + 0.042]))]
        r_spots = [sc.frame.F(np.array([self.RMAT[0], self.RMAT[1] - 0.042])), sc.frame.F(np.array([self.RMAT[0], self.RMAT[1] + 0.042]))]
        for k in (0, 1):
            if es.pick(gL, self.r_blks[k], tries=3) is not None:
                es.place(gL, self.r_blks[k], rel_n, support_z=0.004, travel_z=0.28, recenter=2)
            _park_dual(gL, a_l, z=0.27)
            if es.pick(gR, self.l_blks[k], tries=3) is not None:
                es.place(gR, self.l_blks[k], rel_s, support_z=0.004, travel_z=0.28, recenter=2)
            if es.pick(gR, self.r_blks[k], tries=3) is not None:
                es.place(gR, self.r_blks[k], r_spots[k], support_z=0.004, travel_z=0.28, recenter=2)
            _park_dual(gR, a_r, z=0.27)
            if es.pick(gL, self.l_blks[k], tries=3) is not None:
                es.place(gL, self.l_blks[k], l_spots[k], support_z=0.004, travel_z=0.28, recenter=2)
            _park_dual(gL, a_l, z=0.27)

    def check(self, sc):
        hx, hy = self.MAT_SZ[0] / 2 + 0.015, self.MAT_SZ[1] / 2 + 0.015
        def _on(o, mat):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0] - mat[0]) <= hx and abs(c[1] - mat[1]) <= hy)

        guards_ok = all(g.aabb()[1][2] > 0.085 for g in self.guards)
        if self.mixed_stack:
            # Both mats: tall-narrow (r_blk) stacked ON TOP of wide-flat (l_blk)
            left_ok = any(_on(w, self.LMAT) and w.aabb()[0][2] < 0.02 and _stacked(t, w, xy_tol=0.034) for w in self.l_blks for t in self.r_blks)
            right_ok = any(_on(w, self.RMAT) and w.aabb()[0][2] < 0.02 and _stacked(t, w, xy_tol=0.034) for w in self.l_blks for t in self.r_blks)
            return _result([left_ok, right_ok], [guards_ok])
        ok_l = [_on(o, self.LMAT) and o.aabb()[0][2] < 0.02 for o in self.l_blks]
        ok_r = [_on(o, self.RMAT) and o.aabb()[0][2] < 0.02 for o in self.r_blks]
        return _result(ok_l + ok_r, [guards_ok])


# ---------------------------------------------------------------- D10: Monochrome Collaborative Dual-Arm Bridge Build + Decoys & Guard Pillar
class BimanualBridgeBuild:
    """D10: Monochrome collaborative dual-arm 3D geometric assembly + same-color short decoys + tight tolerances (±1.9cm, ±10°)!
    dev:  monochrome oak tall pillars (5.0cm) + 2 short oak decoys (3.2cm, untouched) + oak beam + fragile guard pillar.
    obj:  monochrome slate tall pillars + 2 short slate decoys + slate beam + fragile guard pillar.
    task: twin 2-block towers on left & right marks (larger cube on left tall pillar, smaller cube on right tall pillar, zero color cues!).
    all:  monochrome slate twin 2-block towers."""
    name = "D10_bimanual_bridge_build"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate with both arms using ONLY the two taller wooden pillars (leave both shorter wooden decoy blocks untouched and do not topple the tall thin guard pillar behind the pad): place one tall pillar on each dark mark and lay the long wooden beam straight across both.",
        "obj": "Collaborate with both arms using ONLY the two taller cylindrical slate pillars (leave both shorter cylindrical decoy blocks untouched and do not topple the tall thin guard pillar behind the pad): stand one tall cylinder on each dark mark and balance the narrow thin beam straight across both.",
        "task": "Collaborate with both arms using ONLY the two taller wooden pillars (leave both shorter wooden decoy blocks untouched and do not topple the tall thin guard pillar): stand one tall pillar on each dark mark, then stack the larger wooden cube on the left pillar and the smaller wooden cube on the right pillar.",
        "all": "Collaborate with both arms using ONLY the two taller cylindrical slate pillars (leave both shorter cylindrical decoy blocks untouched and do not topple the tall thin guard pillar): stand one tall cylinder on each dark mark, then stack the larger slate cylinder on the left pillar and the smaller slate cylinder on the right pillar.",
    }
    LMARK = (-0.054, -0.01)
    RMARK = (0.054, -0.01)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.twin = variant in ("task", "all")
        sc.add_box("base_pad", (0.22, 0.13, 0.003), (0.0, -0.01, 0.0015), color=PALETTE["grey"], collide=False)
        sc.add_box("l_mark", (0.058, 0.058, 0.004), (*self.LMARK, 0.002), color=PALETTE["dark"], collide=False)
        sc.add_box("r_mark", (0.058, 0.058, 0.004), (*self.RMARK, 0.002), color=PALETTE["dark"], collide=False)
        p_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        self.guard = sc.add_box("guard_pillar", (0.024, 0.024, 0.11), (0.0, 0.095, 0.0555), color=p_col, dynamic=True, mass=0.04)
        if is_obj:
            # Non-color G-Obj: cylindrical pillars + cylindrical decoys + narrower thin beam!
            lp_xy = (float(rng.uniform(-0.27, -0.21)), float(rng.uniform(-0.05, 0.00)))
            rp_xy = (float(rng.uniform(0.21, 0.27)), float(rng.uniform(-0.05, 0.00)))
            self.lp = sc.add_cylinder("lp", 0.026, 0.052, (*lp_xy, 0.0265), color=p_col, dynamic=True, mass=0.08)
            self.rp = sc.add_cylinder("rp", 0.026, 0.052, (*rp_xy, 0.0265), color=p_col, dynamic=True, mass=0.08)
            dl_xy = (float(rng.uniform(-0.29, -0.23)), float(rng.uniform(0.04, 0.07)))
            dr_xy = (float(rng.uniform(0.23, 0.29)), float(rng.uniform(0.04, 0.07)))
            self.decoys = [
                sc.add_cylinder("decoy_l", 0.024, 0.032, (*dl_xy, 0.0165), color=p_col, dynamic=True, mass=0.06),
                sc.add_cylinder("decoy_r", 0.024, 0.032, (*dr_xy, 0.0165), color=p_col, dynamic=True, mass=0.06),
            ]
            for o in (self.lp, self.rp, *self.decoys):
                sc.placed.append(o.aabb())
        else:
            p_sz = (0.046, 0.046, 0.050)
            d_sz = (0.046, 0.046, 0.032)
            self.lp = _add_blk(sc, rng, "lp", p_sz, p_col, ((-0.27, -0.21), (-0.06, 0.00)), mass=0.07)
            self.rp = _add_blk(sc, rng, "rp", p_sz, p_col, ((0.21, 0.27), (-0.06, 0.00)), mass=0.07)
            self.decoys = [
                _add_blk(sc, rng, "decoy_l", d_sz, p_col, ((-0.29, -0.23), (0.04, 0.07)), mass=0.06, pad=0.016),
                _add_blk(sc, rng, "decoy_r", d_sz, p_col, ((0.23, 0.29), (0.04, 0.07)), mass=0.06, pad=0.016),
            ]
        self.decoy0_xy = [_canon_ctr(sc, d)[:2].copy() for d in self.decoys]
        if self.twin:
            if is_obj:
                tl_xy = (float(rng.uniform(0.19, 0.27)), float(rng.uniform(-0.17, -0.12)))
                tr_xy = (float(rng.uniform(-0.27, -0.19)), float(rng.uniform(-0.17, -0.12)))
                self.top_for_l = sc.add_cylinder("top_l", 0.022, 0.042, (*tl_xy, 0.0215), color=p_col, dynamic=True, mass=0.055)
                self.top_for_r = sc.add_cylinder("top_r", 0.017, 0.034, (*tr_xy, 0.0175), color=p_col, dynamic=True, mass=0.045)
                sc.placed.append(self.top_for_l.aabb()); sc.placed.append(self.top_for_r.aabb())
            else:
                self.top_for_l = _add_blk(sc, rng, "top_l", (0.044, 0.044, 0.042), p_col, ((0.18, 0.28), (-0.18, -0.11)), mass=0.055)
                self.top_for_r = _add_blk(sc, rng, "top_r", (0.034, 0.034, 0.034), p_col, ((-0.28, -0.18), (-0.18, -0.11)), mass=0.045)
            self.lintel = None
        else:
            lsz = (0.148, 0.034, 0.024) if is_obj else (0.146, 0.044, 0.028)
            self.lintel = _add_blk(sc, rng, "lintel", lsz, p_col, ((-0.16, -0.06), (-0.17, -0.13)), mass=0.065, yaw_range=(-8, 8), pad=0.015)
            self.top_for_l = self.top_for_r = None
        # Bind high-friction grip material on all dynamic bridge blocks so YAM & X5 never slip on release
        grip_m = es.material(sc.st, "/World/mats/d10_grip", 1.5, combine="max")
        for o in (self.lp, self.rp, self.lintel, self.top_for_l, self.top_for_r):
            if o is not None:
                gp = sc.st.GetPrimAtPath(o.root + "/geom")
                if gp.IsValid():
                    es.bind_phys(gp, grip_m)

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        for p, mk in ((self.lp, self.LMARK), (self.rp, self.RMARK)):
            side = _arm_for(sc, arms, _ctr(p)[:2])
            g = arms[side]
            if es.pick(g, p, prefer="centre", tries=3) is not None:
                es.place(g, p, sc.frame.F(np.array(mk)), support_z=0.002, yaw=sc.frame.Fyaw(0.0), travel_z=0.22, recenter=3, speed=0.06)
            _park_dual(g, side)
        if self.twin:
            relay_w = sc.frame.F(np.array([0.0, -0.13]))
            for top_b, base_p in ((self.top_for_l, self.lp), (self.top_for_r, self.rp)):
                a_src = _arm_for(sc, arms, _ctr(top_b)[:2])
                a_dst = _arm_for(sc, arms, _ctr(base_p)[:2])
                if a_src != a_dst:
                    g1 = arms[a_src]
                    if es.pick(g1, top_b, prefer="centre", tries=3) is not None:
                        es.place(g1, top_b, relay_w, support_z=0.002, travel_z=0.22, recenter=3, speed=0.06)
                    _park_dual(g1, a_src)
                g2 = arms[a_dst]
                if es.pick(g2, top_b, prefer="centre", tries=3) is not None:
                    bc = _ctr(base_p)
                    es.place(g2, top_b, bc[:2], support_z=float(base_p.aabb()[1][2]) + 0.002, travel_z=0.22, recenter=3, speed=0.06)
                _park_dual(g2, a_dst)
        else:
            side = _arm_for(sc, arms, _ctr(self.lintel)[:2])
            g = arms[side]
            mid = (_ctr(self.lp)[:2] + _ctr(self.rp)[:2]) / 2
            tz = max(float(self.lp.aabb()[1][2]), float(self.rp.aabb()[1][2]))
            if es.pick(g, self.lintel, prefer="centre", tries=3) is not None:
                es.place(g, self.lintel, mid, support_z=tz + 0.002, yaw=sc.frame.Fyaw(0.0), travel_z=0.22, recenter=3, speed=0.06)
            _park_dual(g, side)

    def check(self, sc):
        c0, c1 = _canon_ctr(sc, self.lp), _canon_ctr(sc, self.rp)
        def _at(c, mk):
            return bool(np.linalg.norm(c[:2] - np.array(mk)) <= 0.044 and c[2] < 0.05)

        decoys_ok = all(np.linalg.norm(_canon_ctr(sc, d)[:2] - p0) <= 0.025 for d, p0 in zip(self.decoys, self.decoy0_xy))
        guard_ok = bool(self.guard.aabb()[1][2] > 0.085)

        if self.twin:
            p_l = self.lp if _at(c0, self.LMARK) else self.rp
            p_r = self.rp if p_l is self.lp else self.lp
            l_ok = _at(_canon_ctr(sc, p_l), self.LMARK)
            r_ok = _at(_canon_ctr(sc, p_r), self.RMARK)
            return _result([l_ok, r_ok, _stacked(self.top_for_l, p_l, xy_tol=0.032), _stacked(self.top_for_r, p_r, xy_tol=0.032)], [decoys_ok, guard_ok])
        l_ok = _at(c0, self.LMARK) or _at(c1, self.LMARK)
        r_ok = _at(c0, self.RMARK) or _at(c1, self.RMARK)
        tc = _canon_ctr(sc, self.lintel)
        p_top = min(float(self.lp.aabb()[1][2]), float(self.rp.aabb()[1][2]))
        mid_ok = bool(abs(tc[0]) <= 0.030 and abs(tc[1] - (-0.01)) <= 0.030 and self.lintel.aabb()[0][2] >= p_top - 0.012)
        yaw_ok = _long_axis_yaw_err(self.lintel, sc.frame.Fyaw(0.0)) <= 16.0
        return _result([l_ok, r_ok, bool(mid_ok and yaw_ok)], [decoys_ok, guard_ok])


# ---------------------------------------------------------------- D11: Bimanual Non-Prehensile Dual-Slab Push Align
class BimanualPushAlign:
    """D11: Bimanual non-prehensile pushing of two wide ungraspable slabs.
    dev:  left arm pushes wide red slab forward onto left green pad; right arm pushes blue slab onto right green pad.
    obj:  plum & amber wider slabs pushed forward onto left & right green pads.
    task: inward converge — both arms push their slabs inward-forward onto two adjacent central green pads!
    all:  plum & amber slabs pushed inward-forward onto adjacent central green pads."""
    name = "D11_bimanual_push_align"
    dual = True
    INSTRUCTION = {
        "dev": "Using both arms without lifting or knocking over either tall wooden guard pillar, push the left wide wooden slab squarely forward onto the left green pad and push the right wide wooden slab squarely forward onto the right green pad.",
        "obj": "Using both arms without lifting or knocking over either tall slate guard pillar, push the left wide slate slab squarely forward onto the left green pad and push the right wide slate slab squarely forward onto the right green pad.",
        "task": "Using both arms without lifting or knocking over the tall wooden guard pillar behind the pads, push both wide wooden slabs squarely inward onto the center-left and center-right green pads.",
        "all": "Using both arms without lifting or knocking over the tall slate guard pillar behind the pads, push both wide slate slabs squarely inward onto the center-left and center-right green pads.",
    }

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.converge = variant in ("task", "all")
        slab_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        sz = (0.106, 0.094, 0.038) if is_obj else (0.102, 0.092, 0.040)
        if self.converge:
            self.lg = (-0.085, -0.02)
            self.rg = (0.085, -0.02)
            ls = (-0.23 + float(rng.uniform(-0.02, 0.02)), -0.14 + float(rng.uniform(-0.015, 0.015)))
            rs = (0.23 + float(rng.uniform(-0.02, 0.02)), -0.14 + float(rng.uniform(-0.015, 0.015)))
        else:
            self.lg = (-0.22 + float(rng.uniform(-0.02, 0.02)), 0.01 + float(rng.uniform(-0.015, 0.015)))
            self.rg = (0.22 + float(rng.uniform(-0.02, 0.02)), 0.01 + float(rng.uniform(-0.015, 0.015)))
            ls = (-0.22 + float(rng.uniform(-0.02, 0.02)), -0.16 + float(rng.uniform(-0.015, 0.015)))
            rs = (0.22 + float(rng.uniform(-0.02, 0.02)), -0.16 + float(rng.uniform(-0.015, 0.015)))
        sc.add_box("l_goal", (0.145, 0.130, 0.003), (*self.lg, 0.0015), color=PALETTE["grassGreen"], collide=False)
        sc.add_box("r_goal", (0.145, 0.130, 0.003), (*self.rg, 0.0015), color=PALETTE["grassGreen"], collide=False)
        self.lslab = sc.add_box("lslab", sz, (*ls, sz[2] / 2 + 0.0005), color=slab_col, dynamic=True, mass=0.11, yaw=float(rng.uniform(-5, 5)))
        self.rslab = sc.add_box("rslab", sz, (*rs, sz[2] / 2 + 0.0005), color=slab_col, dynamic=True, mass=0.11, yaw=float(rng.uniform(-5, 5)))
        g_col = slab_col
        g_pts = [(0.0, 0.09)] if self.converge else [(-0.07, -0.09), (0.07, -0.09)]
        self.guards = [
            sc.add_box(f"guard_{k}", (0.026, 0.026, 0.11), (*xy, 0.0555), color=g_col, dynamic=True, mass=0.04)
            for k, xy in enumerate(g_pts)
        ]
        sm = es.material(sc.st, "/World/mats/d11_slide", 0.24, combine="min")
        es.bind_phys(sc.st.GetPrimAtPath(self.lslab.root), sm)
        es.bind_phys(sc.st.GetPrimAtPath(self.rslab.root), sm)

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        for slab, goal in ((self.lslab, self.lg), (self.rslab, self.rg)):
            side = _arm_for(sc, arms, _ctr(slab)[:2])
            g = arms[side]
            _push_box_to(sc, g, slab, goal, pad=0.024, max_iter=16, tol=0.011, push_z=0.018, retreat_z=0.22)
            _park_dual(g, side, z=0.23)

    def check(self, sc):
        lc, rc = _canon_ctr(sc, self.lslab), _canon_ctr(sc, self.rslab)
        l_ok = bool(abs(lc[0] - self.lg[0]) <= 0.020 and abs(lc[1] - self.lg[1]) <= 0.020 and self.lslab.aabb()[0][2] < 0.02
                    and _long_axis_yaw_err(self.lslab, sc.frame.Fyaw(0.0)) <= 12.0)
        r_ok = bool(abs(rc[0] - self.rg[0]) <= 0.020 and abs(rc[1] - self.rg[1]) <= 0.020 and self.rslab.aabb()[0][2] < 0.02
                    and _long_axis_yaw_err(self.rslab, sc.frame.Fyaw(0.0)) <= 12.0)
        guards_ok = all(g.aabb()[1][2] > 0.085 for g in self.guards)
        return _result([l_ok, r_ok], [guards_ok])


# ---------------------------------------------------------------- D12: Bimanual Collaborative Meal Prep & Drink Swap
class BimanualMealPrep:
    """D12: Collaborative bimanual real-asset table setting.
    dev:  left arm plates apple on central plate & sets coffee cup upright on left coaster; right arm plates muffin & sets milk jug on right coaster.
    obj:  disjoint real assets (cutting board, apple_b01, sausage, cream_mug, mug_A07).
    task: plate both foods centrally AND swap the two drinks across the table via the front grey relay pad!
    all:  disjoint real assets + cross-table drink swap + plating."""
    name = "D12_bimanual_meal_prep"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate with both arms to set the meal: place both the apple and the muffin onto the central wooden board, set the coffee cup upright on the left grey coaster, and set the milk jug upright on the right grey coaster.",
        "obj": "Collaborate with both arms to set the meal: place both the apple and the sausage onto the central wooden board, set the cream mug upright on the left grey coaster, and set the mug upright on the right grey coaster.",
        "task": "Collaborate with both arms: place both the apple and the muffin onto the central wooden board, and swap the two drinks across the table via the front grey relay pad so the coffee cup stands upright on the right coaster and the milk jug stands upright on the left coaster.",
        "all": "Collaborate with both arms: place both the apple and the sausage onto the central wooden board, and swap the two drinks across the table via the front grey relay pad so the cream mug stands upright on the right coaster and the other mug stands upright on the left coaster.",
    }
    SETS = {
        "dev": ("cutting_board_SN9N14FW83", "food_produce_apple_b01", "muffin_5NMRT24M78", "rw__coffee_cups", "rw__milk_jug"),
        "obj": ("cutting_board_K1NAWU4TGW", "food_produce_apple_b01", "sausage_2H8HNDTZ0M", "rw__cream_mug", "mug_A07RDPW843"),
        "task": ("cutting_board_SN9N14FW83", "food_produce_apple_b01", "muffin_5NMRT24M78", "rw__coffee_cups", "rw__milk_jug"),
        "all": ("cutting_board_K1NAWU4TGW", "food_produce_apple_b01", "sausage_2H8HNDTZ0M", "rw__cream_mug", "mug_A07RDPW843"),
    }
    LC = (-0.22, -0.06)
    RC = (0.22, -0.06)
    RELAY = (0.0, -0.15)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        dish_id, lf_id, rf_id, ld_id, rd_id = self.SETS[variant if variant in self.SETS else "dev"]
        self.swap_drinks = variant in ("task", "all")
        self.dish = sc.add("dish", dish_id, assets[dish_id], xy=(0.0, 0.02), yaw=90.0 + float(rng.uniform(-6, 6)))
        sc.add_box("l_coaster", (0.14, 0.14, 0.003), (*self.LC, 0.0015), color=PALETTE["grey"], collide=False)
        sc.add_box("r_coaster", (0.14, 0.14, 0.003), (*self.RC, 0.0015), color=PALETTE["grey"], collide=False)
        if self.swap_drinks:
            sc.add_box("relay", (0.20, 0.12, 0.003), (*self.RELAY, 0.0015), color=PALETTE["grey"], collide=False)
        j = lambda: float(rng.uniform(-0.008, 0.008))
        self.lfood = sc.add("lfood", lf_id, assets[lf_id], xy=(-0.13 + j(), -0.15 + j()), yaw=float(rng.uniform(-25, 25)))
        self.rfood = sc.add("rfood", rf_id, assets[rf_id], xy=(0.13 + j(), -0.15 + j()), yaw=float(rng.uniform(-25, 25)))
        self.ldrink = sc.add("ldrink", ld_id, assets[ld_id], xy=(-0.26 + j(), -0.14 + j()), yaw=float(rng.uniform(-25, 25)))
        self.rdrink = sc.add("rdrink", rd_id, assets[rd_id], xy=(0.26 + j(), -0.14 + j()), yaw=float(rng.uniform(-25, 25)))
        # Non-food USD distractor placed off-board that must NOT be plated on the board
        dis_id = "medicine_c04" if variant in ("obj", "all") else "rw__eraser"
        self.distractor = sc.add("distractor_util", dis_id, assets[dis_id],
                                 xy=(float(rng.uniform(-0.04, 0.04)), -0.235 + float(rng.uniform(-0.01, 0.01))),
                                 yaw=float(rng.uniform(-30, 30)))

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        dmn, dmx = self.dish.aabb()
        dc = (dmn[:2] + dmx[:2]) / 2
        dz = float(dmn[2]) + 0.014
        # 1) Plate both foods cleanly spaced on the 23cm cutting board (13.6cm apart so rfood never bumps lfood!)
        for f, dx in ((self.lfood, -0.068), (self.rfood, 0.068)):
            side = _arm_for(sc, arms, _ctr(f)[:2])
            g = arms[side]
            if es.pick(g, f, tries=3) is not None:
                es.place(g, f, dc + sc.frame.Fdir(np.array([dx, 0.0])), support_z=dz, travel_z=0.22, recenter=2)
            _park_dual(g, side, z=0.22)
        # 2) Place or cross-swap drinks
        if not self.swap_drinks:
            for d, cc in ((self.ldrink, self.LC), (self.rdrink, self.RC)):
                side = _arm_for(sc, arms, _ctr(d)[:2])
                g = arms[side]
                if es.pick(g, d, tries=3) is not None:
                    es.place(g, d, sc.frame.F(np.array(cc)), support_z=0.004, travel_z=0.22, recenter=2)
                _park_dual(g, side, z=0.22)
        else:
            a_l = _arm_for(sc, arms, _ctr(self.ldrink)[:2])
            a_r = "right" if a_l == "left" else "left"
            gL, gR = arms[a_l], arms[a_r]
            rn = sc.frame.F(np.array([-0.05, -0.10]))
            rs = sc.frame.F(np.array([0.05, -0.17]))
            if es.pick(gL, self.ldrink, tries=3) is not None:
                es.place(gL, self.ldrink, rn, support_z=0.004, travel_z=0.22, recenter=2)
            _park_dual(gL, a_l, z=0.22)
            if es.pick(gR, self.rdrink, tries=3) is not None:
                es.place(gR, self.rdrink, rs, support_z=0.004, travel_z=0.22, recenter=2)
            if es.pick(gR, self.ldrink, tries=3) is not None:
                es.place(gR, self.ldrink, sc.frame.F(np.array(self.RC)), support_z=0.004, travel_z=0.22, recenter=2)
            _park_dual(gR, a_r, z=0.22)
            if es.pick(gL, self.rdrink, tries=3) is not None:
                es.place(gL, self.rdrink, sc.frame.F(np.array(self.LC)), support_z=0.004, travel_z=0.22, recenter=2)
            _park_dual(gL, a_l, z=0.22)

    def check(self, sc):
        db = self.dish.aabb()
        f_ok = [_on_box(self.lfood, db, margin=0.045), _on_box(self.rfood, db, margin=0.045)]
        def _drink_ok(o, cc):
            c = _canon_ctr(sc, o)
            mn, mx = o.aabb()
            return bool(abs(c[0] - cc[0]) <= 0.068 and abs(c[1] - cc[1]) <= 0.068 and mn[2] > -0.01 and (mx[2] - mn[2]) > 0.042)
        if self.swap_drinks:
            d_ok = [_drink_ok(self.ldrink, self.RC), _drink_ok(self.rdrink, self.LC)]
        else:
            d_ok = [_drink_ok(self.ldrink, self.LC), _drink_ok(self.rdrink, self.RC)]
        dis_off = not _on_box(self.distractor, db, margin=0.02)
        return _result(f_ok + d_ok, [dis_off])


# ---------------------------------------------------------------- D13: Bimanual 2-Tier Stepped Shelf Sort
class BimanualShelfSort:
    """D13: Collaborative bimanual 2-tier shelf sorting across opposite reach zones.
    dev:  2 red & 2 blue blocks split across L/R reach -> both red on elevated upper tier, both blue on lower deck.
    obj:  2 plum & 2 amber taller blocks -> both plum on upper tier, both amber on lower deck.
    task: swap tiers — both blue on upper tier, both red on lower deck.
    all:  plum & amber blocks with swapped tiers (amber on upper tier, plum on lower deck)."""
    name = "D13_bimanual_shelf_sort"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate with both arms to sort the blocks onto the central two-tier shelf: put both red blocks on the elevated wooden upper tier and both blue blocks on the lower grey tier.",
        "obj": "Collaborate with both arms to sort the blocks onto the central two-tier shelf: put both purple blocks on the elevated wooden upper tier and both amber blocks on the lower grey tier.",
        "task": "Collaborate with both arms to sort the blocks onto the central two-tier shelf: put both blue blocks on the elevated wooden upper tier and both red blocks on the lower grey tier.",
        "all": "Collaborate with both arms to sort the blocks onto the central two-tier shelf: put both amber blocks on the elevated wooden upper tier and both purple blocks on the lower grey tier.",
    }
    LOW_Y, HIGH_Y, RISER_H = -0.08, 0.025, 0.060

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.swap = variant in ("task", "all")
        c0, c1 = ("plum", "amber") if is_obj else ("red", "azure")
        sc.add_box("low_deck", (0.24, 0.10, 0.004), (0.0, self.LOW_Y, 0.002), color=PALETTE["grey"], collide=False)
        sc.add_box("top_riser", (0.24, 0.10, self.RISER_H), (0.0, self.HIGH_Y, self.RISER_H / 2), color=PALETTE["oak"], dynamic=False, collide=True)
        sz = (0.044, 0.044, 0.046) if is_obj else (0.046, 0.046, 0.042)
        j = lambda: float(rng.uniform(-0.015, 0.015))
        l_slots = [(-0.28, -0.14), (-0.28, -0.02)]
        r_slots = [(0.28, -0.14), (0.28, -0.02)]
        if rng.random() < 0.5:
            l_slots.reverse()
        if rng.random() < 0.5:
            r_slots.reverse()
        self.g0 = [
            sc.add_box("g0_l", sz, (l_slots[0][0] + j(), l_slots[0][1] + j(), sz[2] / 2 + 0.0005), color=PALETTE[c0], dynamic=True, mass=0.055, yaw=float(rng.uniform(-20, 20))),
            sc.add_box("g0_r", sz, (r_slots[0][0] + j(), r_slots[0][1] + j(), sz[2] / 2 + 0.0005), color=PALETTE[c0], dynamic=True, mass=0.055, yaw=float(rng.uniform(-20, 20))),
        ]
        self.g1 = [
            sc.add_box("g1_l", sz, (l_slots[1][0] + j(), l_slots[1][1] + j(), sz[2] / 2 + 0.0005), color=PALETTE[c1], dynamic=True, mass=0.055, yaw=float(rng.uniform(-20, 20))),
            sc.add_box("g1_r", sz, (r_slots[1][0] + j(), r_slots[1][1] + j(), sz[2] / 2 + 0.0005), color=PALETTE[c1], dynamic=True, mass=0.055, yaw=float(rng.uniform(-20, 20))),
        ]

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        hi_blks, lo_blks = (self.g1, self.g0) if self.swap else (self.g0, self.g1)
        for o, sx in zip(hi_blks, (-0.055, 0.055)):
            side = _arm_for(sc, arms, _ctr(o)[:2])
            g = arms[side]
            if es.pick(g, o, tries=3) is not None:
                es.place(g, o, sc.frame.F(np.array([sx, self.HIGH_Y])), support_z=self.RISER_H + 0.004, recenter=2)
            _park_dual(g, side)
        for o, sx in zip(lo_blks, (-0.055, 0.055)):
            side = _arm_for(sc, arms, _ctr(o)[:2])
            g = arms[side]
            if es.pick(g, o, tries=3) is not None:
                es.place(g, o, sc.frame.F(np.array([sx, self.LOW_Y])), support_z=0.005, recenter=2)
            _park_dual(g, side)

    def check(self, sc):
        hi_blks, lo_blks = (self.g1, self.g0) if self.swap else (self.g0, self.g1)
        def _hi(o):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0]) <= 0.14 and abs(c[1] - self.HIGH_Y) <= 0.068 and o.aabb()[0][2] >= self.RISER_H - 0.015)
        def _lo(o):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0]) <= 0.14 and abs(c[1] - self.LOW_Y) <= 0.068 and o.aabb()[0][2] < 0.025)
        return _result([_hi(o) for o in hi_blks] + [_lo(o) for o in lo_blks])


# ---------------------------------------------------------------- D14: Dual-Arm Tight-Clearance Peg Insert + Cross-Relay 90°
class BimanualPegInsert:
    """D14: Dual-arm U-slot peg insertion with cross-table relay & 90-degree yaw shift.
    dev:  left arm inserts red peg into left red U-slot; right arm inserts blue peg into right blue U-slot.
    obj:  plum & amber taller pegs into matching left/right U-slots.
    task: pegs start on OPPOSITE sides from their 90-degree rotated U-slots -> relay via central grey pad & insert at 90 deg!
    all:  plum & amber taller pegs + cross-table relay + 90-degree rotated U-slots."""
    name = "D14_bimanual_peg_insert"
    dual = True
    INSTRUCTION = {
        "dev": "Using both arms, insert the red block cleanly inside the red U-shaped slot on the left and the blue block cleanly inside the blue U-shaped slot on the right.",
        "obj": "Using both arms, insert the purple block cleanly inside the purple U-shaped slot on the left and the amber block cleanly inside the amber U-shaped slot on the right.",
        "task": "Using both arms and the central grey relay pad, pass each block to the opposite side and insert it cleanly inside its matching 90-degree rotated U-shaped slot: red block into the left red slot, blue block into the right blue slot.",
        "all": "Using both arms and the central grey relay pad, pass each block to the opposite side and insert it cleanly inside its matching 90-degree rotated U-shaped slot: purple block into the left purple slot, amber block into the right amber slot.",
    }
    LSLOT = (-0.23, 0.01)
    RSLOT = (0.23, 0.01)
    RELAY = (0.0, -0.09)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.cross = variant in ("task", "all")
        c0, c1 = ("plum", "amber") if is_obj else ("red", "azure")
        self.slot_pos = {c0: self.LSLOT, c1: self.RSLOT}
        for ck, xy in self.slot_pos.items():
            _add_u_slot(sc, f"d14_slot_{ck}", xy, inner_x=0.078, inner_y=0.056, wall_t=0.014, wall_h=0.036,
                        color_rgb=PALETTE[ck], rot90=self.cross)
        if self.cross:
            sc.add_box("relay_mat", (0.20, 0.16, 0.003), (*self.RELAY, 0.0015), color=PALETTE["grey"], collide=False)
        sz = (0.056, 0.034, 0.048) if is_obj else (0.054, 0.034, 0.044)
        l_reg = ((-0.31, -0.18), (-0.19, -0.12))
        r_reg = ((0.18, 0.31), (-0.19, -0.12))
        self.pegs = {}
        if self.cross:
            self.pegs[c0] = _add_blk(sc, rng, f"peg_{c0}", sz, PALETTE[c0], r_reg, mass=0.055, yaw_range=(-25, 25))
            self.pegs[c1] = _add_blk(sc, rng, f"peg_{c1}", sz, PALETTE[c1], l_reg, mass=0.055, yaw_range=(-25, 25))
        else:
            self.pegs[c0] = _add_blk(sc, rng, f"peg_{c0}", sz, PALETTE[c0], l_reg, mass=0.055, yaw_range=(-25, 25))
            self.pegs[c1] = _add_blk(sc, rng, f"peg_{c1}", sz, PALETTE[c1], r_reg, mass=0.055, yaw_range=(-25, 25))

    def _aligned_yaw(self, g, peg, want_w):
        _, half, axes = es.obb_obj(peg)
        horiz = [k for k in range(3) if abs(axes[2, k]) < 0.7]
        k = max(horiz, key=lambda i: half[i])
        p_yaw = math.degrees(math.atan2(axes[1, k], axes[0, k]))
        hx = es.rotate(g.quat, (1.0, 0.0, 0.0))
        h_yaw = math.degrees(math.atan2(hx[1], hx[0]))
        d1 = _wrap180(want_w - p_yaw)
        d2 = _wrap180(want_w + 180.0 - p_yaw)
        return h_yaw + (d1 if abs(d1) <= abs(d2) else d2)

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        want_w = sc.frame.Fyaw(90.0 if self.cross else 0.0)
        for ck, peg in self.pegs.items():
            s_xy = sc.frame.F(np.array(self.slot_pos[ck]))
            a_src = _arm_for(sc, arms, _ctr(peg)[:2])
            a_dst = _arm_for(sc, arms, s_xy)
            if a_src != a_dst:
                g1 = arms[a_src]
                if es.pick(g1, peg, prefer="centre", tries=3) is not None:
                    es.place(g1, peg, sc.frame.F(np.array(self.RELAY)), support_z=0.004, recenter=2)
                _park_dual(g1, a_src)
            g2 = arms[a_dst]
            if es.pick(g2, peg, prefer="centre", tries=3) is not None:
                es.place(g2, peg, s_xy, support_z=0.005, yaw=self._aligned_yaw(g2, peg, want_w), recenter=2)
            _park_dual(g2, a_dst)

    def check(self, sc):
        want_w = sc.frame.Fyaw(90.0 if self.cross else 0.0)
        sub = []
        for ck, peg in self.pegs.items():
            c = _canon_ctr(sc, peg)
            sx, sy = self.slot_pos[ck]
            in_xy = abs(c[0] - sx) <= 0.018 and abs(c[1] - sy) <= 0.018
            low = peg.aabb()[0][2] < 0.014
            yaw_ok = _long_axis_yaw_err(peg, want_w) <= 9.0
            sub.append(bool(in_xy and low and yaw_ok))
        return _result(sub)


# ---------------------------------------------------------------- D15: Collaborative Dual-Arm Monochrome 4-Tier Graduated Size Pyramid
class BimanualSizePyramid:
    """D15: Collaborative bimanual monochrome 4-block 3D size pyramid (ZERO color cues!).
    dev:  4 IDENTICAL-COLOR oak blocks (5.8, 5.0, 4.2, 3.4 cm) split across L/R reach -> build 4-tier pyramid (largest bottom -> smallest top) on central pad.
    obj:  4 IDENTICAL-COLOR slate blocks -> 4-tier pyramid on central pad.
    task: cross-reach twin 2-tier size towers — left pad gets the 2 blocks starting on RIGHT (2nd-largest bottom, smallest top); right pad gets the 2 blocks starting on LEFT (largest bottom, 3rd-largest top)!
    all:  monochrome slate blocks built as cross-reach twin 2-tier size towers."""
    name = "D15_bimanual_size_pyramid"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate with both arms to build a tightly aligned four-block size pyramid centered on the grey pad using the four wooden cubes, strictly ordered from largest on the bottom to smallest on top.",
        "obj": "Collaborate with both arms to build a tightly aligned four-block size pyramid centered on the grey pad using the four slate blocks, strictly ordered from largest on the bottom to smallest on top.",
        "task": "Collaborate with both arms via the central relay pad to move each side's wooden blocks to the opposite pad and build two tightly aligned two-block towers (larger block on the bottom, smaller block on top on each pad).",
        "all": "Collaborate with both arms via the central relay pad to move each side's slate blocks to the opposite pad and build two tightly aligned two-block towers (larger block on the bottom, smaller block on top on each pad).",
    }
    CPAD = (0.0, -0.02)
    LPAD = (-0.21, 0.02)
    RPAD = (0.21, 0.02)
    RELAY = (0.0, -0.08)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.twin = variant in ("task", "all")
        mono_col = (0.34, 0.42, 0.50) if is_obj else PALETTE["oak"]
        sizes = [(0.058, 0.058, 0.034), (0.050, 0.050, 0.032), (0.042, 0.042, 0.030), (0.034, 0.034, 0.028)]
        if self.twin:
            sc.add_box("left_pad", (0.14, 0.14, 0.003), (*self.LPAD, 0.0015), color=PALETTE["grey"], collide=False)
            sc.add_box("right_pad", (0.14, 0.14, 0.003), (*self.RPAD, 0.0015), color=PALETTE["grey"], collide=False)
            sc.add_box("relay_pad", (0.18, 0.16, 0.003), (*self.RELAY, 0.0015), color=PALETTE["dark"], collide=False)
        else:
            sc.add_box("center_pad", (0.15, 0.15, 0.003), (*self.CPAD, 0.0015), color=PALETTE["grey"], collide=False)
        l_reg = ((-0.32, -0.22), (-0.18, -0.04))
        r_reg = ((0.22, 0.32), (-0.18, -0.04))
        # b0 (5.8) & b2 (4.2) start on LEFT; b1 (5.0) & b3 (3.4) start on RIGHT — ALL IDENTICAL COLOR!
        self.blocks = [
            _add_blk(sc, rng, "p0", sizes[0], mono_col, l_reg, mass=0.070),
            _add_blk(sc, rng, "p1", sizes[1], mono_col, r_reg, mass=0.060),
            _add_blk(sc, rng, "p2", sizes[2], mono_col, l_reg, mass=0.050),
            _add_blk(sc, rng, "p3", sizes[3], mono_col, r_reg, mass=0.040),
        ]

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        if not self.twin:
            w_pad = sc.frame.F(np.array(self.CPAD))
            for k, blk in enumerate(self.blocks):
                side = _arm_for(sc, arms, _ctr(blk)[:2])
                g = arms[side]
                if k == 0:
                    if es.pick(g, blk, tries=3) is not None:
                        es.place(g, blk, w_pad, support_z=0.004, travel_z=0.22, recenter=2)
                else:
                    prev = self.blocks[k - 1]
                    if es.pick(g, blk, tries=3) is not None:
                        es.place(g, blk, _ctr(prev)[:2], support_z=float(prev.aabb()[1][2]) + 0.002, travel_z=0.23, recenter=2)
                _park_dual(g, side, z=0.24)
            return
        # Cross-reach twin towers: (b1 -> b3) on LPAD; (b0 -> b2) on RPAD via relay
        b0, b1, b2, b3 = self.blocks
        def _relay_place(blk, dst_xy, support_z):
            a_src = _arm_for(sc, arms, _ctr(blk)[:2])
            a_dst = _arm_for(sc, arms, dst_xy)
            if a_src != a_dst:
                g1 = arms[a_src]
                if es.pick(g1, blk, tries=3) is not None:
                    es.place(g1, blk, sc.frame.F(np.array(self.RELAY)), support_z=0.004, recenter=2)
                _park_dual(g1, a_src)
            g2 = arms[a_dst]
            if es.pick(g2, blk, tries=3) is not None:
                es.place(g2, blk, dst_xy, support_z=support_z, recenter=2)
            _park_dual(g2, a_dst)

        _relay_place(b1, sc.frame.F(np.array(self.LPAD)), 0.004)
        _relay_place(b3, _ctr(b1)[:2], float(b1.aabb()[1][2]) + 0.002)
        _relay_place(b0, sc.frame.F(np.array(self.RPAD)), 0.004)
        _relay_place(b2, _ctr(b0)[:2], float(b0.aabb()[1][2]) + 0.002)

    def check(self, sc):
        b0, b1, b2, b3 = self.blocks
        def _on(o, pad):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0] - pad[0]) <= 0.028 and abs(c[1] - pad[1]) <= 0.028 and o.aabb()[0][2] < 0.02)

        if self.twin:
            return _result([_on(b1, self.LPAD), _stacked(b3, b1, xy_tol=0.018), _on(b0, self.RPAD), _stacked(b2, b0, xy_tol=0.018)])
        return _result([_on(b0, self.CPAD), _stacked(b1, b0, xy_tol=0.018), _stacked(b2, b1, xy_tol=0.018), _stacked(b3, b2, xy_tol=0.018)])


TASKS_V3 = {
    t.name: t for t in (
        BridgeArch, PegInSlot, SizeOrderLineup, PushBarAlign, ColorZoneMatrix,
        UncoverAndPlace, UnstackBottomRetrieve, ShelfTierOrganize, DeskTidyBins,
        BimanualBlockSwap, BimanualBridgeBuild, BimanualPushAlign, BimanualMealPrep,
        BimanualShelfSort, BimanualPegInsert, BimanualSizePyramid,
    )
}
