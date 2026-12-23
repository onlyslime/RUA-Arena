"""v5.9.3 Real-Time Process Monitor & Strict Terminal Scorer Gate for RoboRSI-Gen.

Design invariants:
  1. ZERO layout-hash drift: attach_monitor() is invoked strictly AFTER reset() settling and
     camera warm-up, never mutates the USD stage, never changes layout_record(sc).
  2. Real-time mid-episode physical process supervision: sample() runs every 12 physics steps
     (240 Hz / 12 = 20 Hz, 50 ms per sample) inside Scene.step() to catch process violations:
       - Universal: object fallen off table, physics explosion / NaN, stationary fixture tipped.
       - H15_detour_board_push: forbids lifting/carrying the slab/chest off the table surface.
       - D2_notebook_from_stack: forbids toppling, scattering, or vertically dismantling upper stack.
       - H28_toolbox_unlatch_open: requires clasp to unlatch before the lid opens wide.
       - D25_bimanual_tray_carry: requires lifting over the center divider barrier in BOTH tray
         and pot modes; forbids cup tipping/tray spilling (tray) or early lid removal (pot).
       - D28_bimanual_handover: requires airborne left-to-right transfer, plus clearing the 95 mm
         barrier on barrier variants.
       - D32_bimanual_pitcher_pour: requires lifted tilted cup near bowl/pot (actual pouring),
         plus removing the pot lid clear before pouring on lidded variants.
       - D33_bimanual_sweep_dustpan: requires horizontal broom sweeping, forbids hand-picking
         debris balls high above surface, and requires lifting the dustpan on elevated variants.
  3. Strict terminal clearance & fixture-pose verification inside finalize_check():
       - Padded per-body gripper_clear on movable articulated leaves (doors, drawers, lids,
         flaps, clasps, handles, lamp head/arm, fan) and manipulated items; penetration-only
         check on stationary carcasses/bases to avoid false negatives on clean retreats.
       - Exact 3D up_local and Z-axis yaw-spin + XY-drift checks on stationary fixtures.
       - Strict interior cavity & non-crushed Z check for D27_bimanual_carton_unpack pack_mode.
  4. Fail-closed & idempotent finalize_check(): missing monitor fails closed; repeated calls
     compute score cleanly from preserved raw_score without double-penalizing.
"""
import math
import numpy as np
import evotable_sim as es


SAMPLE_EVERY = 12  # 240 Hz / 12 = 20 Hz (50 ms sim time per sample)


def _as_prim_path(x):
    if x is None:
        return None
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return _as_prim_path(x[0]) if x else None
    if hasattr(x, "GetPath"):
        return x.GetPath().pathString
    bodies = getattr(x, "bodies", None)
    if bodies:
        return bodies[0]
    return getattr(x, "root", None)


def _body_paths(x):
    """Expand an Obj to its individual rigid-body prim paths (tight per-link AABBs), or return [path]."""
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            out.extend(_body_paths(item))
        return out
    if hasattr(x, "GetPath"):
        return [x.GetPath().pathString]
    bodies = getattr(x, "bodies", None)
    if bodies:
        return [b for b in bodies if isinstance(b, str)]
    root = getattr(x, "root", None)
    return [root] if isinstance(root, str) else []


def _dedup(paths):
    seen, uniq = set(), []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def _active_paths(sc, paths):
    out = []
    for p in _dedup(paths):
        try:
            pr = sc.st.GetPrimAtPath(p)
            if pr and pr.IsValid() and pr.IsActive():
                out.append(p)
        except Exception:
            continue
    return out


def _aabb(sc, x):
    try:
        if isinstance(x, str):
            pr = sc.st.GetPrimAtPath(x)
            if not pr or not pr.IsValid():
                return None, None
            mn, mx = es.aabb(pr)
        elif hasattr(x, "GetPath"):
            mn, mx = es.aabb(x)
        else:
            mn, mx = x.aabb()
        mn = np.asarray(mn, float)
        mx = np.asarray(mx, float)
        if mn.shape != (3,) or mx.shape != (3,):
            return None, None
        if not (bool(np.all(np.isfinite(mn))) and bool(np.all(np.isfinite(mx)))):
            return None, None
        return mn, mx
    except Exception:
        return None, None


def _obb(sc, path):
    try:
        pr = sc.st.GetPrimAtPath(path)
        if not pr or not pr.IsValid():
            return None, None, None
        c, h, ax = es.obb(pr)
        c, h, ax = np.asarray(c, float), np.asarray(h, float), np.asarray(ax, float)
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(ax))):
            return None, None, None
        return c, h, ax
    except Exception:
        return None, None, None


def _inside_obb_xy(sc, pt, body_path, shrink=0.005):
    bc, bh, bax = _obb(sc, body_path)
    if bc is None:
        return False
    loc = bax.T @ (np.asarray(pt, dtype=float) - bc)
    up = int(np.argmax(np.abs(bax[2])))
    return bool(all(abs(float(loc[k])) <= float(bh[k]) - shrink for k in range(3) if k != up))


def _joint_val(sc, jd):
    try:
        return float(es.asset_patches.joint_value(sc.st, jd))
    except Exception:
        return 0.0


def _record_orientation(sc, path):
    """Capture exact 3D initial up_local (ax.T @ +Z) and well-conditioned horizontal axis for yaw."""
    c, _, ax = _obb(sc, path)
    if c is None:
        return None
    # Exact projection of world +Z into body-local frame (matches l2_tasks._record_up_local_prim)
    up_local = ax.T @ np.array([0.0, 0.0, 1.0], float)
    n_up = float(np.linalg.norm(up_local))
    if n_up > 1e-9:
        up_local = up_local / n_up
    up_col = int(np.argmax(np.abs(ax[2])))
    h_cands = [k for k in range(3) if k != up_col]
    h_idx = max(h_cands, key=lambda k: float(np.linalg.norm(ax[:2, k])))
    v = ax[:2, h_idx].copy()
    n = float(np.linalg.norm(v))
    fwd0 = (v / n) if n > 1e-6 else np.array([1.0, 0.0], float)
    mn, mx = _aabb(sc, path)
    if mn is None:
        return None
    ctr_w = 0.5 * (mn + mx)
    ctr_c = np.asarray(sc.frame.Finv(ctr_w[:2]), float)
    return {
        "path": path,
        "up_local": up_local,
        "h_idx": h_idx,
        "fwd0": fwd0,
        "ctr_c0": ctr_c,
        "ctr_w0": ctr_w.copy(),
    }


def _up_cos(sc, path, up_local):
    _, _, ax = _obb(sc, path)
    if ax is None:
        return None
    return float((ax @ up_local)[2])


def _yaw_drift_deg(sc, path, h_idx, fwd0):
    _, _, ax = _obb(sc, path)
    if ax is None:
        return None
    v = ax[:2, h_idx]
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return 180.0
    cos_v = max(-1.0, min(1.0, float(np.dot(v / n, fwd0))))
    return math.degrees(math.acos(cos_v))


def _dist_pt_to_aabb(pt, mn, mx):
    clamped = np.minimum(np.maximum(pt, mn), mx)
    return float(np.linalg.norm(pt - clamped))


def _collect_passive_fixtures(task, sc):
    """Return list of stationary fixture baselines: (label, path, max_xy, max_yaw, min_cos_mid)."""
    tname = getattr(task, "name", "")
    var = getattr(task, "variant", "dev")
    specs = []

    def add(label, obj_or_path, max_xy, max_yaw, min_cos=0.75):
        p = _as_prim_path(obj_or_path)
        if p:
            specs.append((label, p, max_xy, max_yaw, min_cos))

    if tname == "H01_lamp_on_book" and var not in ("task", "all"):
        add("lamp_base", getattr(task, "base_prim", None), 0.085, 28.0, 0.78)
    elif tname == "H03_unfold_basket":
        walls = getattr(task, "walls", None)
        if walls:
            add("basket_base", walls[0]["body0"][0], 0.140, 30.0, 0.75)
    elif tname == "H04_child_safety":
        add("carton_base", getattr(task, "body_prim", None), 0.095, 22.0, 0.75)
    elif tname == "H21_breadbox_store":
        add("breadbox", getattr(task, "box_root", None), 0.070, 18.0, 0.75)
    elif tname == "H22_cutlery_align":
        add("plate", getattr(task, "plate", None), 0.055, None, 0.78)
    elif tname == "H23_graduated_dish_stack":
        add("outer_plate", getattr(task, "outer", None), 0.045, None, 0.78)
    elif tname == "H26_trash_bin_dispose":
        add("trash_bin", getattr(task, "bin", None), 0.075, 20.0, 0.75)
    elif tname == "H27_multi_drawer_sort":
        drw = getattr(task, "drawer", None)
        if drw and drw.get("body0"):
            add("cabinet", drw["body0"][0], 0.080, 18.0, 0.75)
    elif tname == "H28_toolbox_unlatch_open":
        add("toolbox_base", getattr(task, "box_base_path", None), 0.160, 24.0, 0.65)
    elif tname == "D3_spring_drawer":
        if var in ("task", "all"):
            add("box_body", getattr(task, "body", None), 0.085, 20.0, 0.75)
        else:
            drw = getattr(task, "drawer", None)
            if drw and drw.get("body0"):
                add("drawer_cab", drw["body0"][0], 0.075, 18.0, 0.75)
    elif tname == "D23_double_door_cabinet":
        add("cabinet", getattr(task, "cab_body_path", None), 0.060, 18.0, 0.75)
    elif tname == "D24_sliding_door_cabinet":
        add("cabinet", getattr(task, "cab_body_path", None), 0.060, 18.0, 0.75)
    elif tname == "D26_bimanual_sleeve_slide":
        add("organizer", getattr(task, "org_body_path", None), 0.042, 22.0, 0.78)
    elif tname == "D27_bimanual_carton_unpack":
        add("carton", getattr(task, "body_prim", None), 0.065, 15.0, 0.78)
    elif tname == "D28_bimanual_handover" and not getattr(task, "over_barrier", False):
        add("bowl", getattr(task, "bowl", None), 0.050, None, 0.75)
    elif tname == "D30_laptop_stabilize_open":
        add("laptop_base", getattr(task, "lap_base_path", None), 0.055, 18.0, 0.78)
    elif tname == "D31_drawer_kit_bimanual":
        add("drawer_kit", getattr(task, "cab_body_path", None), 0.080, 18.0, 0.75)
    elif tname == "D32_bimanual_pitcher_pour":
        add("bowl_or_pot", getattr(task, "bowl", None), 0.080, None, 0.78)
    elif tname == "D35_bimanual_bar_reorient":
        add("cup", getattr(task, "cup", None), 0.050, None, 0.78)

    out = []
    missing = []
    for label, path, max_xy, max_yaw, min_cos in specs:
        base = _record_orientation(sc, path)
        if base is not None:
            base.update({"label": label, "max_xy": max_xy, "max_yaw": max_yaw, "min_cos_mid": min_cos})
            out.append(base)
        else:
            missing.append(label)
    return out, missing


def _articulated_clearance_split(task, sc):
    """Split clearance targets into:
      - movable_padded: movable leaves (doors, drawers, lids, flaps, clasps, handles, lamp head/arm,
        fan) and manipulated items checked with padded gripper_clear (prevents propping/pinning).
      - carcass_penetration: heavy stationary carcasses/bases checked ONLY for physical penetration
        (pad_xy=0.0, pad_z_lo=0.0, pad_z_hi=-0.005) so clean nearby lifts never false-reject.
    """
    tname = getattr(task, "name", "")
    var = getattr(task, "variant", "dev")
    movable = []
    carcass = []

    def split_obj(obj, base_prim):
        bp = _as_prim_path(base_prim)
        all_b = _body_paths(obj)
        for b in all_b:
            if bp and b == bp:
                carcass.append(b)
            else:
                movable.append(b)

    if tname == "H01_lamp_on_book":
        if var in ("task", "all"):
            movable += _body_paths(getattr(task, "fan", None))
        else:
            split_obj(getattr(task, "lamp", None), getattr(task, "base_prim", None))
            movable += _body_paths(getattr(task, "book", None))
    elif tname == "H03_unfold_basket":
        walls = getattr(task, "walls", None)
        base_p = walls[0]["body0"][0] if walls else None
        split_obj(getattr(task, "basket", None), base_p)
        movable += _body_paths(getattr(task, "food", []))
    elif tname == "H04_child_safety":
        split_obj(getattr(task, "box", None), getattr(task, "body_prim", None))
        movable += _body_paths(getattr(task, "haz", [])) + _body_paths(getattr(task, "safe", []))
    elif tname == "H21_breadbox_store":
        movable += _body_paths(getattr(task, "lid_prim", None)) + _body_paths(getattr(task, "item", None))
        carcass += _body_paths(getattr(task, "box_root", None))
    elif tname == "H26_trash_bin_dispose":
        movable += _body_paths(getattr(task, "lid_obj", None)) + _body_paths(getattr(task, "waste", None)) + _body_paths(getattr(task, "clean", None))
        carcass += _body_paths(getattr(task, "bin", None))
    elif tname == "H27_multi_drawer_sort":
        drw = getattr(task, "drawer", None) or {}
        carcass += _body_paths(_as_prim_path(drw.get("body0")))
        movable += _body_paths(drw.get("body1")) + _body_paths(getattr(task, "item", None))
    elif tname == "H28_toolbox_unlatch_open":
        split_obj(getattr(task, "box", None), getattr(task, "box_base_path", None))
        movable += _body_paths(getattr(task, "item", None))
        if getattr(task, "compound", False):
            movable += _body_paths(getattr(task, "side", None))
    elif tname == "D3_spring_drawer":
        movable += _body_paths(getattr(task, "items", []))
        if var in ("task", "all"):
            box_obj = getattr(task, "box", None) or getattr(task, "kit", None)
            base_p = getattr(task, "body", None)
            if box_obj is not None:
                split_obj(box_obj, base_p)
            else:
                carcass += _body_paths(base_p)
                lid = getattr(task, "lid", None) or {}
                movable += _body_paths(lid.get("body1"))
        else:
            drw = getattr(task, "drawer", None) or {}
            base_p = _as_prim_path(drw.get("body0"))
            cab_obj = getattr(task, "cab", None) or getattr(task, "kit", None) or getattr(task, "unit", None)
            if cab_obj is not None:
                split_obj(cab_obj, base_p)
            else:
                carcass += _body_paths(base_p)
                movable += _body_paths(drw.get("body1"))
    elif tname == "D23_double_door_cabinet":
        cab_obj = getattr(task, "cab", None)
        base_p = getattr(task, "cab_body_path", None)
        if cab_obj is not None:
            split_obj(cab_obj, base_p)
        else:
            dl = getattr(task, "door_l", None) or {}
            dr = getattr(task, "door_r", None) or {}
            carcass += _body_paths(base_p)
            movable += _body_paths(dl.get("body1")) + _body_paths(dr.get("body1"))
        movable += _body_paths(getattr(task, "item", None))
    elif tname == "D24_sliding_door_cabinet":
        cab_obj = getattr(task, "cab", None)
        base_p = getattr(task, "cab_body_path", None)
        if cab_obj is not None:
            split_obj(cab_obj, base_p)
        else:
            df = getattr(task, "door_f", None) or {}
            carcass += _body_paths(base_p)
            movable += _body_paths(df.get("body1"))
        movable += _body_paths(getattr(task, "item", None)) + _body_paths(getattr(task, "extra", None))
    elif tname == "D26_bimanual_sleeve_slide":
        drw = getattr(task, "drawer", None) or {}
        carcass += _body_paths(getattr(task, "org_body_path", None))
        movable += _body_paths(drw.get("body1"))
    elif tname == "D27_bimanual_carton_unpack":
        split_obj(getattr(task, "box", None), getattr(task, "body_prim", None))
        movable += _body_paths(getattr(task, "item", None))
    elif tname == "D30_laptop_stabilize_open":
        movable += _body_paths(getattr(task, "lap_lid_path", None)) + _body_paths(getattr(task, "mouse", None))
        carcass += _body_paths(getattr(task, "lap_base_path", None))
    elif tname == "D31_drawer_kit_bimanual":
        drw = getattr(task, "top_drawer", None) or {}
        carcass += _body_paths(getattr(task, "cab_body_path", None))
        movable += _body_paths(drw.get("body1")) + _body_paths(getattr(task, "left_item", None)) + _body_paths(getattr(task, "right_item", None))
    elif tname == "D32_bimanual_pitcher_pour":
        movable += _body_paths(getattr(task, "cup", None)) + _body_paths(getattr(task, "marbles", []))
        if getattr(task, "lidded", False) and getattr(task, "lid", None) is not None:
            movable += _body_paths(getattr(task, "lid", None))
        carcass += _body_paths(getattr(task, "bowl", None))

    return _active_paths(sc, movable), _active_paths(sc, carcass)


class ProcessMonitor:
    """Tracks mid-episode physical invariants and computes strict terminal checks."""

    def __init__(self, sc, task):
        self.task = task
        self.tname = getattr(task, "name", "")
        self.variant = getattr(task, "variant", "dev")
        self.samples = 0
        self.violations = {}  # code -> detail string
        self._streaks = {}    # key -> consecutive sample count

        # Universal dynamic non-decor objects (exclude flat 2-3mm visual mats/pads)
        self.dyn_objs = {}
        decor = getattr(sc, "decor", set())
        for nm, o in getattr(sc, "objs", {}).items():
            if nm in decor or not hasattr(o, "aabb"):
                continue
            mn, mx = _aabb(sc, o)
            if mn is None or float(mx[2] - mn[2]) < 0.006:
                continue
            self.dyn_objs[nm] = o

        # Stationary fixtures/containers
        self.fixtures, self.missing_fixtures = _collect_passive_fixtures(task, sc)

        # Task-specific baselines & diagnostics
        self.stats = {}
        if self.tname == "H15_detour_board_push":
            slab = getattr(task, "slab", None)
            mn, _ = _aabb(sc, slab) if slab is not None else (None, None)
            self._h15_z0 = float(mn[2]) if mn is not None else 0.0
            self.stats["h15_slab_z0"] = round(self._h15_z0, 4)
            self.stats["max_slab_bot_z"] = round(self._h15_z0, 4)

        elif self.tname == "H28_toolbox_unlatch_open":
            self.stats["h28_max_lock_deg"] = 0.0
            self.stats["h28_clasp_opened"] = False

        elif self.tname == "D2_notebook_from_stack":
            stack = getattr(task, "stack", [])
            self._d2_upper0 = []
            self._d2_z0 = []
            for o in stack[1:]:
                mn, mx = _aabb(sc, o)
                c = 0.5 * (mn + mx) if mn is not None else np.zeros(3)
                self._d2_upper0.append(c[:2].copy())
                self._d2_z0.append(float(c[2]))
            self._d2_gaps0 = [self._d2_z0[k + 1] - self._d2_z0[k] for k in range(len(self._d2_z0) - 1)]
            self.stats["d2_max_upper_xy_drift"] = 0.0
            self.stats["d2_max_upper_h"] = 0.0
            self.stats["d2_max_z_gap_dev"] = 0.0

        elif self.tname == "D25_bimanual_tray_carry":
            self.stats["d25_crossed_over_divider"] = False
            self.stats["d25_max_vessel_z_at_x0"] = 0.0
            if not getattr(task, "is_pot", False):
                self._d25_cup_base = _record_orientation(sc, _as_prim_path(getattr(task, "cup", None)))
                self.stats["d25_min_cup_cos"] = 1.0
            else:
                self._d25_cup_base = None

        elif self.tname == "D28_bimanual_handover":
            self.stats["d28_left_held_air"] = False
            self.stats["d28_right_held_air"] = False
            self.stats["d28_bilateral_air"] = False
            self.stats["d28_barrier_cleared"] = False
            self.stats["d28_max_z_at_x0"] = 0.0

        elif self.tname == "D32_bimanual_pitcher_pour":
            self._d32_cup_base = _record_orientation(sc, _as_prim_path(getattr(task, "cup", None)))
            self.stats["d32_cup_poured"] = False
            self.stats["d32_min_cup_cos_near_bowl"] = 1.0
            if getattr(task, "lidded", False) and getattr(task, "lid", None) is not None:
                self.stats["d32_lid_removed_clear"] = False
                self.stats["d32_lid_removed_before_pour"] = False

        elif self.tname == "D33_bimanual_sweep_dustpan":
            swp = getattr(task, "sweeper", None)
            mn, mx = _aabb(sc, swp) if swp is not None else (None, None)
            self._d33_swp_xy0 = (0.5 * (mn + mx))[:2].copy() if mn is not None else None
            self.stats["d33_max_cube_bot_z"] = 0.0
            self.stats["d33_max_sweeper_xy_disp"] = 0.0
            self.stats["d33_pan_lifted"] = not bool(getattr(task, "elevated", False))
            self.stats["d33_max_pan_bot_z"] = 0.0

    def _flag(self, code, detail):
        if code not in self.violations:
            self.violations[code] = detail

    def _streak(self, key, cond, needed, code, detail):
        if cond:
            self._streaks[key] = self._streaks.get(key, 0) + 1
            if self._streaks[key] >= needed:
                self._flag(code, detail)
        else:
            self._streaks[key] = 0

    def sample(self, sc):
        self.samples += 1

        # 1. Universal: off-table fall or physics explosion
        for nm, o in self.dyn_objs.items():
            mn, mx = _aabb(sc, o)
            if mn is None:
                self._flag("physics_nonfinite", f"{nm}: non-finite AABB at t={sc.t}")
                continue
            ctr = 0.5 * (mn + mx)
            if float(mn[2]) > 0.90:
                self._flag("physics_explosion", f"{nm}: min_z={mn[2]:.3f}m at t={sc.t}")
            if float(mn[2]) < -0.055:
                self._flag("ever_off_table", f"{nm}: min_z={mn[2]:.3f}m at t={sc.t}")
            elif float(mn[2]) < 0.030 and not sc.table.contains(ctr[:2], margin=-0.12):
                self._streak(
                    f"off_{nm}", True, 3, "ever_off_table",
                    f"{nm}: outside table xy={np.round(ctr[:2], 3).tolist()} z={mn[2]:.3f}",
                )
            else:
                self._streaks[f"off_{nm}"] = 0

        # 2. Universal: stationary passive fixtures knocked over mid-episode
        for fx in self.fixtures:
            lbl = fx["label"]
            min_cos_mid = fx["min_cos_mid"]
            c_up = _up_cos(sc, fx["path"], fx["up_local"])
            if c_up is not None:
                self._streak(
                    f"tip_{lbl}", c_up < min_cos_mid, 3,
                    "passive_knocked_over", f"{lbl}: cos={c_up:.3f} < {min_cos_mid} at t={sc.t}",
                )

        # 3. Task-specific process invariants
        t = self.task
        if self.tname == "H15_detour_board_push":
            slab = getattr(t, "slab", None)
            if slab is not None:
                mn, _ = _aabb(sc, slab)
                if mn is not None:
                    bz = float(mn[2])
                    if bz > self.stats["max_slab_bot_z"]:
                        self.stats["max_slab_bot_z"] = round(bz, 4)
                    lift = bz - self._h15_z0
                    if lift > 0.024:
                        self._flag("H15_lifted_off_table", f"slab lift={lift:.4f}m > 0.024m at t={sc.t}")
                    self._streak(
                        "h15_lift", lift > 0.014, 3,
                        "H15_lifted_off_table", f"slab lift={lift:.4f}m > 0.014m sustained at t={sc.t}",
                    )

        elif self.tname == "H28_toolbox_unlatch_open":
            lock_jd = getattr(t, "lock", None)
            lid_jd = getattr(t, "lid", None)
            if lock_jd is not None and lid_jd is not None:
                lv = abs(_joint_val(sc, lock_jd))
                lid_v = abs(_joint_val(sc, lid_jd))
                if lv > self.stats["h28_max_lock_deg"]:
                    self.stats["h28_max_lock_deg"] = round(lv, 1)
                if lv >= 10.0:
                    self.stats["h28_clasp_opened"] = True
                self._streak(
                    "h28_bypass", (lid_v >= 30.0 and not self.stats["h28_clasp_opened"]), 2,
                    "H28_lid_opened_without_unlatching",
                    f"lid={lid_v:.1f}deg while max_lock={self.stats['h28_max_lock_deg']:.1f}deg at t={sc.t}",
                )

        elif self.tname == "D2_notebook_from_stack":
            upper = getattr(t, "stack", [])[1:]
            if upper and len(upper) == len(self._d2_upper0):
                drifts, hs, ctrs = [], [], []
                for o, xy0 in zip(upper, self._d2_upper0):
                    mn, mx = _aabb(sc, o)
                    if mn is None:
                        continue
                    c = 0.5 * (mn + mx)
                    drifts.append(float(np.linalg.norm(c[:2] - xy0)))
                    hs.append(float(mx[2] - mn[2]))
                    ctrs.append(c)
                if drifts:
                    md = max(drifts)
                    mh = max(hs)
                    self.stats["d2_max_upper_xy_drift"] = max(self.stats["d2_max_upper_xy_drift"], round(md, 4))
                    self.stats["d2_max_upper_h"] = max(self.stats["d2_max_upper_h"], round(mh, 4))
                    max_sep = max((float(np.linalg.norm(ctrs[i][:2] - ctrs[0][:2])) for i in range(1, len(ctrs))), default=0.0)
                    max_z_dev = 0.0
                    if len(ctrs) == len(self._d2_z0) and self._d2_gaps0:
                        gaps = [float(ctrs[k + 1][2] - ctrs[k][2]) for k in range(len(ctrs) - 1)]
                        max_z_dev = max(abs(g - g0) for g, g0 in zip(gaps, self._d2_gaps0))
                        self.stats["d2_max_z_gap_dev"] = max(self.stats["d2_max_z_gap_dev"], round(max_z_dev, 4))
                    if self.variant == "obj":
                        self._streak(
                            "d2_dish", md > 0.115 or max_sep > 0.075 or max_z_dev > 0.055, 3,
                            "D2_stack_toppled_mid_episode",
                            f"dish drift={md:.3f}m sep={max_sep:.3f}m z_dev={max_z_dev:.3f}m at t={sc.t}",
                        )
                    else:
                        self._streak(
                            "d2_nb", md > 0.100 or mh > 0.070 or max_sep > 0.085 or max_z_dev > 0.048, 3,
                            "D2_stack_toppled_mid_episode",
                            f"nb drift={md:.3f}m h={mh:.3f}m sep={max_sep:.3f}m z_dev={max_z_dev:.3f}m at t={sc.t}",
                        )

        elif self.tname == "D25_bimanual_tray_carry":
            board = getattr(t, "board", None)
            bmn, bmx = _aabb(sc, board) if board is not None else (None, None)
            tray_p = _as_prim_path(board)
            if bmn is not None:
                bc_w = 0.5 * (bmn + bmx)
                bc_c = np.asarray(sc.frame.Finv(bc_w[:2]), float)
                # Center divider spans canonical Y in [-0.17, +0.13], height 0.050 m
                if abs(float(bc_c[0])) <= 0.085 and -0.21 <= float(bc_c[1]) <= 0.17:
                    bz = float(bmn[2])
                    if bz > self.stats["d25_max_vessel_z_at_x0"]:
                        self.stats["d25_max_vessel_z_at_x0"] = round(bz, 4)
                    if bz >= 0.040:
                        self.stats["d25_crossed_over_divider"] = True
                if not getattr(t, "is_pot", False):
                    if self._d25_cup_base is not None:
                        c_up = _up_cos(sc, self._d25_cup_base["path"], self._d25_cup_base["up_local"])
                        if c_up is not None:
                            self.stats["d25_min_cup_cos"] = min(self.stats["d25_min_cup_cos"], round(c_up, 4))
                            self._streak(
                                "d25_cup_tip", c_up < 0.78, 3,
                                "D25_cup_tipped_mid_carry", f"cup cos={c_up:.3f} < 0.78 at t={sc.t}",
                            )
                    if tray_p:
                        for nm, item in (("cup", getattr(t, "cup", None)), ("food", getattr(t, "food", None))):
                            if item is None:
                                continue
                            imn, imx = _aabb(sc, item)
                            if imn is None:
                                continue
                            ic = 0.5 * (imn + imx)
                            out_xy = not _inside_obb_xy(sc, ic, tray_p, shrink=-0.035)
                            below_lifted = (float(bmn[2]) > 0.025 and float(imn[2]) < float(bmn[2]) - 0.006)
                            self._streak(
                                f"d25_spill_{nm}", out_xy or below_lifted, 3,
                                "D25_spilled_off_tray",
                                f"{nm}: out_xy={out_xy} below_lifted={below_lifted} tray_z={bmn[2]:.3f} item_z={imn[2]:.3f} at t={sc.t}",
                            )
                else:
                    # Pot mode: lid must stay on/with pot until pot has crossed the divider
                    lid = getattr(t, "lid", None)
                    if lid is not None and not self.stats["d25_crossed_over_divider"] and float(bc_c[0]) < -0.02:
                        lmn, lmx = _aabb(sc, lid)
                        if lmn is not None:
                            lc = 0.5 * (lmn + lmx)
                            d_lp = float(np.linalg.norm(lc[:2] - bc_w[:2]))
                            self._streak(
                                "d25_early_lid", d_lp > 0.14, 3,
                                "D25_lid_removed_before_carry",
                                f"lid separated {d_lp:.3f}m from pot while pot_x={bc_c[0]:.3f}m at t={sc.t}",
                            )

        elif self.tname == "D28_bimanual_handover":
            item = getattr(t, "item", None)
            imn, imx = _aabb(sc, item) if item is not None else (None, None)
            if imn is not None:
                ic_w = 0.5 * (imn + imx)
                ic_c = np.asarray(sc.frame.Finv(ic_w[:2]), float)
                iz = float(imn[2])
                if getattr(t, "over_barrier", False):
                    if abs(float(ic_c[0])) <= 0.085 and abs(float(ic_c[1])) <= 0.17:
                        if iz > self.stats["d28_max_z_at_x0"]:
                            self.stats["d28_max_z_at_x0"] = round(iz, 4)
                        if iz >= 0.085:
                            self.stats["d28_barrier_cleared"] = True
                if iz >= 0.030:
                    grippers = getattr(sc, "grippers", {}) or {}
                    dl = dr = 9.9
                    if "left" in grippers:
                        try:
                            dl = _dist_pt_to_aabb(np.asarray(grippers["left"].tip(), float), imn, imx)
                        except Exception:
                            pass
                    if "right" in grippers:
                        try:
                            dr = _dist_pt_to_aabb(np.asarray(grippers["right"].tip(), float), imn, imx)
                        except Exception:
                            pass
                    if dl <= 0.085:
                        self.stats["d28_left_held_air"] = True
                    if dr <= 0.085:
                        self.stats["d28_right_held_air"] = True
                    if dl <= 0.095 and dr <= 0.095:
                        self.stats["d28_bilateral_air"] = True

        elif self.tname == "D32_bimanual_pitcher_pour":
            bowl = getattr(t, "bowl", None)
            cup = getattr(t, "cup", None)
            bmn, bmx = _aabb(sc, bowl) if bowl is not None else (None, None)
            cmn, cmx = _aabb(sc, cup) if cup is not None else (None, None)
            if bmn is not None and cmn is not None:
                bc = 0.5 * (bmn + bmx)
                cc = 0.5 * (cmn + cmx)
                d_cb = float(np.linalg.norm(cc[:2] - bc[:2]))
                if self._d32_cup_base is not None:
                    c_up = _up_cos(sc, self._d32_cup_base["path"], self._d32_cup_base["up_local"])
                    if c_up is not None and d_cb <= 0.24 and float(cmn[2]) >= 0.035:
                        if c_up < self.stats["d32_min_cup_cos_near_bowl"]:
                            self.stats["d32_min_cup_cos_near_bowl"] = round(c_up, 4)
                        if c_up <= 0.78:
                            self.stats["d32_cup_poured"] = True
                if getattr(t, "lidded", False) and getattr(t, "lid", None) is not None:
                    if not self.stats["d32_lid_removed_clear"]:
                        lmn, lmx = _aabb(sc, t.lid)
                        if lmn is not None:
                            lc = 0.5 * (lmn + lmx)
                            d_xy = float(np.linalg.norm(lc[:2] - bc[:2]))
                            if d_xy >= 0.075 or float(lmn[2]) >= float(bmx[2]) + 0.040:
                                self.stats["d32_lid_removed_clear"] = True
                                if not self.stats["d32_cup_poured"]:
                                    self.stats["d32_lid_removed_before_pour"] = True

        elif self.tname == "D33_bimanual_sweep_dustpan":
            bh = float(getattr(t, "block_h", 0.0)) if getattr(t, "elevated", False) else 0.0
            z_sust = bh + 0.038
            z_inst = bh + 0.055
            for idx_c, c in enumerate(getattr(t, "cubes", [])):
                cmn, _ = _aabb(sc, c)
                if cmn is None:
                    continue
                cz = float(cmn[2])
                if cz > self.stats["d33_max_cube_bot_z"]:
                    self.stats["d33_max_cube_bot_z"] = round(cz, 4)
                if cz > z_inst:
                    self._flag(
                        "D33_debris_hand_lifted_too_high",
                        f"cube{idx_c} min_z={cz:.3f}m > {z_inst:.3f}m at t={sc.t}",
                    )
                self._streak(
                    f"d33_c{idx_c}", cz > z_sust, 3,
                    "D33_debris_hand_lifted_too_high",
                    f"cube{idx_c} min_z={cz:.3f}m > {z_sust:.3f}m sustained at t={sc.t}",
                )
            if self._d33_swp_xy0 is not None and getattr(t, "sweeper", None) is not None:
                smn, smx = _aabb(sc, t.sweeper)
                if smn is not None:
                    disp_xy = float(np.linalg.norm((0.5 * (smn + smx))[:2] - self._d33_swp_xy0))
                    if disp_xy > self.stats["d33_max_sweeper_xy_disp"]:
                        self.stats["d33_max_sweeper_xy_disp"] = round(disp_xy, 4)
            if getattr(t, "elevated", False) and getattr(t, "pan", None) is not None:
                pmn, _ = _aabb(sc, t.pan)
                if pmn is not None:
                    pz = float(pmn[2])
                    if pz > self.stats["d33_max_pan_bot_z"]:
                        self.stats["d33_max_pan_bot_z"] = round(pz, 4)
                    if pz >= 0.012:
                        self.stats["d33_pan_lifted"] = True

    def evaluate_strict(self, sc, raw_res):
        """Pure terminal evaluation: returns (violations_list, strict_failed_list, diag_dict)."""
        violations = [f"{k}: {v}" for k, v in self.violations.items()]
        strict_failed = []
        diag = dict(self.stats)
        diag["monitor_samples"] = self.samples
        if self.missing_fixtures:
            strict_failed.append(f"fixture_baseline_missing:{','.join(self.missing_fixtures)}")

        # A. Task-specific required process milestones (evaluated cleanly regardless of raw_res)
        if self.tname == "H28_toolbox_unlatch_open":
            if not self.stats.get("h28_clasp_opened", False):
                violations.append(
                    f"H28_clasp_never_unlatched: max_lock={self.stats.get('h28_max_lock_deg', 0.0):.1f}deg < 10.0deg"
                )

        if self.tname == "D25_bimanual_tray_carry":
            if not self.stats.get("d25_crossed_over_divider", False):
                violations.append(
                    f"D25_did_not_lift_over_divider: max_vessel_z_at_x0={self.stats.get('d25_max_vessel_z_at_x0', 0.0):.3f}m < 0.040m"
                )

        if self.tname == "D28_bimanual_handover":
            if getattr(self.task, "over_barrier", False) and not self.stats.get("d28_barrier_cleared", False):
                violations.append(
                    f"D28_did_not_clear_barrier: max_z_at_x0={self.stats.get('d28_max_z_at_x0', 0.0):.3f}m < 0.085m"
                )
            if not (self.stats.get("d28_left_held_air", False) and self.stats.get("d28_right_held_air", False)):
                violations.append(
                    f"D28_no_airborne_bimanual_handover: left_air={self.stats.get('d28_left_held_air')} right_air={self.stats.get('d28_right_held_air')}"
                )

        if self.tname == "D32_bimanual_pitcher_pour":
            if not self.stats.get("d32_cup_poured", False):
                violations.append(
                    f"D32_cup_never_poured: min_cup_cos_near_bowl={self.stats.get('d32_min_cup_cos_near_bowl', 1.0):.3f} > 0.78"
                )
            if getattr(self.task, "lidded", False) and getattr(self.task, "lid", None) is not None:
                if not self.stats.get("d32_lid_removed_clear", False):
                    violations.append("D32_lid_never_removed: lid never moved clear of pot")

        if self.tname == "D33_bimanual_sweep_dustpan":
            disp_xy = float(self.stats.get("d33_max_sweeper_xy_disp", 0.0))
            if self._d33_swp_xy0 is not None and disp_xy < 0.055:
                violations.append(f"D33_broom_not_swept: max_sweeper_xy_disp={disp_xy:.3f}m < 0.055m")
            if getattr(self.task, "elevated", False) and not self.stats.get("d33_pan_lifted", False):
                violations.append(
                    f"D33_pan_never_lifted: max_pan_bot_z={self.stats.get('d33_max_pan_bot_z', 0.0):.3f}m"
                )

        # B. Terminal stationary fixture XY drift and Z-axis yaw-spin checks
        fx_diag = {}
        for fx in self.fixtures:
            lbl = fx["label"]
            mn, mx = _aabb(sc, fx["path"])
            if mn is None:
                strict_failed.append(f"fixture_invalid:{lbl}")
                continue
            ctr_w = 0.5 * (mn + mx)
            ctr_c = np.asarray(sc.frame.Finv(ctr_w[:2]), float)
            xy_d = float(np.linalg.norm(ctr_c - fx["ctr_c0"]))
            yaw_d = _yaw_drift_deg(sc, fx["path"], fx["h_idx"], fx["fwd0"])
            fx_diag[lbl] = {"xy_m": round(xy_d, 4), "yaw_deg": round(yaw_d, 1) if yaw_d is not None else None}
            max_xy = fx["max_xy"]
            max_yaw = fx["max_yaw"]
            if max_xy is not None and xy_d > max_xy:
                strict_failed.append(f"fixture_xy_drift:{lbl}:{xy_d:.3f}m>{max_xy:.3f}m")
            if max_yaw is not None:
                if yaw_d is None:
                    strict_failed.append(f"fixture_yaw_invalid:{lbl}")
                elif yaw_d > max_yaw:
                    strict_failed.append(f"fixture_yaw_spin:{lbl}:{yaw_d:.1f}deg>{max_yaw:.1f}deg")
        if fx_diag:
            diag["fixtures"] = fx_diag

        # C. Split terminal gripper_clear: padded on movable leaves/items, penetration-only on carcasses
        mov_targets, carc_targets = _articulated_clearance_split(self.task, sc)
        if mov_targets:
            mov_clr = bool(es.gripper_clear(sc, mov_targets, pad_xy=0.012, pad_z_lo=0.008, pad_z_hi=0.005))
            diag["movable_gripper_clear"] = mov_clr
            if not mov_clr:
                strict_failed.append(f"gripper_not_clear_movable:{self.tname}")
        if carc_targets:
            carc_clr = bool(es.gripper_clear(sc, carc_targets, pad_xy=0.0, pad_z_lo=0.0, pad_z_hi=-0.005))
            diag["carcass_gripper_clear"] = carc_clr
            if not carc_clr:
                strict_failed.append(f"gripper_inside_carcass:{self.tname}")

        # D. D27 pack_mode strict interior cavity & non-crushed item check
        if self.tname == "D27_bimanual_carton_unpack" and getattr(self.task, "pack_mode", False):
            item = getattr(self.task, "item", None)
            body_p = getattr(self.task, "body_prim", None)
            if item is not None and body_p:
                imn, imx = _aabb(sc, item)
                bmn, bmx = _aabb(sc, body_p)
                if imn is None or bmn is None:
                    strict_failed.append("D27_pack_invalid_aabb")
                else:
                    ic = 0.5 * (imn + imx)
                    in_strict = _inside_obb_xy(sc, ic, body_p, shrink=0.004)
                    # Note: calibrated floor clearance (flat medicine_c04 box vs crushed under edge at z=0.0091)
                    z_floor_ok = float(imn[2]) >= float(bmn[2]) - 0.003 and float(ic[2]) >= float(bmn[2]) + 0.003
                    diag["d27_pack_strict_xy"] = in_strict
                    diag["d27_pack_ic_z"] = round(float(ic[2]), 4)
                    if not in_strict:
                        strict_failed.append("D27_pack_item_outside_strict_cavity")
                    if not z_floor_ok:
                        strict_failed.append(f"D27_pack_item_crushed_or_flat:ic_z={ic[2]:.4f}")

        return violations, strict_failed, diag


def attach_monitor(sc, task):
    """Create and attach a fresh ProcessMonitor AFTER reset() settling."""
    mon = ProcessMonitor(sc, task)
    sc._process_monitor = mon
    return mon


def finalize_check(task, sc, raw_res):
    """Idempotent, fail-closed gate applying real-time process violations and strict terminal checks."""
    out = dict(raw_res) if isinstance(raw_res, dict) else {"success": False, "score": 0.0}
    raw_score = float(out.get("raw_score", out.get("score", 0.0)))
    out["raw_score"] = round(raw_score, 4)

    mon = getattr(sc, "_process_monitor", None)
    if mon is None or getattr(mon, "task", None) is not task:
        out["process_violations"] = []
        out["strict_failed"] = ["monitor_missing_or_mismatched"]
        out["process_diag"] = {"monitor_samples": 0}
        if out.get("success"):
            out["raw_success_overridden"] = True
        out["success"] = False
        out["score"] = 0.0
        return out

    violations, strict_failed, diag = mon.evaluate_strict(sc, out)
    out["process_violations"] = violations
    out["strict_failed"] = strict_failed
    out["process_diag"] = diag
    if violations:
        if out.get("success"):
            out["raw_success_overridden"] = True
        out["success"] = False
        out["score"] = 0.0
    elif strict_failed:
        if out.get("success"):
            out["raw_success_overridden"] = True
        out["success"] = False
        out["score"] = round(raw_score * 0.5, 4)
    return out
