"""Robot classes, mounts and reach regions for EvoTable layouts (stdlib + numpy; no simulator needed).

Every task belongs to a robot class: single-arm tasks are run by single-arm robots (Dev: Franka Panda,
held-out embodiment: UR5e), two-arm tasks by dual-arm robots (Dev: dual ARX X5, held-out embodiment: dual
I2RT YAM). A layout is generated once per (task, variant, seed, scene) and must be workable by every robot of
the task's class, so that Dev and embodiment-generalisation episodes share the same layouts:

  * every point where the task's scripted oracle needs the fingertips (its reach footprint, measured from
    oracle traces in the canonical layout frame, `reach/footprints.json`) must, after the layout's placement
    frame, lie inside the reach region of every robot of the class (`reach/<robot>.json`, from reach_map.py),
    with the arm that does that part of the task (either arm for single-arm tasks run on two arms);
  * no task object may start on a robot base that stands on the table (KEEP_OUT).
"""
import json
import os

try:
    import numpy as np
except ImportError:   # the class tables stay importable by stdlib-only tools (gen_jobs.py)
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))
REACH_DIR = os.path.join(HERE, "reach")

CLASSES = {"single": {"dev": "franka", "emb": "ur5e"}, "dual": {"dev": "x5", "emb": "yam"}}
DUAL_TASKS = {
    "D1_carton_take_out", "D2_notebook_from_stack", "D3_spring_drawer",
    "D4_pack_and_latch", "D5_pack_and_latch", "D5_fold_glasses",
    "D6_bimanual_tray_serve", "D7_bimanual_bin_sort", "D8_bimanual_tower_relay",
    "D9_bimanual_block_swap", "D10_bimanual_bridge_build", "D11_bimanual_push_align",
    "D12_bimanual_meal_prep", "D13_bimanual_shelf_sort", "D14_bimanual_peg_insert",
    "D15_bimanual_size_pyramid",
    "D16_bimanual_gift_pack", "D18_bimanual_book_press", "D19_bimanual_workshop_kit",
    "D20_bimanual_corridor_handoff", "D21_bimanual_counterweight", "D22_bimanual_pallet_pack",
    "D23_double_door_cabinet", "D24_sliding_door_cabinet", "D25_bimanual_tray_carry",
    "D26_bimanual_sleeve_slide", "D27_bimanual_carton_unpack", "D28_bimanual_handover",
    "D29_bimanual_swap_coasters", "D30_laptop_stabilize_open", "D31_drawer_kit_bimanual",
    "D32_bimanual_pitcher_pour",
    "D33_bimanual_sweep_dustpan", "D34_bimanual_dual_sort", "D35_bimanual_bar_reorient",
}

# arm bases (world x, y) and base yaw; the same mounting for both robots of a class
MOUNTS = {
    "franka": {"right": (0.0, -0.50)},
    "ur5e": {"right": (0.0, -0.50)},
    "x5": {"right": (0.25, -0.38), "left": (-0.25, -0.38)},
    "yam": {"right": (0.25, -0.38), "left": (-0.25, -0.38)},
}
BASE_RADIUS = {"franka": 0.11, "ur5e": 0.09, "x5": 0.07, "yam": 0.08}
KEEP_OUT_MARGIN = 0.05
TABLE_FRONT = -0.45


def task_class(task):
    return "dual" if task in DUAL_TASKS else "single"


def class_robots(cls):
    return list(CLASSES[cls].values())


def keep_out(cls, table_z=0.0):
    """World discs (x, y, r) that task objects may not start in: around every robot base whose footprint
    (plus margin) reaches over the table (front edge at y = TABLE_FRONT in every scene)."""
    out = []
    for robot in class_robots(cls):
        for (x, y) in MOUNTS[robot].values():
            r = BASE_RADIUS[robot] + KEEP_OUT_MARGIN
            if y + r > TABLE_FRONT:
                out.append((x, y, r))
    return out


_GRIDS = {}


def _grid(robot):
    if robot not in _GRIDS:
        d = json.load(open(os.path.join(REACH_DIR, f"{robot}.json")))
        _GRIDS[robot] = (np.array(d["xs"]), np.array(d["ys"]), {k: np.array(v, bool) for k, v in d["arms"].items()})
    return _GRIDS[robot]


def reachable(robot, pts, arm=None):
    """Bool per world point (x, y): inside the robot's reach region (all four surrounding grid cells
    reachable, i.e. one cell of erosion), by `arm` or, if None, by any arm."""
    xs, ys, arms = _grid(robot)
    pts = np.atleast_2d(np.asarray(pts, float))
    ix = np.clip(np.searchsorted(xs, pts[:, 0]) - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, pts[:, 1]) - 1, 0, len(ys) - 2)
    inside = (pts[:, 0] >= xs[0]) & (pts[:, 0] <= xs[-1]) & (pts[:, 1] >= ys[0]) & (pts[:, 1] <= ys[-1])
    ok = np.zeros(len(pts), bool)
    for name, g in arms.items():
        if arm is not None and name != arm:
            continue
        ok |= g[iy, ix] & g[iy + 1, ix] & g[iy, ix + 1] & g[iy + 1, ix + 1]
    return ok & inside


_FOOT = None


def footprint(task, variant=None):
    """{arm: (n, 2) canonical points} where the task's oracle puts the fingertips near the table: measured
    for (task, variant) from the class robots' oracle traces ("<task>:<variant>" in footprints.json), else
    the task's union over variants."""
    global _FOOT
    if _FOOT is None:
        p = os.path.join(REACH_DIR, "footprints.json")
        _FOOT = json.load(open(p)) if os.path.isfile(p) else {}
    d = _FOOT.get(f"{task}:{variant}") if variant else None
    if d is None:
        d = _FOOT.get(task)
    if not d:
        # Conservative default canonical footprint for v3 tasks not yet in footprints.json so held-out
        # rooms (kitchen, parlor, study) only sample reachable rotations/offsets for both paired robots.
        if task_class(task) == "dual":
            return {
                "left": np.array([[-0.30, -0.18], [-0.02, -0.18], [-0.30, 0.04], [-0.02, 0.04]], float),
                "right": np.array([[0.02, -0.18], [0.30, -0.18], [0.02, 0.04], [0.30, 0.04]], float),
            }
        return {
            "right": np.array([[-0.30, -0.20], [0.30, -0.20], [-0.30, 0.14], [0.30, 0.14], [0.0, 0.0]], float),
        }
    return {k: np.array(v, float) for k, v in d.items()}


_EXT = None


def table_extent(task, variant=None):
    """((x0, x1), (y0, y1)) canonical box that must lie on the table: every task object over its layout range
    and every point where the oracle puts or slides something on the table (table_extents.json, from
    make_footprints.py). None if not measured."""
    global _EXT
    if _EXT is None:
        p = os.path.join(REACH_DIR, "table_extents.json")
        _EXT = json.load(open(p)) if os.path.isfile(p) else {}
    e = _EXT.get(f"{task}:{variant}") if variant else None
    if e is None:
        e = _EXT.get(task)
    return (tuple(e["x"]), tuple(e["y"])) if e else None


def layout_reachable(task, frame, variant=None):
    """True if the task's reach footprint, placed by `frame`, is reachable by every robot of its class."""
    foot = footprint(task, variant)
    if not foot:
        return True
    cls = task_class(task)
    for robot in class_robots(cls):
        for arm, pts in foot.items():
            w = frame.F(pts)
            a = arm if (cls == "dual" and arm in MOUNTS[robot]) else None
            if not np.all(reachable(robot, w, a)):
                return False
    return True


def unreachable_points(task, frame, variant=None):
    """Diagnostics: {robot: [(arm, x, y), ...]} of footprint points out of reach."""
    out = {}
    cls = task_class(task)
    for robot in class_robots(cls):
        for arm, pts in footprint(task, variant).items():
            w = frame.F(pts)
            a = arm if (cls == "dual" and arm in MOUNTS[robot]) else None
            bad = w[~reachable(robot, w, a)]
            out.setdefault(robot, []).extend((arm, round(float(x), 2), round(float(y), 2)) for x, y in bad)
    return out
