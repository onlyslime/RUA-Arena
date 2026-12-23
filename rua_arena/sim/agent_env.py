"""RoboGeneralize agent environment server (one Isaac Sim process, one episode at a time).

The agent sees only: RGB images and per-pixel depth (through `locate` / `camera_info`), the natural-language
instruction, and its own end-effector poses / finger opening / joint tracking status. It acts only through
end-effector pose targets, gripper commands, compliance scaling and arm parking. Task identity, object names
and simulator state are never returned. `check` (task score) is called by the harness after the episode and
is not exposed as an agent tool.

Camera views (aligned with RoboDojo multi-view convention, no fixed top camera):
  - Single-arm task (arms = ["right"]):          ["front", "right_wrist"]  (2 views)
  - Dual-arm task   (arms = ["right", "left"]):  ["front", "left_wrist", "right_wrist"]  (3 views)

python agent_env.py --port 18810 --gpu 6
HTTP POST JSON:
  /reset {task, variant, seed, scene?, instruction?, layout_hash?, step_budget?}
  /look {include_depth?}
  /camera_info {}
  /locate {camera, u, v}
  /move {arm, x, y, z, roll?, pitch?, yaw?, speed?, compliance?}
  /gripper {arm, command, width_cm?}
  /set_compliance {arm, scale}
  /park {arm}
  /check {}
  /close {}
"""
import argparse
from pathlib import Path
import base64
import io
import json
import math
import os
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=18810)
ap.add_argument("--gpu", type=int, default=6)
args = ap.parse_args()

import sys as _sys  # Per-GPU isolated Kit cache/data in /dev/shm (prevents multi-GPU shaderdb/UJITSO Hydra crashes!)
_gpu_home = f"/dev/shm/e0home_g{args.gpu}_p{args.port}"
_sys.argv += [f"--/app/tokens/cache={_gpu_home}/kitcache", f"--/app/tokens/data={_gpu_home}/kitdata",
              f"--/UJITSO/datastore/localCachePath={_gpu_home}/kitcache/DerivedDataCache"]
os.environ["OPTIX_CACHE_PATH"] = f"{_gpu_home}/optixcache"   # /var/tmp is on the full root disk
os.makedirs(os.environ["OPTIX_CACHE_PATH"], exist_ok=True)
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 640, "height": 480,
                     "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False})
import carb  # noqa: E402
import omni.kit.app  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("omni.physx.fabric", False)
carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
for _k in ("/rtx/materialDb/syncLoads", "/rtx/hydra/materialSyncLoads", "/omni.kit.plugin/syncUsdLoads"):   # draw a mesh only once its material is compiled
    carb.settings.get_settings().set_bool(_k, True)   # (else renders can miss textured objects)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import evotable_sim as es  # noqa: E402
import l2_tasks  # noqa: E402
import reach  # noqa: E402
import process_monitor  # noqa: E402
import scene_styles  # noqa: E402

E = os.environ.get("RUA_ASSETS_ROOT", str(Path(__file__).resolve().parents[2] / "assets"))


def _resolve_asset_path(raw: str) -> str:
    p = raw.strip()
    return str(Path(E) / p) if not os.path.isabs(p) else p


ASSETS = {
    ln.split("\t")[1]: _resolve_asset_path(ln.rstrip("\n").split("\t")[2])
    for ln in open(f"{E}/e0/all.tsv", encoding="utf-8")
    if ln.strip() and len(ln.split("\t")) >= 3
}

# Natural-language instructions (level I1, the task card wording). No task ids are shown to the agent.
INSTRUCTIONS = {
    "D2_notebook_from_stack": "Get the bottom notebook out from under that stack without knocking the stack over.",
    "D3_spring_drawer": "Put the small thing on the table into the second drawer from the top of the drawer unit. "
                        "The drawer closes by itself as soon as it is let go.",
    "H05_laptop_space": "I'm going to work here for a while.",
}
# agent action budget per episode (move / gripper / park calls); about 3x the scripted oracle's motion count
BUDGETS = {"H01_lamp_on_book": 30, "H04_child_safety": 80, "H06_restore_photo": 60, "H07_pencils_by_card": 80,
           "D2_notebook_from_stack": 40, "D3_spring_drawer": 40, "D5_fold_glasses": 50, "H05_laptop_space": 60,
           "H08_cafe_tray_serve": 40, "H09_category_sort": 60, "D6_bimanual_tray_serve": 60, "D1_carton_take_out": 60,
           "H10_stack_tower": 50, "H11_plate_meal_serve": 50, "D7_bimanual_bin_sort": 70, "D8_bimanual_tower_relay": 50}
DEFAULT_BUDGET = 60
# v5.0: Single-arm robots (Franka / UR5e) use their natural centered forward-facing home_q (LIBERO style)
# because SINGLE_FRONT_CAM looks from the opposite (+Y) side facing the robot — zero occlusion and clean wrist views!
START_Q = {}

# Third-person overview cameras (RealSense D435-like ~70 deg HFOV: focal 15 mm, aperture 20.955 mm):
# - Single-arm (Franka / UR5e): LIBERO-style agentview on the +Y side facing the robot & entire tabletop cleanly.
# - Dual-arm   (ARX X5 / YAM):  RoboDojo/ALOHA head view centered between the two arms on the -Y side looking +Y.
SINGLE_FRONT_CAM = {"pos": (0.0, 0.66, 0.87), "look": (0.0, -0.09, 0.10),
                    "focal": 15.0, "hap": 20.955, "clip": (0.01, 100.0)}
DUAL_FRONT_CAM = {"pos": (0.0, -0.48, 0.84), "look": (0.0, 0.05, 0.02),
                  "focal": 12.8, "hap": 20.955, "clip": (0.01, 100.0)}
FRONT_CAM = DUAL_FRONT_CAM
# Backwards-compatible alias for static callers (e.g. view_check.py)
CAMS = {"front": (FRONT_CAM["pos"], FRONT_CAM["look"])}
# Wrist camera lens (matches RoboDojo D435 template: focal 13 mm, horizontal_aperture 20.955 mm)
WRIST_CAM = {"focal": 13.0, "hap": 20.955, "clip": (0.01, 10.0),
             "back_from_tip": 0.115, "side_offset": 0.068, "look_ahead": 0.070}
# Per-robot wrist camera tuning (visually verified on all 4 embodiments: zero housing/forearm occlusion, dorsal mount)
WRIST_OVERRIDES = {
    # v5.9: All 4 robots unified right-side-up dorsal mount (right(X)=+X, UP>0, zero housing occlusion)
    "franka": {"side_sign":  1.0, "back_from_tip": 0.068, "side_offset": 0.068, "look_ahead": 0.070},
    "ur5e":   {"side_sign":  1.0, "back_from_tip": 0.095, "side_offset": 0.068, "look_ahead": 0.070},
    "x5":     {"side_sign": -1.0, "back_from_tip": 0.058, "side_offset": 0.058, "look_ahead": 0.095},
    "yam":    {"side_sign":  1.0, "back_from_tip": 0.095, "side_offset": 0.072, "look_ahead": 0.085},
}

W, H = 640, 480
LIMITS = ((-0.7, 0.7), (-0.5, 0.5), (-0.005, 0.6))
HOME = {"right": (0.30, -0.40, 0.35), "left": (-0.30, -0.40, 0.35)}


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _look_at_matrix(pos, target, up_hint):
    """4x4 USD row-vector transform placing a UsdGeom.Camera at `pos`, looking at `target` (-Z optical axis,
    +X right, +Y up). Row 3 is translation; rows 0..2 are local X, Y, Z expressed in parent/world frame."""
    from pxr import Gf
    pos = np.asarray(pos, float)
    fwd = _unit(np.asarray(target, float) - pos)
    z_cam = -fwd
    up = np.asarray(up_hint, float)
    up = up - float(np.dot(up, fwd)) * fwd
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 1.0, 0.0]) if abs(fwd[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        up = up - float(np.dot(up, fwd)) * fwd
    y_cam = _unit(up)
    x_cam = _unit(np.cross(fwd, y_cam))
    y_cam = _unit(np.cross(z_cam, x_cam))
    m = Gf.Matrix4d(1.0)
    m.SetRow3(0, Gf.Vec3d(*[float(v) for v in x_cam]))
    m.SetRow3(1, Gf.Vec3d(*[float(v) for v in y_cam]))
    m.SetRow3(2, Gf.Vec3d(*[float(v) for v in z_cam]))
    m.SetRow3(3, Gf.Vec3d(*[float(v) for v in pos]))
    return m


def _define_camera(st, prim_path, local_mat, focal, hap, clip):
    from pxr import Gf, UsdGeom
    cam = UsdGeom.Camera.Define(st, prim_path)
    cam.CreateFocalLengthAttr(float(focal))
    cam.CreateHorizontalApertureAttr(float(hap))
    cam.CreateVerticalApertureAttr(float(hap) * H / W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(float(clip[0]), float(clip[1])))
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(local_mat)
    return cam.GetPath().pathString


def _wrist_mount_spec(g):
    """Return (parent_prim_path, local_matrix) mounting a wrist camera on gripper/arm `g`.
    Uses each robot's canonical (approach, close_axis, tip_offset) so Franka, UR5e, X5, YAM and floating
    grippers all share identical wrist-camera framing (fingertips at bottom left/right, workspace centered)."""
    arm = getattr(g, "active", None) or g
    if hasattr(arm, "flange_path"):
        sp = arm.spec
        robot_key = next((k for k, v in __import__("robot_arm").ROBOTS.items() if v is sp), "")
        ov = WRIST_OVERRIDES.get(robot_key, {})
        parent = arm.flange_path
        a = _unit(sp["approach"])
        c = _unit(sp["close_axis"])
        tip_dist = float(np.dot(sp["tip_offset"], a))
    else:
        ov = {}
        parent = f"{arm.root}/palm"
        a = np.array([0.0, 0.0, -1.0])
        c = np.array([0.0, 1.0, 0.0])
        tip_dist = 0.095
    side_sign = float(ov.get("side_sign", 1.0))
    back = float(ov.get("back_from_tip", WRIST_CAM["back_from_tip"]))
    side = float(ov.get("side_offset", WRIST_CAM["side_offset"]))
    ahead = float(ov.get("look_ahead", WRIST_CAM["look_ahead"]))
    n = side_sign * _unit(np.cross(c, a))
    p_cam = (tip_dist - back) * a + side * n
    p_target = (tip_dist + ahead) * a
    return parent, _look_at_matrix(p_cam, p_target, up_hint=n)


class Env:
    def __init__(self):
        self.sc = es.Scene(app)
        self.task = None
        self.cams = {}
        self.arms = []
        self.last = {}
        self._episode_ready = False

    # ------------------------------------------------------------------ cameras
    def _clear_cams(self):
        for c in self.cams.values():
            for k in ("rgb", "depth", "seg"):
                try:
                    c[k].detach([c["rp"]])
                except Exception:
                    pass
            try:
                c["rp"].destroy()
            except Exception:
                pass
        self.cams = {}
        self.last = {}

    def _attach_cam(self, name, prim_path):
        import omni.replicator.core as rep
        rp = rep.create.render_product(prim_path, (W, H))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation_fast")   # visibility check only
        rgb.attach(rp)
        dep.attach(rp)
        seg.attach(rp)
        self.cams[name] = {"rgb": rgb, "depth": dep, "seg": seg, "rp": rp, "prim_path": prim_path}

    def _make_cams(self, include_wrists=True):
        import zlib
        from pxr import UsdGeom
        self._clear_cams()
        st = self.sc.st
        UsdGeom.Xform.Define(st, "/World/Cameras")
        cam_cfg = SINGLE_FRONT_CAM if len(self.arms) == 1 else DUAL_FRONT_CAM
        f_pos = np.array(cam_cfg["pos"], dtype=float)
        f_look = np.array(cam_cfg["look"], dtype=float)
        # v3.1+: Deterministic camera extrinsic perturbation on held-out rooms (G-Scene & G-All)
        # Forces live /camera_info pinhole projection and breaks hardcoded Dev pixel-region shortcuts.
        sc_name = getattr(self, "scene", "none")
        if sc_name not in ("dev_wood", "none"):
            cseed = (int(getattr(self, "seed", 0)) * 1000003 + zlib.crc32(sc_name.encode("utf-8"))) & 0xFFFFFFFF
            crng = np.random.default_rng(cseed)
            f_pos = f_pos + np.array([
                float(crng.uniform(-0.045, 0.045)),
                float(crng.uniform(-0.040, 0.040)),
                float(crng.uniform(-0.045, 0.045)),
            ])
            f_look = f_look + np.array([
                float(crng.uniform(-0.035, 0.035)),
                float(crng.uniform(-0.030, 0.030)),
                float(crng.uniform(-0.025, 0.025)),
            ])
        front_mat = _look_at_matrix(f_pos, f_look, (0.0, 0.0, 1.0))
        front_path = _define_camera(st, "/World/Cameras/front", front_mat,
                                    cam_cfg["focal"], cam_cfg["hap"], cam_cfg["clip"])
        self._attach_cam("front", front_path)
        if include_wrists:
            # Ordered deterministically: left_wrist (if dual), right_wrist
            wrist_order = [a for a in ("left", "right") if a in self.arms]
            for a in wrist_order:
                g = self.sc.grippers[a]
                parent, local_mat = _wrist_mount_spec(g)
                cam_path = _define_camera(st, f"{parent}/wrist_cam", local_mat,
                                          WRIST_CAM["focal"], WRIST_CAM["hap"], WRIST_CAM["clip"])
                self._attach_cam(f"{a}_wrist", cam_path)

    def _warm_up(self, timeout=180.0, check_robots=True):
        """Before the first image of an episode: wait until the stage reports every file loaded, then render
        16 frames. With several Isaac processes reading assets from the shared disk, an image taken after a
        few frames can show the table without the task objects (seen in instr_check renders, 2026-11-22)."""
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.usd
        ctx, t0, ok = omni.usd.get_context(), time.time(), 0
        while time.time() - t0 < timeout and ok < 10:
            _, done, total = ctx.get_stage_loading_status()
            ok = ok + 1 if done >= total else 0
            omni.kit.app.get_app().update()
        for _ in range(16):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=False, delta_time=0.0)
        # every task object must have pixels in at least one camera (and front overview). On GPUs shared with
        # other heavy jobs the renderer was seen to leave textured objects out of the image for a whole process;
        # an episode must never start on such a scene, so it fails here and is re-run, never scored.
        for _ in range(4):
            unseen = self._unseen(check_robots=check_robots)
            if not unseen:
                return
            for _ in range(30):
                rep.orchestrator.step(rt_subframes=4, pause_timeline=False, delta_time=0.0)
        unseen = self._unseen(check_robots=check_robots)
        if not unseen:
            return
        # Allowlist objects that genuinely start occluded inside closed containers/under covers.
        # Any non-allowlisted USD task asset missing from segmentation indicates a cold Hydra render-drop!
        _OCCLUDED_ALLOW = {
            ("H17_unstack_uncover", "dev"): {"food"},
            ("H17_unstack_uncover", "obj"): {"food"},
            ("H21_breadbox_store", "task"): {"item"},
            ("H21_breadbox_store", "all"): {"item"},
            ("H27_multi_drawer_sort", "task"): {"item"},
            ("H27_multi_drawer_sort", "all"): {"item"},
            ("H28_toolbox_unlatch_open", "task"): {"item"},
            ("H28_toolbox_unlatch_open", "all"): {"item"},
            ("D23_double_door_cabinet", "task"): {"item"},
            ("D23_double_door_cabinet", "all"): {"item"},
            ("D24_sliding_door_cabinet", "dev"): {"item"},
            ("D24_sliding_door_cabinet", "obj"): {"item"},
            ("D27_bimanual_carton_unpack", "dev"): {"item"},
            ("D27_bimanual_carton_unpack", "obj"): {"item"},
            ("D31_drawer_kit_bimanual", "task"): {"left_item", "right_item"},
            ("D31_drawer_kit_bimanual", "all"): {"left_item", "right_item"},
            ("D32_bimanual_pitcher_pour", "dev"): {"marble0", "marble1", "start_coaster"},
            ("D32_bimanual_pitcher_pour", "obj"): {"marble0", "marble1", "start_coaster"},
            ("D32_bimanual_pitcher_pour", "task"): {"marble0", "marble1", "start_coaster"},
            ("D32_bimanual_pitcher_pour", "all"): {"marble0", "marble1", "start_coaster"},
            ("H05_laptop_space", "task"): {"work_mat"},
            ("H05_laptop_space", "all"): {"work_mat"},
            ("D3_spring_drawer", "obj"): {"i0"},
        }
        missing_robots = [n for n in unseen if n.startswith("__robot_")]
        if missing_robots:
            raise RuntimeError(f"RENDER_INCOMPLETE: robot arm mesh(es) not drawn in front camera: {missing_robots}")
        obj_unseen = [n for n in unseen if not n.startswith("__robot_")]
        if not obj_unseen:
            return
        allow = _OCCLUDED_ALLOW.get((getattr(self, "name", ""), getattr(self, "variant", "")), set())
        n_task_objs = sum(1 for n in self.sc.objs if n not in self.sc.decor)
        # Check non-allowlisted real USD assets (procedural mats/coasters may sit under cups/containers)
        missing_usd = [
            n for n in obj_unseen
            if n not in allow and getattr(self.sc.objs.get(n), "usd", None)
        ]
        if (n_task_objs > 0 and len(obj_unseen) >= n_task_objs) or missing_usd:
            raise RuntimeError(f"RENDER_INCOMPLETE: task objects not drawn by the renderer: {missing_usd or obj_unseen}")
        print(f"   warm_up note: {len(obj_unseen)}/{n_task_objs} allowlisted/procedural objects not in seg labels at t=0: {obj_unseen}", flush=True)

    def _unseen(self, check_robots=True):
        roots = {n: o.root for n, o in self.sc.objs.items() if n not in self.sc.decor}
        seen = set()
        front_seen = set()
        for cname, c in self.cams.items():
            d = c["seg"].get_data()
            ids = set(np.unique(np.asarray(d["data"])).tolist())
            labels = {str(v) for k, v in d["info"]["idToLabels"].items() if int(k) in ids}
            seen.update(labels)
            if cname == "front":
                front_seen.update(labels)
        missing = [n for n, r in roots.items() if not any(p == r or p.startswith(r + "/") for p in seen)]
        if check_robots and "front" in self.cams:
            for a, g in getattr(self.sc, "grippers", {}).items():
                if g is None:
                    continue
                arm = getattr(g, "active", None) or g
                r_path = getattr(arm, "mount", None) or getattr(arm, "root", None)
                if r_path and not any(p == r_path or p.startswith(r_path + "/") for p in front_seen):
                    missing.append(f"__robot_{a}")
        return sorted(missing)

    def _render(self):
        import omni.replicator.core as rep
        for _ in range(6):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=False, delta_time=0.0)
        out = {}
        for name, c in self.cams.items():
            rgb = np.asarray(c["rgb"].get_data())[..., :3]
            depth = np.asarray(c["depth"].get_data()).astype(np.float32)
            out[name] = (rgb, depth)
        self.last = out
        return out

    def _intrinsics(self, name):
        """Live pinhole model + world transform of camera `name` (works for both static front and moving wrists)."""
        from pxr import UsdGeom
        if name not in self.cams:
            raise KeyError(f"unknown camera '{name}' (available: {list(self.cams)})")
        cam_prim = self.sc.st.GetPrimAtPath(self.cams[name]["prim_path"])
        if not cam_prim or not cam_prim.IsValid():
            raise RuntimeError(f"camera prim invalid: {self.cams[name]['prim_path']}")
        cam = UsdGeom.Camera(cam_prim)
        f = float(cam.GetFocalLengthAttr().Get())
        ha = float(cam.GetHorizontalApertureAttr().Get())
        va = float(cam.GetVerticalApertureAttr().Get() or (ha * H / W))
        fx = W * f / ha
        fy = H * f / va
        m = np.array(UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0), float)
        return fx, fy, m

    # ------------------------------------------------------------------ api
    def _build(self, task, variant, seed, scene):
        """The layout exactly as admission built it (l2_run.py): fixed scene and placement frame, robot-base
        keep-outs, then the task's seeded setup."""
        self.sc.reset()
        scene_styles.prepare(self.sc, scene, task, seed, variant=variant)
        for (kx, ky, kr) in reach.keep_out(reach.task_class(task)):
            self.sc.placed.append((np.array([kx - kr, ky - kr, 0.0]), np.array([kx + kr, ky + kr, 0.3])))
        self.task = l2_tasks.TASKS[task]()
        self.task.setup(self.sc, np.random.default_rng(seed), variant, ASSETS)

    def reset(self, task, variant, seed, scene="none", instruction=None, layout_hash=None, step_budget=None, robot=None, allow_evaluate=True, host_secret=None):
        """One episode. For a released layout pass its task, variant, task_seed, scene, instruction and
        layout_hash (public.json / hidden.json): the build is checked against the hash (LAYOUT_MISMATCH: the
        episode must not be scored). Without an instruction the task card wording (I0) is used.
        If `robot` is provided (e.g. 'ur5e' or 'yam' for G-Emb / G-All), switches embodiment cleanly.
        If `allow_evaluate` is False (Zero-Shot & Stage-2 OOD Test), `/check` and `/reset` reject agent calls without `host_secret`."""
        srv_secret = os.environ.get("RG_HOST_SECRET") or getattr(self, "_server_secret", None)
        req_secret = str(os.environ.get("RG_ALLOW_NO_SECRET", "")).lower() not in ("1", "true", "yes")
        if req_secret and not srv_secret:
            return {"error": "reset blocked: server host secret missing (fail-closed)"}
        if srv_secret:
            if str(host_secret or "") != str(srv_secret):
                return {"error": "reset is restricted to the benchmark host (invalid host_secret)"}
            self._server_secret = str(srv_secret)
        if task not in l2_tasks.TASKS:
            return {"error": f"unknown task '{task}'"}
        if variant not in ("dev", "obj", "task", "all"):
            return {"error": f"invalid variant '{variant}'"}
        if isinstance(seed, (bool, float)):
            return {"error": f"invalid non-integer seed {seed!r}"}
        try:
            seed_int = int(seed)
            if isinstance(seed, str) and str(seed_int) != seed.strip().lstrip("+"):
                return {"error": f"invalid seed {seed!r}"}
        except Exception:
            return {"error": f"invalid seed {seed!r}"}
        if scene not in (None, "none"):
            try:
                scene_styles._resolve(scene)
            except Exception as exc:
                return {"error": str(exc)}
        if step_budget is not None:
            if isinstance(step_budget, bool):
                return {"error": "step_budget must be positive"}
            try:
                sb_f = float(step_budget)
                if not math.isfinite(sb_f) or int(sb_f) <= 0:
                    return {"error": "step_budget must be positive"}
            except Exception:
                return {"error": "step_budget must be positive"}
        if isinstance(allow_evaluate, str):
            self.allow_evaluate = allow_evaluate.strip().lower() not in ("0", "false", "no", "")
        else:
            self.allow_evaluate = bool(allow_evaluate)
        self._host_secret = str(host_secret) if host_secret else getattr(self, "_server_secret", None)
        self._episode_ready = False
        self._clear_cams()
        if self.sc.sim is not None:
            self.sc.stop()
        if robot:
            es.Scene.ROBOT = str(robot)
            self.sc.ROBOT = str(robot)
        else:
            import reach as _reach_mod
            _def_rob = _reach_mod.CLASSES[_reach_mod.task_class(task)]["dev"]
            es.Scene.ROBOT = str(_def_rob)
            self.sc.ROBOT = str(_def_rob)
        seed = seed_int
        scene = "none" if scene is None else str(scene)
        self.name, self.variant, self.seed, self.scene = task, variant, seed, scene
        self.photo = None
        self._episode_ready = False
        _is_dual = bool(getattr(l2_tasks.TASKS[task], "dual", False))
        self.arms = ["right", "left"] if _is_dual else ["right"]
        if hasattr(l2_tasks.TASKS[task], "apply_photo"):   # photo task (H06): goal photo from the front overview camera
            self.sc._dual_task = _is_dual
            for _ptry in range(2):
                self._build(task, variant, seed, scene)
                self.task.apply_photo(self.sc)
                self.sc.start()
                self.sc.step(int(os.environ.get("EVOTABLE_SETTLE_STEPS", 1200)))
                self._make_cams(include_wrists=False)
                try:
                    self._warm_up(check_robots=False)
                    break
                except RuntimeError as _pwe:
                    if _ptry == 0 and "RENDER_INCOMPLETE" in str(_pwe):
                        self._clear_cams()
                        self.sc.stop()
                        continue
                    raise
            rgb, _ = self._render()["front"]
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            self.photo = base64.b64encode(buf.getvalue()).decode()
            self._clear_cams()
            self.sc.stop()
        self._episode_ready = False
        for _build_try in range(3):
            self._build(task, variant, seed, scene)
            got = es.layout_hash(es.layout_record(self.sc))
            if layout_hash and got != layout_hash:
                raise RuntimeError(f"LAYOUT_MISMATCH: built {got}, release {layout_hash}")
            self.layout_hash = got
            dual = bool(getattr(self.task, "dual", False))
            self.sc._dual_task = dual                       # as l2_run: one arm per hand on a dual robot
            self.arms = ["right", "left"] if dual else ["right"]
            for a in self.arms:
                self.sc.add_gripper(a, HOME[a])
            self.sc.start()
            if getattr(self.task, "after_start", None):
                self.task.after_start(self.sc)
            # let the scene come to rest before the agent's first image
            self.sc.step(int(os.environ.get("EVOTABLE_SETTLE_STEPS", 1200)))
            self.initial = self.task.check(self.sc)
            self._make_cams(include_wrists=True)
            try:
                self._warm_up()
                break
            except RuntimeError as _we:
                if _build_try < 2 and "RENDER_INCOMPLETE" in str(_we):
                    print(f"   [agent_env] cold Hydra render-drop ({_we}); auto-rebuilding stage ({_build_try + 1}/2)...", flush=True)
                    self._clear_cams()
                    if self.sc.sim is not None:
                        self.sc.stop()
                    continue
                raise
        process_monitor.attach_monitor(self.sc, self.task)
        self.steps = 0
        self.step_budget = int(step_budget or BUDGETS.get(task, DEFAULT_BUDGET))
        self.compliance = {a: 1.0 for a in self.arms}
        self.t0 = time.time()
        text = instruction or getattr(self.task, "INSTRUCTION", {}).get(variant) or INSTRUCTIONS.get(task, "")
        out = {"instruction": text, "arms": self.arms, "cameras": list(self.cams.keys()),
               "robot": es.Scene.ROBOT,
               "step_budget": self.step_budget, "state": self._state()}
        if self.photo:
            out["goal_photo"] = self.photo   # front overview of the target photo layout (PNG, base64)
        self._episode_ready = True
        return out

    def _state(self):
        st = {}
        for a in self.arms:
            g = self.sc.grippers[a]
            tip = g.tip()
            q = g.quat
            r = _quat_to_rpy(q)
            width = _opening(g)
            st[a] = {"x": round(float(tip[0]), 3), "y": round(float(tip[1]), 3), "z": round(float(tip[2]), 3),
                     "roll": round(r[0], 1), "pitch": round(r[1], 1), "yaw": round(r[2], 1),
                     "opening_cm": round(width * 100, 1),
                     "compliance": round(float(self.compliance.get(a, 1.0)), 2)}
        return st

    def camera_info(self):
        """Return live camera intrinsics and 4x4 camera-to-world matrices (row-vector USD convention and
        standard column-vector cam2world) for every active camera."""
        info = {}
        for name in self.cams:
            fx, fy, m = self._intrinsics(name)
            info[name] = {
                "width": W, "height": H,
                "fx": round(fx, 3), "fy": round(fy, 3), "cx": W / 2.0, "cy": H / 2.0,
                "cam_to_world_usd": np.round(m, 6).tolist(),
                "cam_to_world": np.round(m.T, 6).tolist(),
                "convention": "usd_opengl",
                "ray_formula": "d_cam=[(u-cx)/fx, -(v-cy)/fy, -1]; d_world=cam_to_world[:3,:3]@d_cam",
            }
        return {"cameras": info}

    def look(self, include_depth=False):
        # Server-side hard enforcement: strictly NO simulator depth maps.
        include_depth = False
        imgs = self._render()
        out = {}
        for name, (rgb, _depth) in imgs.items():
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            out[name] = base64.b64encode(buf.getvalue()).decode()
        return {
            "images": out,
            "cameras": list(self.cams.keys()),
            "width": W,
            "height": H,
            "state": self._state(),
            "steps": self.steps,
            "steps_used": self.steps,
            "step_budget": getattr(self, "step_budget", DEFAULT_BUDGET),
        }

    def locate(self, camera=None, u=None, v=None):
        return {"error": "locate is permanently disabled: strictly NO-DEPTH / NO-GT benchmark contract"}

    def set_compliance(self, arm, scale=None, compliance=None):
        """Scale an arm's joint impedance stiffness (0.05..1.0; 1.0 = nominal rigid, 0.1 = light compliant press).
        Matches ArmGripper.set_compliance used by dual-arm task oracles."""
        budget = int(getattr(self, "step_budget", DEFAULT_BUDGET))
        if self.steps >= budget:
            return {"error": f"step_budget exhausted ({self.steps}/{budget})", "steps_used": self.steps, "step_budget": budget}
        if arm not in self.arms:
            return {"error": f"no arm '{arm}'"}
        raw = scale if scale is not None else (compliance if compliance is not None else 1.0)
        raw_f = float(raw)
        if not math.isfinite(raw_f):
            return {"error": "compliance scale must be finite"}
        s = float(min(max(raw_f, 0.05), 1.0))
        g = self.sc.grippers[arm]
        if hasattr(g, "set_compliance"):
            g.set_compliance(s)
        self.compliance[arm] = s
        return {"state": self._state(), "steps_used": self.steps, "step_budget": budget}

    def park(self, arm=None):
        """Return `arm` (or all active arms if arm is None) to home pose, clearing the workspace/view."""
        budget = int(getattr(self, "step_budget", DEFAULT_BUDGET))
        if self.steps >= budget:
            return {"error": f"step_budget exhausted ({self.steps}/{budget})", "steps_used": self.steps, "step_budget": budget}
        targets = list(self.arms) if arm is None else [arm]
        for a in targets:
            if a not in self.arms:
                return {"error": f"no arm '{a}'"}
        for a in targets:
            if self.steps >= budget:
                return {"error": f"step_budget exhausted ({self.steps}/{budget})", "state": self._state(), "steps_used": self.steps, "step_budget": budget}
            g = self.sc.grippers[a]
            try:
                if hasattr(g, "park"):
                    g.park()
                else:
                    g.move(np.array(HOME[a], float), es.yaw_quat(0.0))
            finally:
                self.steps += 1
        return {"state": self._state(), "steps_used": self.steps, "step_budget": budget}

    def move(self, arm, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, speed=None, compliance=None):
        budget = int(getattr(self, "step_budget", DEFAULT_BUDGET))
        if self.steps >= budget:
            return {"error": f"step_budget exhausted ({self.steps}/{budget})", "steps_used": self.steps, "step_budget": budget}
        if arm not in self.arms:
            return {"error": f"no arm '{arm}'"}
        vals = [float(x), float(y), float(z), float(roll), float(pitch), float(yaw)]
        if speed is not None:
            vals.append(float(speed))
        if compliance is not None:
            vals.append(float(compliance))
        if not all(math.isfinite(v) for v in vals):
            return {"error": "move parameters must be finite numbers"}
        p = np.array([vals[0], vals[1], vals[2]], float)
        clipped = [min(max(p[k], LIMITS[k][0]), LIMITS[k][1]) for k in range(3)]
        q = es.yaw_quat(vals[5]) * es.quat_from_axis_angle((0, 1, 0), vals[4]) * es.quat_from_axis_angle((1, 0, 0), vals[3])
        g = self.sc.grippers[arm]
        try:
            if compliance is not None:
                s = float(min(max(float(compliance), 0.05), 1.0))
                if hasattr(g, "set_compliance"):
                    g.set_compliance(s)
                self.compliance[arm] = s
            if hasattr(g, "unpark"):   # first motion from the out-of-view start pose: through the home pose
                g.unpark()
            spd = 0.25 if speed is None else float(min(max(float(speed), 0.03), 0.35))
            g.move(np.array(clipped), q, speed=spd)
        finally:
            # Always charge accepted move attempt even on Unreachable so failed motions cannot bypass step_budget
            self.steps += 1
        out = {"state": self._state(), "steps_used": self.steps, "step_budget": budget}
        if hasattr(g, "last_track_err"):
            out["track_err_mm"] = round(float(g.last_track_err) * 1000.0, 1)
        if hasattr(g, "last_joint_err"):
            out["blocked"] = bool(g.last_joint_err > 10.0)
        if not np.allclose(clipped, p):
            out["note"] = "target clipped to the workspace"
        return out

    def gripper(self, arm, command, width_cm=None):
        budget = int(getattr(self, "step_budget", DEFAULT_BUDGET))
        if self.steps >= budget:
            return {"error": f"step_budget exhausted ({self.steps}/{budget})", "steps_used": self.steps, "step_budget": budget}
        if arm not in self.arms:
            return {"error": f"no arm '{arm}'"}
        if command not in ("open", "close"):
            return {"error": "command must be open or close"}
        w_m = None
        if width_cm is not None:
            w_f = float(width_cm)
            if not math.isfinite(w_f) or w_f < 0.0:
                return {"error": "width_cm must be a finite non-negative number"}
            w_m = w_f / 100.0
        g = self.sc.grippers[arm]
        try:
            if command == "open":
                g.open(90, width=w_m)
            else:
                g.close()
        finally:
            self.steps += 1
        return {"state": self._state(), "steps_used": self.steps, "step_budget": budget}

    def check(self, host_secret=None):
        expected = getattr(self, "_host_secret", None) or os.environ.get("RG_HOST_SECRET")
        is_host = bool(expected and str(host_secret or "") == str(expected))
        if not getattr(self, "allow_evaluate", True) and not is_host:
            return {"error": "evaluate/check is disabled during test episodes; verify completion visually from RGB cameras and state"}
        self.sc.step(240)  # let things settle before scoring
        r = self.task.check(self.sc)
        r = process_monitor.finalize_check(self.task, self.sc, r)
        if not is_host:
            # Strict anti-leak Dev feedback: binary completion only (NO subgoals, NO initial, NO task/scene/seed metadata)
            return {"task_complete": bool(r.get("success", False)), "steps": self.steps}
        return {"final": r, "initial": self.initial, "steps": self.steps, "sim_seconds": round(self.sc.t * es.DT, 1),
                "task": self.name, "variant": self.variant, "seed": self.seed, "scene": self.scene,
                "robot": es.Scene.ROBOT, "layout_hash": self.layout_hash}


def _opening(g):
    """Finger opening (m): real arms from the finger joints (linear between closed and open, as commanded);
    the floating hand from its finger bodies."""
    arm = getattr(g, "active", None) or g
    if hasattr(arm, "finger_positions"):
        sp = arm.spec
        o = np.array(sp["finger_open"], float)
        lim = np.array(sp.get("finger_limit", sp["finger_closed"]), float)
        frac = float(np.clip(np.mean((np.asarray(arm.finger_positions(), float) - lim) / (o - lim)), 0.0, 1.0))
        return frac * float(sp["max_width"])
    fl = np.array(es.world_mat(g.scene.st, f"{g.root}/fingerL").ExtractTranslation())
    fr = np.array(es.world_mat(g.scene.st, f"{g.root}/fingerR").ExtractTranslation())
    return max(0.0, float(np.linalg.norm(fl - fr)) - es.FINGER_T)


def _quat_to_rpy(q):
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    if abs(sinp) >= 1.0 - 2e-6:
        # Gimbal-lock branch (|pitch| >= 89.89 deg): lock yaw=0 and solve exact roll from R01, R11
        pitch = math.copysign(90.0, sinp)
        r01 = 2.0 * (x * y - w * z)
        r11 = 1.0 - 2.0 * (x * x + z * z)
        roll = math.degrees(math.atan2(math.copysign(1.0, sinp) * r01, r11))
        return roll, pitch, 0.0
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = math.degrees(math.asin(sinp))
    yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


ENV = Env()


ALLOWED_CMDS = frozenset({
    "ping", "state", "reset", "look", "camera_info", "move", "gripper", "set_compliance", "park", "check", "close",
})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        cmd = self.path.strip("/")
        body = None
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                self._send({"error": "request body must be a JSON object"})
                return
            if cmd not in ALLOWED_CMDS:
                self._send({"error": f"command '{cmd}' is not allowed"})
                return
            if cmd in ("ping", "state"):
                self._send({"ok": True, "steps": int(getattr(ENV, "steps", 0)), "steps_used": int(getattr(ENV, "steps", 0))})
                return
            if cmd == "close":
                srv_secret = os.environ.get("RG_HOST_SECRET") or getattr(ENV, "_server_secret", None)
                req_secret = str(os.environ.get("RG_ALLOW_NO_SECRET", "")).lower() not in ("1", "true", "yes")
                if (req_secret and not srv_secret) or (srv_secret and str(body.get("host_secret") or "") != str(srv_secret)):
                    self._send({"error": "close is restricted to the benchmark host"})
                    return
                res = {"ok": True}
                print(
                    f"[HTTP] /close allow_eval={getattr(ENV, 'allow_evaluate', None)} "
                    f"ready={getattr(ENV, '_episode_ready', False)} auth=ok keys=[] err=False",
                    flush=True,
                )
                self._send(res)
                ENV._clear_cams()
                ENV.sc.stop()
                raise SystemExit
            if cmd in ("look", "camera_info", "move", "gripper", "set_compliance", "park", "check") and not getattr(ENV, "_episode_ready", False):
                self._send({"error": "episode_not_ready: /reset has not committed a valid episode"})
                return
            fn = getattr(ENV, cmd)
            res = fn(**body)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            # Log traceback ONLY to server stderr; NEVER leak host file paths or source lines to HTTP callers!
            print(f"[agent_env error in /{cmd}] {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
            _srv_ex = os.environ.get("RG_HOST_SECRET") or getattr(ENV, "_server_secret", None)
            _got_ex = str(body.get("host_secret") or "") if isinstance(body, dict) else ""
            if _srv_ex and _got_ex == str(_srv_ex):
                res = {"error": f"{type(e).__name__}: {e}"}
            else:
                res = {"error": "internal_server_error"}
        if cmd not in ("ping", "state"):
            _srv_s = os.environ.get("RG_HOST_SECRET") or getattr(ENV, "_server_secret", None)
            _got_s = str(body.get("host_secret") or "") if isinstance(body, dict) else ""
            _auth = "ok" if (_srv_s and _got_s == str(_srv_s)) else ("bad" if _got_s else "none")
            _keys = sorted(k for k in body.keys() if k != "host_secret") if isinstance(body, dict) else []
            _err = bool(isinstance(res, dict) and res.get("error"))
            print(
                f"[HTTP] /{cmd} allow_eval={getattr(ENV, 'allow_evaluate', None)} "
                f"ready={getattr(ENV, '_episode_ready', False)} auth={_auth} keys={_keys} err={_err}",
                flush=True,
            )
        self._send(res)

    def _send(self, res):
        _cmd = self.path.strip("/")
        if _cmd not in ("ping", "state") and isinstance(res, dict) and res.get("error"):
            print(
                f"[HTTP-ERR] /{_cmd} allow_eval={getattr(ENV, 'allow_evaluate', None)} "
                f"ready={getattr(ENV, '_episode_ready', False)} err={str(res.get('error'))[:120]}",
                flush=True,
            )
        data = json.dumps(res, default=float).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


srv = HTTPServer(("127.0.0.1", args.port), Handler)
print(f"agent_env ready on {args.port}", flush=True)
try:
    srv.serve_forever()
except SystemExit:
    pass
app.close()
