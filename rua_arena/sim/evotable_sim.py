"""Core simulation helpers for EvoTable L2 task oracles (Isaac Sim 5.1, floating grippers).

The SimulationApp must be created by the caller before importing this module.
"""
import math
import time
import os
import sys

import numpy as np
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asset_patches  # noqa: E402

DT = 1.0 / 240.0
VIDEO_EVERY = int(os.environ.get("EVOTABLE_VIDEO_EVERY", 16))   # 15 fps of sim time
VIDEO_CAMS = (((0.0, -0.80, 0.70), (0.0, 0.05, 0.12)), ((0.0, -0.05, 1.3), (0.0, 0.0, 0.0)),   # agent_env.CAMS
              ((0.95, -0.95, 0.75), (0.0, 0.05, 0.05)))                                         # + a side view for review
TABLE_SIZE = (1.4, 0.9)          # table top extent (x, y) in metres, top surface at z = 0
FINGER_LEN, FINGER_T = 0.045, 0.010
MAX_OPEN, CLOSED = 0.0475, 0.006
GRIP_FORCE, DRIVE_K = 40.0, 4000.0
PALM_TO_TIP = 0.010 + FINGER_LEN


# ------------------------------------------------------------------ math
def quat_from_axis_angle(axis, deg):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    h = math.radians(deg) / 2
    return Gf.Quatd(math.cos(h), Gf.Vec3d(*(a * math.sin(h))))


def yaw_quat(yaw_deg):
    return quat_from_axis_angle((0, 0, 1), yaw_deg)


def rotate(q, v):
    return np.array(Gf.Rotation(q).TransformDir(Gf.Vec3d(*v)))


def world_mat(st, path):
    return UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(st.GetPrimAtPath(path))


def aabb(prim):
    c = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    r = c.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def obb(prim):
    """True live oriented box in prim's own frame: (centre_world, half_extents, 3x3 orthonormal axes cols).

    OpenUSD's ComputeUntransformedBound(prim) caches a world-aligned box with matrix L2W^-1, so
    multiplying by L2W cancels live rotation! Instead, compute the tight local bounds of all visible
    descendant geometry directly in prim's local frame via rel = M_leaf * M_prim^-1, then map back
    through prim's live local-to-world transform M_prim.
    """
    t_code = Usd.TimeCode.Default()
    xc = UsdGeom.XformCache(t_code)
    m = xc.GetLocalToWorldTransform(prim)
    m3 = np.array(m, dtype=float)[:3, :3]
    if abs(float(np.linalg.det(m3))) < 1e-12:
        w_mn = np.array([np.inf, np.inf, np.inf], dtype=float)
        w_mx = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
        w_found = False
        for gp in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if not gp.IsA(UsdGeom.Gprim):
                continue
            im = UsdGeom.Imageable(gp)
            if im.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            if im.ComputeVisibility(t_code) == UsdGeom.Tokens.invisible:
                continue
            wm = xc.GetLocalToWorldTransform(gp)
            pts_l = None
            if gp.IsA(UsdGeom.Mesh):
                raw_pts = UsdGeom.Mesh(gp).GetPointsAttr().Get(t_code)
                if raw_pts is not None and len(raw_pts) > 0:
                    pts_l = np.asarray(raw_pts, dtype=float)
            if pts_l is None:
                ext = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(gp), t_code) or UsdGeom.Boundable(gp).GetExtentAttr().Get(t_code)
                if ext is not None and len(ext) >= 2:
                    lo_e, hi_e = np.asarray(ext[0], float), np.asarray(ext[1], float)
                    if np.all(np.isfinite(lo_e)) and np.all(np.isfinite(hi_e)):
                        pts_l = np.array([[lo_e[0] if (i & 1) == 0 else hi_e[0], lo_e[1] if (i & 2) == 0 else hi_e[1], lo_e[2] if (i & 4) == 0 else hi_e[2]] for i in range(8)], dtype=float)
            if pts_l is not None and len(pts_l) > 0:
                wpts = np.array([np.array(wm.Transform(Gf.Vec3d(*q)), dtype=float) for q in pts_l], dtype=float)
                w_mn = np.minimum(w_mn, wpts.min(axis=0))
                w_mx = np.maximum(w_mx, wpts.max(axis=0))
                w_found = True
        if not w_found:
            return np.array(m.ExtractTranslation(), dtype=float), np.zeros(3, dtype=float), np.eye(3, dtype=float)
        return (w_mn + w_mx) * 0.5, np.maximum((w_mx - w_mn) * 0.5, 0.0), np.eye(3, dtype=float)
    m_inv = m.GetInverse()

    mn = np.array([np.inf, np.inf, np.inf], dtype=float)
    mx = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
    found = False

    def _accum_pts(pts_local, rel_mat):
        nonlocal mn, mx, found
        rm = np.array(rel_mat, dtype=float)
        p_in_p = pts_local @ rm[:3, :3] + rm[3, :3]
        mn = np.minimum(mn, p_in_p.min(axis=0))
        mx = np.maximum(mx, p_in_p.max(axis=0))
        found = True

    def _box_corners(lo, hi):
        return np.array([
            [lo[0] if (i & 1) == 0 else hi[0],
             lo[1] if (i & 2) == 0 else hi[1],
             lo[2] if (i & 4) == 0 else hi[2]]
            for i in range(8)
        ], dtype=float)

    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Gprim):
            continue
        img = UsdGeom.Imageable(p)
        purp = img.ComputePurpose()
        if purp not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        if img.ComputeVisibility(t_code) == UsdGeom.Tokens.invisible:
            continue
        rel = xc.GetLocalToWorldTransform(p) * m_inv
        rm3 = np.array(rel, dtype=float)[:3, :3]
        row_n = np.linalg.norm(rm3, axis=1, keepdims=True)
        axis_aligned = bool(np.all(np.max(np.abs(rm3 / np.maximum(row_n, 1e-12)), axis=1) > 0.999))
        if p.IsA(UsdGeom.Mesh) and not axis_aligned:
            pts = UsdGeom.Mesh(p).GetPointsAttr().Get(t_code)
            if pts is not None and len(pts) > 0:
                _accum_pts(np.asarray(pts, dtype=float), rel)
                continue
        ext = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(p), t_code)
        if ext is None or len(ext) < 2:
            ext = UsdGeom.Boundable(p).GetExtentAttr().Get(t_code)
        if ext is not None and len(ext) >= 2:
            lo = np.asarray(ext[0], dtype=float)
            hi = np.asarray(ext[1], dtype=float)
            if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
                _accum_pts(_box_corners(lo, hi), rel)
                continue
        if p.IsA(UsdGeom.Mesh):
            pts = UsdGeom.Mesh(p).GetPointsAttr().Get(t_code)
            if pts is not None and len(pts) > 0:
                _accum_pts(np.asarray(pts, dtype=float), rel)

    if not found:
        c = UsdGeom.BBoxCache(t_code, ["default", "render"], useExtentsHint=False)
        r = c.ComputeWorldBound(prim).ComputeAlignedRange()
        if r.IsEmpty():
            return np.array(m.ExtractTranslation(), dtype=float), np.zeros(3, dtype=float), np.eye(3, dtype=float)
        lo, hi = np.array(r.GetMin(), float), np.array(r.GetMax(), float)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            return np.array(m.ExtractTranslation(), dtype=float), np.zeros(3, dtype=float), np.eye(3, dtype=float)
        _accum_pts(_box_corners(lo, hi), m_inv)

    ctr_l = (mn + mx) * 0.5
    ctr = np.array(m.Transform(Gf.Vec3d(*ctr_l)), dtype=float)
    axes_cols = []
    half = []
    for k in range(3):
        ext_k = float((mx[k] - mn[k]) * 0.5)
        u = np.zeros(3, dtype=float)
        u[k] = 1.0
        w_unit = np.array(m.TransformDir(Gf.Vec3d(*u)), dtype=float)
        n_unit = float(np.linalg.norm(w_unit))
        half.append(ext_k * n_unit)
        axes_cols.append(w_unit / (n_unit + 1e-12))
    axes = np.stack(axes_cols, 1)
    orig_z = axes[:, 2].copy()
    sheared = float(np.max(np.abs(axes.T @ axes - np.eye(3)))) > 1e-4
    if sheared:
        u_svd, _, vt_svd = np.linalg.svd(axes)
        r_mat = u_svd @ vt_svd
        if float(np.linalg.det(r_mat)) < 0.0:
            u_svd[:, -1] *= -1.0
            r_mat = u_svd @ vt_svd
        if float(np.dot(r_mat[:, 2], orig_z)) < 0.0:
            r_mat[:, 0] *= -1.0
            r_mat[:, 2] *= -1.0
        axes = r_mat
        w_corners = np.array([np.array(m.Transform(Gf.Vec3d(*pt)), dtype=float) for pt in _box_corners(mn, mx)], dtype=float)
        half = np.max(np.abs((w_corners - ctr) @ axes), axis=0).tolist()
    elif float(np.linalg.det(axes)) < 0.0:
        # Preserve local +Z (uprightness) while restoring right-handed SO(3) frame
        axes[:, 0] *= -1.0
    return ctr, np.array(half, dtype=float), axes


def obb_obj(o):
    """Oriented box of an object as it is now: physics moves the rigid-body prim, not the object's root,
    so single-body objects are measured on the body prim."""
    if len(o.bodies) == 1:
        return obb(o.scene.st.GetPrimAtPath(o.bodies[0]))
    return obb(o.prim)


# ------------------------------------------------------------------ scene
def material(st, path, mu, combine=None):
    m = UsdShade.Material.Define(st, path)
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    api.CreateStaticFrictionAttr(mu)
    api.CreateDynamicFrictionAttr(mu)
    api.CreateRestitutionAttr(0.0)
    if combine:
        PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return m


def bind_phys(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def select_physx_variant(prim):
    for p in [prim] + list(prim.GetChildren()):
        vs = p.GetVariantSets()
        for name in vs.GetNames():
            v = vs.GetVariantSet(name)
            if name.lower() == "physx" and "Enabled" in v.GetVariantNames():
                v.SetVariantSelection("Enabled")
            elif name.lower() in ("mujoco", "newton") and "Disabled" in v.GetVariantNames():
                v.SetVariantSelection("Disabled")


def rigid_ancestor(st, path):
    p = st.GetPrimAtPath(path)
    while p and p.GetPath() != Sdf.Path.absoluteRootPath:
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(p.GetPath())
        p = p.GetParent()
    return str(path)


def inventory(root):
    st = root.GetStage()
    bodies, joints = [], []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            jd = {"path": str(prim.GetPath()), "name": prim.GetName(), "type": prim.GetTypeName(),
                  "body0": [rigid_ancestor(st, t) for t in j.GetBody0Rel().GetTargets()],
                  "body1": [rigid_ancestor(st, t) for t in j.GetBody1Rel().GetTargets()]}
            for k in ("physics:axis", "physics:lowerLimit", "physics:upperLimit"):
                a = prim.GetAttribute(k)
                if a and a.HasAuthoredValue():
                    jd[k.split(":")[1]] = a.Get()
            joints.append(jd)
    return bodies, joints


# ------------------------------------------------------------------ layout frame and table shape
class Frame:
    """2-D rigid transform from a task's canonical layout frame to the world (= table/robot frame).

    Task setup() code places objects in its canonical frame (the frame the task was designed in: robot at
    -y, table centred at the origin). A scene may rotate and shift the whole layout on its table; the world
    frame stays the robot/camera frame. Placement helpers (Scene.add, add_box, add_random, _pose) take
    canonical coordinates; every query (aabb, obb, gripper tips, checks on world poses) is in world."""

    def __init__(self, theta=0.0, tx=0.0, ty=0.0):
        self.theta, self.t = float(theta), np.array([tx, ty], float)
        c, s_ = math.cos(math.radians(self.theta)), math.sin(math.radians(self.theta))
        self.R = np.array([[c, -s_], [s_, c]])

    @property
    def identity(self):
        return abs(self.theta) < 1e-9 and not np.any(self.t)

    def F(self, xy):
        """canonical point (or Nx2 array) -> world"""
        xy = np.asarray(xy, float)
        return xy @ self.R.T + self.t

    def Fdir(self, v):
        v = np.asarray(v, float)
        out = v.copy()
        out[..., :2] = v[..., :2] @ self.R.T
        return out

    def Fyaw(self, yaw):
        return float(yaw) + self.theta

    def Finv(self, xy):
        xy = np.asarray(xy, float)
        return (xy - self.t) @ self.R

    def Finv_dir(self, v):
        v = np.asarray(v, float)
        out = v.copy()
        out[..., :2] = v[..., :2] @ self.R
        return out

    def to_dict(self):
        return {"theta": round(self.theta, 3), "tx": round(float(self.t[0]), 4), "ty": round(float(self.t[1]), 4)}


class TableShape:
    """Shape of the working surface (top at z = 0). kind:
         rect    size=(w, d)
         round   size=(D, D)
         ellipse size=(w, d)
         stadium size=(w, d)  rectangle with half-disc ends along x
         union   parts=[(cx, cy, w, d), ...]  axis-aligned rectangles (L-desks, T-desks)
       The collider is a static triangle-mesh prism (exact shape), the visual is the same mesh."""

    def __init__(self, kind="rect", size=(1.4, 0.9), parts=None, thickness=0.04, segments=96):
        self.kind, self.size, self.parts = kind, tuple(float(v) for v in size), parts
        self.thickness, self.segments = float(thickness), int(segments)

    # polygons (counter-clockwise), one per convex part
    def polygons(self):
        w, d = self.size
        n = self.segments
        if self.kind == "rect":
            return [np.array([[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]])]
        if self.kind in ("round", "ellipse"):
            a = np.linspace(0, 2 * math.pi, n, endpoint=False)
            return [np.stack([w / 2 * np.cos(a), d / 2 * np.sin(a)], 1)]
        if self.kind == "stadium":
            r = d / 2
            half = max(w / 2 - r, 0.0)
            a1 = np.linspace(-math.pi / 2, math.pi / 2, n // 2)
            a2 = np.linspace(math.pi / 2, 3 * math.pi / 2, n // 2)
            right = np.stack([half + r * np.cos(a1), r * np.sin(a1)], 1)
            left = np.stack([-half + r * np.cos(a2), r * np.sin(a2)], 1)
            return [np.concatenate([right, left])]
        if self.kind == "union":
            return [np.array([[cx - pw / 2, cy - pd / 2], [cx + pw / 2, cy - pd / 2], [cx + pw / 2, cy + pd / 2],
                              [cx - pw / 2, cy + pd / 2]]) for cx, cy, pw, pd in self.parts]
        raise ValueError(self.kind)

    @staticmethod
    def _inside_convex(poly, pts, margin):
        pts = np.atleast_2d(pts)
        ok = np.ones(len(pts), bool)
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            e = b - a
            nrm = np.array([e[1], -e[0]]) / (np.linalg.norm(e) + 1e-12)   # outward for a CCW polygon
            ok &= (pts - a) @ nrm <= -margin
        return ok

    def contains(self, xy, margin=0.0):
        """xy: point or Nx2 world points; True where the point is on the surface at least `margin` inside."""
        pts = np.atleast_2d(np.asarray(xy, float)[..., :2])
        ok = np.zeros(len(pts), bool)
        for poly in self.polygons():
            ok |= self._inside_convex(poly, pts, margin)
        return ok if np.ndim(xy) > 1 else bool(ok[0])

    def half_extent(self):
        allp = np.concatenate(self.polygons())
        return np.abs(allp).max(axis=0)

    def build(self, st, path="/World/table", color=(0.55, 0.42, 0.3)):
        old = st.GetPrimAtPath(path)
        if old:
            st.RemovePrim(path)
        x = UsdGeom.Xform.Define(st, path)
        for k, poly in enumerate(self.polygons()):
            m = UsdGeom.Mesh.Define(st, f"{path}/part{k}")
            n = len(poly)
            top = [Gf.Vec3f(float(px), float(py), 0.0) for px, py in poly]
            bot = [Gf.Vec3f(float(px), float(py), -self.thickness) for px, py in poly]
            m.CreatePointsAttr(top + bot)
            counts, idx = [], []
            for i in range(1, n - 1):                       # top fan (convex)
                counts.append(3)
                idx += [0, i, i + 1]
            for i in range(1, n - 1):                       # bottom fan, reversed
                counts.append(3)
                idx += [n, n + i + 1, n + i]
            for i in range(n):                              # sides
                j = (i + 1) % n
                counts.append(4)
                idx += [i, n + i, n + j, j]
            m.CreateFaceVertexCountsAttr(counts)
            m.CreateFaceVertexIndicesAttr(idx)
            m.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            m.CreateSubdivisionSchemeAttr("none")
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            # each part is a convex prism: a convex-hull collider is exact and contacts thin objects cleanly
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        return x

    def to_dict(self):
        return {"kind": self.kind, "size": list(self.size), "parts": self.parts}


DEFAULT_TABLE = TableShape("rect", TABLE_SIZE)


class Obj:
    def __init__(self, scene, name, aid, path):
        self.scene, self.name, self.aid, self.usd = scene, name, aid, path
        self.root = f"/World/objs/{name}"
        self.bodies, self.joints, self.anchors, self.patches = [], [], [], []

    @property
    def prim(self):
        return self.scene.st.GetPrimAtPath(self.root)

    def aabb(self):
        return aabb(self.prim)

    def joint(self, name_part):
        for j in self.joints:
            if name_part in j["name"] and not (j in [] ):
                return j
        raise KeyError(name_part)

    def jval(self, name_part):
        return asset_patches.joint_value(self.scene.st, self.joint(name_part))

    def body_pos(self, k=0):
        return np.array(world_mat(self.scene.st, self.bodies[k]).ExtractTranslation())


class Scene:
    ASSETS = {}  # set by the runner: asset id -> USD path (background style packs need it)

    def __init__(self, app):
        self.app = app
        self.objs = {}
        self.placed = []
        self.grippers = {}
        self.holds = []
        self.sim = None
        self.t = 0
        self.decor = set()  # background/style objects: ignored by top_z, holds and settle bookkeeping
        self.frame = Frame()
        self.table = DEFAULT_TABLE

    def reset(self):
        ctx = omni.usd.get_context()
        ctx.new_stage()
        for _ in range(2):
            self.app.update()
        st = self.st = ctx.get_stage()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        sc = UsdPhysics.Scene.Define(st, "/World/physicsScene")
        sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        sc.CreateGravityMagnitudeAttr(9.81)
        PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim()).CreateTimeStepsPerSecondAttr(int(1 / DT))
        # table: top surface at z=0, finite so that objects can be pushed to its edge
        t = UsdGeom.Cube.Define(st, "/World/table")
        t.CreateSizeAttr(1.0)
        UsdGeom.XformCommonAPI(t).SetScale(Gf.Vec3f(TABLE_SIZE[0], TABLE_SIZE[1], 0.04))
        UsdGeom.XformCommonAPI(t).SetTranslate(Gf.Vec3d(0, 0, -0.02))
        UsdPhysics.CollisionAPI.Apply(t.GetPrim())
        t.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.42, 0.3)])
        f = UsdGeom.Cube.Define(st, "/World/floor")
        f.CreateSizeAttr(1.0)
        UsdGeom.XformCommonAPI(f).SetScale(Gf.Vec3f(6, 6, 0.02))
        UsdGeom.XformCommonAPI(f).SetTranslate(Gf.Vec3d(0, 0, -0.76))
        UsdPhysics.CollisionAPI.Apply(f.GetPrim())
        UsdLux.DomeLight.Define(st, "/World/dome").CreateIntensityAttr(1000)
        sun = UsdLux.DistantLight.Define(st, "/World/sun")
        sun.CreateIntensityAttr(2500)
        UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-45, 30, 0))
        UsdGeom.Xform.Define(st, "/World/objs")
        self.objs, self.grippers, self.holds, self.sim, self.t = {}, {}, [], None, 0
        self.pending_joints = []  # (obj, jd, value): articulation joints set through the PhysX API at start()
        self.placed = []
        self.decor = set()
        self.frame = Frame()       # set by the scene (scene_styles.prepare) before task setup
        self.physical_arms = []
        self._dual_task = False
        self._process_monitor = None
        self.tip_trace = [] if os.environ.get("EVOTABLE_TRACE") else None
        self.table = DEFAULT_TABLE
        self.video_close()   # a stage reset drops the video cameras (EVOTABLE_VIDEO)

    def set_table(self, shape, color=(0.55, 0.42, 0.3)):
        """Replace the working surface (top stays at z = 0)."""
        self.table = shape
        shape.build(self.st, color=color)

    # -------------------------------------------------------------- objects
    def add_random(self, name, aid, path, rng, region, yaw_range=(-180, 180), margin=0.01, tries=60, **kw):
        """Place an object at a random pose in region ((x0,x1),(y0,y1)) without overlapping earlier objects."""
        for k in range(tries):
            xy = (rng.uniform(*region[0]), rng.uniform(*region[1]))
            yaw = float(rng.uniform(*yaw_range))
            if k == 0:
                o = self.add(name, aid, path, xy=xy, yaw=yaw, check=False, **kw)
            else:
                self._pose(o, xy, yaw)
            mn, mx = o.aabb()
            if not any(mn[0] - margin < b[1][0] and mx[0] + margin > b[0][0] and mn[1] - margin < b[1][1] and mx[1] + margin > b[0][1]
                       for b in self.placed):
                self.placed.append((mn, mx))
                return o
        raise RuntimeError(f"could not place {name} without overlap")

    def _pose(self, o, xy, yaw, z=None, upright=None, world=False):
        """Pose an object by its bounding-box centre: xy and yaw are in the task's canonical layout frame
        unless world=True (see Frame)."""
        if not world:
            xy = self.frame.F(xy)
            yaw = self.frame.Fyaw(yaw)
            if upright is not None:
                upright = (upright[0], upright[1], self.frame.Fyaw(upright[2]))
        prim = o.prim
        xf = UsdGeom.XformCommonAPI(prim)
        xf.SetTranslate(Gf.Vec3d(0, 0, 0))
        xf.SetRotate(Gf.Vec3f(*upright) if upright is not None else Gf.Vec3f(0, 0, yaw))
        self.app.update()
        mn, mx = aabb(prim)
        ctr = (mn + mx) / 2
        zt = (0.002 - mn[2]) if z is None else (z - mn[2])
        xf.SetTranslate(Gf.Vec3d(xy[0] - ctr[0], xy[1] - ctr[1], zt))
        self.app.update()

    def add(self, name, aid, path, xy=(0, 0), yaw=0.0, z=None, keep_anchor=False, upright=None, check=True, world=False, scale=1.0):
        o = Obj(self, name, aid, path)
        o.scale = float(scale) if scale is not None else 1.0
        prim = self.st.DefinePrim(o.root, "Xform")
        prim.GetReferences().AddReference(path)
        if not UsdGeom.XformCommonAPI(prim):
            self.st.RemovePrim(o.root)
            prim = self.st.DefinePrim(o.root, "Xform")
            child = self.st.DefinePrim(o.root + "/asset", "Xform")
            child.GetReferences().AddReference(path)
        if scale is not None and abs(float(scale) - 1.0) > 1e-4:
            UsdGeom.XformCommonAPI(prim).SetScale(Gf.Vec3f(float(scale), float(scale), float(scale)))
        self.app.update()
        select_physx_variant(prim)
        self.app.update()
        o.bodies, o.joints = inventory(prim)
        o.anchors = [j["path"] for j in o.joints if (not j["body0"]) or (not j["body1"])]
        o.patches = asset_patches.apply(self.st, aid, o.bodies, o.joints, o.anchors, keep_anchor=keep_anchor)
        if not keep_anchor:
            for jp in o.anchors:
                self.st.GetPrimAtPath(jp).SetActive(False)
        o.joints = [j for j in o.joints if j["path"] not in o.anchors or keep_anchor]
        self._pose(o, xy, yaw, z=z, upright=upright, world=world)
        if check:
            mn2, mx2 = aabb(prim)
            self.placed.append((mn2, mx2))
        self.objs[name] = o
        return o

    def add_box(self, name, size, pos, color=(0.9, 0.9, 0.9), dynamic=False, mass=0.05, collide=True, yaw=0.0,
                world=False):
        """Box primitive; pos (x, y, z) and yaw are in the canonical layout frame unless world=True."""
        path = f"/World/objs/{name}"
        if not world:
            xy = self.frame.F(pos[:2])
            pos = (float(xy[0]), float(xy[1]), pos[2])
            yaw = self.frame.Fyaw(yaw)
        x = UsdGeom.Xform.Define(self.st, path)
        g = UsdGeom.Cube.Define(self.st, path + "/geom")
        g.CreateSizeAttr(1.0)
        g.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        # displayColor alone can render as white under the RTX renderer (thin strips and mats lying on the table
        # did: the H01 / H05 seat strip, the D2 mat). A preview material with the same colour fixes the look;
        # render only, physics and the layout record are unchanged.
        mat = UsdShade.Material.Define(self.st, path + "/look")
        sh = UsdShade.Shader.Define(self.st, path + "/look/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        # colours are given as display (sRGB) values; the shader takes linear reflectance. Without the conversion a
        # "dark" 0.2 strip rendered light grey and a 0.45 grey mat white under the scene lights (box_look_probe.py)
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color]
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*lin))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
        UsdGeom.XformCommonAPI(g).SetScale(Gf.Vec3f(*size))
        UsdGeom.XformCommonAPI(x).SetTranslate(Gf.Vec3d(*pos))
        if yaw:
            UsdGeom.XformCommonAPI(x).SetRotate(Gf.Vec3f(0, 0, float(yaw)))
        if collide:
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
            UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass)
        o = Obj(self, name, "box", None)
        o.bodies = [path] if dynamic else []
        self.objs[name] = o
        return o

    def add_cylinder(self, name, radius, height, pos, color=(0.9, 0.9, 0.9), dynamic=False, mass=0.05,
                     collide=True, yaw=0.0, world=False):
        """Upright Z-axis cylinder primitive; pos (x, y, z) and yaw are in canonical frame unless world=True."""
        path = f"/World/objs/{name}"
        if not world:
            xy = self.frame.F(pos[:2])
            pos = (float(xy[0]), float(xy[1]), pos[2])
            yaw = self.frame.Fyaw(yaw)
        x = UsdGeom.Xform.Define(self.st, path)
        g = UsdGeom.Cylinder.Define(self.st, path + "/geom")
        g.CreateRadiusAttr(float(radius))
        g.CreateHeightAttr(float(height))
        g.CreateAxisAttr("Z")
        g.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        mat = UsdShade.Material.Define(self.st, path + "/look")
        sh = UsdShade.Shader.Define(self.st, path + "/look/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color]
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*lin))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
        UsdGeom.XformCommonAPI(x).SetTranslate(Gf.Vec3d(*pos))
        if yaw:
            UsdGeom.XformCommonAPI(x).SetRotate(Gf.Vec3f(0, 0, float(yaw)))
        if collide:
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            bind_phys(g.GetPrim(), material(self.st, "/World/mats/cyl_grip", 1.5, combine="max"))
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
            UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass)
        o = Obj(self, name, "cylinder", None)
        o.bodies = [path] if dynamic else []
        self.objs[name] = o
        return o

    # -------------------------------------------------------------- grippers
    ROBOT = os.environ.get("EVOTABLE_ROBOT", "floating")   # floating | x5

    def add_gripper(self, name, pos, yaw=0.0):
        if self.ROBOT != "floating":
            import robot_arm
            mounts = robot_arm.MOUNTS[self.ROBOT]
            if name in mounts:
                g = robot_arm.ArmGripper(self, name, robot=self.ROBOT)
            else:
                raise RuntimeError(f"robot {self.ROBOT} has no {name} arm")
            # single-arm task on a dual-arm robot: one logical hand over both arms
            if name == "right" and "left" in mounts and not getattr(self, "_dual_task", False):
                left = robot_arm.ArmGripper(self, "left", robot=self.ROBOT)
                self.physical_arms = [g, left]
                g = robot_arm.ArmPair(g, left)
            else:
                self.physical_arms = getattr(self, "physical_arms", []) + [g]
        else:
            g = Gripper(self, name, pos, yaw_quat(yaw))
        self.grippers[name] = g
        return g

    # -------------------------------------------------------------- run
    def start(self):
        from isaacsim.core.api import SimulationContext
        SimulationContext.clear_instance()
        self.sim = SimulationContext(physics_dt=DT, rendering_dt=DT * 4, stage_units_in_meters=1.0)
        self.sim.reset()
        self._apply_pending_joints()
        for g in getattr(self, "physical_arms", []):
            g.initialize()
        self.holds = []
        for o in self.objs.values():
            if o.name in self.decor:
                continue
            spec = asset_patches.snap_lock_spec(o.aid) if o.aid != "box" else None
            if spec:
                rev = [j for j in o.joints if j["body0"] and j["body1"] and "Revolute" in j["type"]]
                self.holds.append(asset_patches.SnapLock(self.st, rev, spec["within"], spec["torque"]))
        for o in self.objs.values():
            if o.name in self.decor or o.aid == "box" or asset_patches.hold_torque(o.aid) is None or asset_patches.HOLD_MODE == "damping":
                continue
            root = None
            for prim in Usd.PrimRange(o.prim, Usd.TraverseInstanceProxies()):
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    root = str(prim.GetPath())
                    break
            try:
                if root:
                    self.holds.append(asset_patches.FrictionHold(root, self.sim.physics_sim_view))
                else:
                    held = [j for j in o.joints if j["body0"] and j["body1"] and ("Revolute" in j["type"] or "Prismatic" in j["type"])]
                    if held:
                        self.holds.append(asset_patches.MaximalHold(self.st, held, DT))
            except Exception as e:  # noqa: BLE001
                print("hold controller failed for", o.name, e, flush=True)
        self.step(60)  # settle
        for o in self.objs.values():
            if o.aid != "box" and o.name not in self.decor:
                mn, mx = o.aabb()
                print(f"   settled {o.name} at {np.round((mn+mx)/2,3)}", flush=True)

    def _apply_pending_joints(self):
        """PhysX builds articulations from their authored joint state and ignores pre-start link poses, so
        initial joint values of articulated assets are written through the articulation view. The sign of
        the PhysX coordinate is checked against joint_value() and flipped if needed."""
        from isaacsim.core.prims import Articulation
        by_root = {}
        for o, jd, val in self.pending_joints:
            root = art_root(o)
            if root:
                by_root.setdefault(root, []).append((jd, val))
        for root, items in by_root.items():
            art = Articulation(root, name=f"init_{abs(hash(root))}_{self.t}")
            art.initialize(self.sim.physics_sim_view)
            names = list(art.dof_names)
            q = np.asarray(art.get_joint_positions()).reshape(-1).copy()
            idx = []
            for jd, val in items:
                if jd["name"] not in names:
                    print(f"   pending joint {jd['name']} not a dof of {root}", flush=True)
                    continue
                k = names.index(jd["name"])
                q[k] = math.radians(val) if "Revolute" in jd["type"] else val
                idx.append((k, jd, val))
            art.set_joint_positions(q[None])
            art.set_joint_velocities(np.zeros_like(q)[None])
            self.sim.step(render=False)
            flip = False
            for k, jd, val in idx:
                got = asset_patches.joint_value(self.st, jd)
                if abs(val) > 1e-6 and abs(got - val) > abs(val) * 0.5:
                    q[k] = -q[k]
                    flip = True
            if flip:
                art.set_joint_positions(q[None])
                art.set_joint_velocities(np.zeros_like(q)[None])
                self.sim.step(render=False)
            print(f"   init joints {root.split('/')[-2]}:", [(jd["name"][-10:], round(val, 2), round(asset_patches.joint_value(self.st, jd), 2)) for _, jd, val in idx], flush=True)

    def step(self, n=1, cb=None):
        for i in range(n):
            if cb:
                cb(i)
            for h in self.holds:
                h.update()
            for g in (getattr(self, "physical_arms", None) or self.grippers.values()):
                g._apply()
            self.sim.step(render=False)
            self.t += 1
            _pm = getattr(self, "_process_monitor", None)
            if _pm is not None and self.t % 12 == 0:
                try:
                    _pm.sample(self)
                except Exception as _pme:
                    _pm._flag("monitor_error", repr(_pme))
            if getattr(self, "video_path", None) and self.t % VIDEO_EVERY == 0:
                self._video_frame()

    # ------------------------------------------------------------- diagnostic video (EVOTABLE_VIDEO=<dir>)
    # front | top view of the agent cameras, side by side, one frame every VIDEO_EVERY physics steps. Debug only:
    # rendering between physics steps may change the run slightly, so video runs are never used for admission.
    def _video_frame(self):
        import omni.replicator.core as rep
        if not getattr(self, "_vcams", None):
            import imageio
            import omni.usd
            ctx, t0, ok = omni.usd.get_context(), time.time(), 0   # every file loaded before the first frame
            while time.time() - t0 < 180 and ok < 10:
                _, done, total = ctx.get_stage_loading_status()
                ok = ok + 1 if done >= total else 0
                self.app.update()
            self._vcams = []
            for pos, look in VIDEO_CAMS:
                cam = rep.create.camera(position=pos, look_at=look, clipping_range=(0.01, 100.0))
                rp = rep.create.render_product(cam, (480, 360))
                ann = rep.AnnotatorRegistry.get_annotator("rgb")
                ann.attach(rp)
                self._vcams.append((ann, rp))
            for _ in range(30):
                rep.orchestrator.step(rt_subframes=2, pause_timeline=False)
            self._vwriter = imageio.get_writer(self.video_path, fps=int(round(1 / (DT * VIDEO_EVERY))), codec="libx264",
                                               quality=6, macro_block_size=8)
        rep.orchestrator.step(rt_subframes=1, pause_timeline=False, delta_time=0.0)
        frames = [np.asarray(a.get_data())[..., :3] for a, _ in self._vcams]
        if all(f.size for f in frames):
            self._vwriter.append_data(np.concatenate(frames, axis=1))

    def video_close(self):
        w = getattr(self, "_vwriter", None)
        if w is not None:
            w.close()
        for a, rp in getattr(self, "_vcams", None) or []:
            try:
                a.detach()
                rp.destroy()
            except Exception:  # noqa: BLE001
                pass
        self._vwriter, self._vcams = None, None

    def top_z(self, exclude=()):
        tops = [0.0]
        for o in self.objs.values():
            if o.name in exclude or o.name in self.decor or o.aid == "box" and not o.bodies:
                continue
            try:
                tops.append(o.aabb()[1][2])
            except Exception:  # noqa: BLE001
                pass
        return max(tops)

    def stop(self):
        if self.sim:
            self.sim.stop()


class Gripper:
    """Floating parallel gripper with a kinematic 6-DoF palm. Fingers hang along -Z and close along local Y."""

    def __init__(self, scene, name, pos, quat):
        self.scene, self.name = scene, name
        st = scene.st
        self.root = f"/World/grip_{name}"
        pad = material(st, f"{self.root}_padMat", 1.2, combine="max")  # rubber pads
        UsdGeom.Xform.Define(st, self.root)
        self.palm = UsdGeom.Xform.Define(st, f"{self.root}/palm")
        self._box(f"{self.root}/palm", (0.03, 0.07, 0.02))  # narrower than the finger span, as on a 2F-85
        self.t_op = self.palm.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        self.q_op = self.palm.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        self.pos, self.quat = np.array(pos, float), Gf.Quatd(quat)
        self.t_op.Set(Gf.Vec3d(*self.pos))
        self.q_op.Set(self.quat)
        UsdPhysics.RigidBodyAPI.Apply(self.palm.GetPrim()).CreateKinematicEnabledAttr(True)
        self.drives = []
        for side, sgn in (("L", -1), ("R", 1)):
            f = UsdGeom.Xform.Define(st, f"{self.root}/finger{side}")
            geom = self._box(f"{self.root}/finger{side}", (0.02, FINGER_T, FINGER_LEN))
            bind_phys(geom.GetPrim(), pad)
            off = rotate(self.quat, (0, sgn * MAX_OPEN, -0.01 - FINGER_LEN / 2))
            ft = f.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
            fq = f.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
            ft.Set(Gf.Vec3d(*(self.pos + off)))
            fq.Set(self.quat)
            UsdPhysics.RigidBodyAPI.Apply(f.GetPrim())
            UsdPhysics.MassAPI.Apply(f.GetPrim()).CreateMassAttr(0.05)
            prb = PhysxSchema.PhysxRigidBodyAPI.Apply(f.GetPrim())
            prb.CreateSolverPositionIterationCountAttr(32)
            prb.CreateSolverVelocityIterationCountAttr(4)
            j = UsdPhysics.PrismaticJoint.Define(st, f"{self.root}/joint{side}")
            j.CreateBody0Rel().SetTargets([self.palm.GetPath()])
            j.CreateBody1Rel().SetTargets([f.GetPath()])
            j.CreateAxisAttr("Y")
            j.CreateLocalPos0Attr(Gf.Vec3f(0, sgn * MAX_OPEN, -0.01 - FINGER_LEN / 2))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            lo, hi = (0.0, MAX_OPEN - CLOSED) if sgn < 0 else (-(MAX_OPEN - CLOSED), 0.0)
            j.CreateLowerLimitAttr(lo)
            j.CreateUpperLimitAttr(hi)
            d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
            d.CreateTypeAttr("force")
            d.CreateStiffnessAttr(DRIVE_K)
            d.CreateDampingAttr(200.0)
            d.CreateMaxForceAttr(GRIP_FORCE)
            d.CreateTargetPositionAttr(0.0)
            self.drives.append((d, sgn))
        self.target_pos, self.target_quat = self.pos.copy(), Gf.Quatd(self.quat)

    def _box(self, path, size):
        g = UsdGeom.Cube.Define(self.scene.st, path + "/geom")
        g.CreateSizeAttr(1.0)
        UsdGeom.XformCommonAPI(g).SetScale(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        g.CreateDisplayColorAttr([Gf.Vec3f(0.6, 0.6, 0.65)])
        return g

    def _apply(self):
        self.t_op.Set(Gf.Vec3d(*self.pos))
        self.q_op.Set(self.quat)

    # tip = point between the fingertips
    def tip(self):
        return self.pos + rotate(self.quat, (0, 0, -PALM_TO_TIP))

    def palm_for_tip(self, tip, quat):
        return np.asarray(tip, float) - rotate(quat, (0, 0, -PALM_TO_TIP))

    def move(self, tip=None, quat=None, speed=0.25, rot_speed=90.0):
        """Move the fingertip point to `tip` (world) with palm orientation `quat`, at a capped speed."""
        quat = Gf.Quatd(quat) if quat is not None else Gf.Quatd(self.quat)
        if tip is not None:   # record where the hand had to go (canonical frame), for reach footprints
            tr = getattr(self.scene, "tip_trace", None)
            if tr is not None:
                c = self.scene.frame.Finv(np.asarray(tip, float)[:2])
                tr.append([self.name, round(float(c[0]), 3), round(float(c[1]), 3), round(float(tip[2]), 3)])
        goal = self.palm_for_tip(tip, quat) if tip is not None else self.pos.copy()
        start, q0 = self.pos.copy(), Gf.Quatd(self.quat)
        dist = float(np.linalg.norm(goal - start))
        ang = abs(Gf.Rotation(q0.GetInverse() * quat).GetAngle())
        ang = min(ang, 360 - ang)
        n = max(2, int(max(dist / speed, ang / rot_speed) / DT))

        def cb(i):
            t = (i + 1) / n
            self.pos = start + (goal - start) * t
            self.quat = Gf.Slerp(t, q0, quat)
        self.scene.step(n, cb)

    def open(self, wait=90, width=None):
        """Open fully, or to `width` (m) between the finger pads."""
        for d, sgn in self.drives:
            d.GetTargetPositionAttr().Set(0.0 if width is None else -sgn * max(0.0, MAX_OPEN - width / 2))
        self.scene.step(wait)

    def set_force(self, f):
        for d, _ in self.drives:
            d.GetMaxForceAttr().Set(f)

    def press(self, point, finger_dir, force=25.0, depth=0.006, approach=0.06):
        """Compliant press: fingers horizontal along finger_dir, closing axis vertical. The palm stops so that
        the lower finger, when the hand opens, would end `depth` below `point`; the finger drive then presses
        down on the surface with at most `force` newtons. Returns the palm pose used."""
        q = side_pinch_quat(finger_dir)
        f = np.asarray(finger_dir, float)
        f = f / np.linalg.norm(f)
        lower_off = rotate(q, (0, -MAX_OPEN, -0.01 - FINGER_LEN / 2))  # lower finger centre from the palm
        if lower_off[2] > 0:
            lower_off = rotate(q, (0, MAX_OPEN, -0.01 - FINGER_LEN / 2))
        palm = np.asarray(point, float) - lower_off + np.array([0, 0, FINGER_T / 2 - depth])
        self.close(60)
        tip = palm + rotate(q, (0, 0, -PALM_TO_TIP))
        self.move(tip + np.array([0, 0, approach]), q)
        self.move(tip, q, speed=0.03)
        self.set_force(force)
        self.open(120)
        return tip, q

    def release_press(self):
        self.close(60)
        self.set_force(GRIP_FORCE)

    def close(self, wait=150):
        for d, sgn in self.drives:
            d.GetTargetPositionAttr().Set(-sgn * (MAX_OPEN - CLOSED))
        self.scene.step(wait)


def mesh_points_world(st, path):
    """All mesh vertices under a prim, in world coordinates (N x 3)."""
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = []
    for p in Usd.PrimRange(st.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
            if not pts:
                continue
            m = np.array(xc.GetLocalToWorldTransform(p))
            a = np.asarray(pts, float)
            out.append(a @ m[:3, :3] + m[3, :3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def side_pinch_quat(finger_dir, yaw_extra=0.0):
    """Palm orientation with the fingers pointing horizontally along finger_dir and closing vertically."""
    phi = math.degrees(math.atan2(-finger_dir[0], finger_dir[1])) + yaw_extra
    return yaw_quat(phi) * quat_from_axis_angle((1, 0, 0), 90.0)


def _move_child(o, jd, amount):
    """Rotate (deg) or slide (m) the child link about/along the joint axis in world space."""
    st = o.scene.st
    prim = asset_patches.make_editable(st, jd["body1"][0])
    org, ax = joint_frame_world(st, jd)
    m = world_mat(st, str(prim.GetPath()))
    if "Revolute" in jd["type"]:
        r = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*ax), amount))
        new = m * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(-org))) * r * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*org))
    else:
        new = m * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(ax * amount)))
    parent = world_mat(st, str(prim.GetParent().GetPath()))
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(new * parent.GetInverse())
    o.scene.app.update()


def art_root(o):
    for prim in Usd.PrimRange(o.prim, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            return str(prim.GetPath())
    return None


def set_joint_value(o, jd, value):
    """Before start(): move the child link so that the joint reads `value`. Only the child rigid body is
    moved, so use it for single-link joints (flaps, lids, walls, latches)."""
    st = o.scene.st
    if art_root(o):  # also applied through PhysX at start(); the USD move keeps pre-start geometry right
        o.scene.pending_joints = [(a, b, c) for a, b, c in o.scene.pending_joints if b["path"] != jd["path"]]
        o.scene.pending_joints.append((o, jd, value))
    cur = asset_patches.joint_value(st, jd)
    delta = value - cur
    if abs(delta) < (0.2 if "Revolute" in jd["type"] else 0.0005):
        return cur
    _move_child(o, jd, delta)
    got = asset_patches.joint_value(st, jd)
    if abs(value - got) > abs(delta) * 0.5:  # the measured sense is opposite to the world rotation sense
        _move_child(o, jd, -2 * delta)
        got = asset_patches.joint_value(st, jd)
    return got


# ------------------------------------------------------------------ oracle skills
def grasp_options(o, prefer=None):
    """Top-down pinch options from the object's oriented box: across its short horizontal side, at the
    centre and at the ends of elongated objects, then across each wall (rims)."""
    ctr, half, axes = obb_obj(o)
    mn, mx = o.aabb()
    up = np.array([0, 0, 1.0])
    horiz = [k for k in range(3) if abs(axes[:, k] @ up) < 0.7]
    if len(horiz) < 2:
        horiz = sorted(range(3), key=lambda k: abs(axes[:, k] @ up))[:2]
    a, b = sorted(horiz, key=lambda k: half[k])  # a = short side, b = long side
    top, h = mx[2], mx[2] - mn[2]
    tip_z = mn[2] + 0.0015 if h < 0.012 else max(mn[2] + 0.004, top - 0.048)  # fingers are 5.5 cm long
    rim_z = max(mn[2] + 0.004, top - 0.035)

    def yaw_closing_along(vec):
        # palm local Y must align with the closing direction
        return math.degrees(math.atan2(-vec[0], vec[1]))
    out = []
    if half[a] * 2 <= 0.084:
        ya = yaw_closing_along(axes[:, a])
        out.append(("centre", np.array([ctr[0], ctr[1], tip_z]), ya))
        if half[b] > 3 * half[a]:
            for f in (0.3, -0.3):
                p = ctr + axes[:, b] * half[b] * f
                out.append((f"along{f:+.1f}", np.array([p[0], p[1], tip_z]), ya))
    for k, sgn in ((b, 1), (b, -1), (a, 1), (a, -1)):
        p = ctr + axes[:, k] * (half[k] - 0.012) * sgn
        other = a if k == b else b
        if half[other] * 2 < 0.03:
            continue
        out.append((f"rim{k}{'+' if sgn > 0 else '-'}", np.array([p[0], p[1], rim_z]), yaw_closing_along(axes[:, k])))
    # world-aligned fallbacks (as in L1): centre across the short AABB side, then rims
    dx, dy = mx[0] - mn[0], mx[1] - mn[1]
    wc = (mn + mx) / 2
    if min(dx, dy) <= 0.084:
        out.append(("wcentre", np.array([wc[0], wc[1], tip_z]), 0.0 if dy <= dx else 90.0))
    for nm, p, yw in (("wrim+x", (mx[0] - 0.012, wc[1]), 90.0), ("wrim-x", (mn[0] + 0.012, wc[1]), 90.0),
                      ("wrim+y", (wc[0], mx[1] - 0.012), 0.0), ("wrim-y", (wc[0], mn[1] + 0.012), 0.0)):
        out.append((nm, np.array([p[0], p[1], rim_z]), yw))
    if prefer:
        out.sort(key=lambda c: 0 if c[0].startswith(prefer) else 1)
    return out


def lifted(o, z0, dz=0.03):
    return max(world_mat(o.scene.st, b).ExtractTranslation()[2] for b in o.bodies) - z0 > dz


def pick(g, o, prefer=None, lift=0.12, tries=6, open_width=None, options=None):
    """Pick an object with top-down pinches; returns the option used or None. open_width (m) limits how
    far the fingers open before descending, so they do not catch touching neighbours. options: explicit
    [(name, tip, yaw), ...] tried first, before the generic grasp_options."""
    for name, tip, yaw in (list(options or []) + grasp_options(o, prefer))[:tries]:
        q = yaw_quat(yaw)
        z0 = max(world_mat(o.scene.st, b).ExtractTranslation()[2] for b in o.bodies)
        g.open(30, width=open_width)
        tz = max(TRAVEL_Z, o.scene.top_z() + 0.06)
        g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], tz)]))
        g.move(np.array([tip[0], tip[1], tz]), q)
        g.move(tip, q, speed=0.12)
        if os.environ.get("EVOTABLE_PICKDBG"):
            print(f"     dbg before close: tip {np.round(g.tip(), 4)} obj {np.round(o.aabb()[0], 4)}..{np.round(o.aabb()[1], 4)}", flush=True)
        g.close()
        if os.environ.get("EVOTABLE_PICKDBG"):
            fj = getattr(getattr(g, "active", g), "art", None)
            fin = np.round(fj.get_joint_positions(), 4).tolist() if fj is not None else None
            print(f"     dbg after close: tip {np.round(g.tip(), 4)} obj {np.round(o.aabb()[0], 4)}..{np.round(o.aabb()[1], 4)} joints {fin}", flush=True)
        g.move(tip + np.array([0, 0, lift]), q, speed=0.15)
        ok = lifted(o, z0)
        print(f"   pick {o.name} {name} tip={np.round(tip,3)} yaw={yaw:.0f} lifted={ok}", flush=True)
        if ok:
            return name
        g.open()
        g.move(g.tip() + np.array([0, 0, 0.08]))
    return None


TRAVEL_Z = float(os.environ.get("EVOTABLE_TRAVEL_Z", 0.30))  # fingertip carry height (above boxes with open flaps)


def place(g, o, xy, support_z=0.0, yaw=None, clearance=0.004, speed=0.15, travel_z=None, release_width=None,
          recenter=0):
    """Carry the held object so that its centre is over xy, lower it until its bottom is just above
    support_z, release and retreat. recenter: up to that many corrective moves once over xy, measuring where
    the held object actually is (an object that swings or slides in the grasp on the way); 0 keeps the
    single measured offset."""
    q = yaw_quat(yaw) if yaw is not None else g.quat
    mn, mx = o.aabb()
    ctr = (mn + mx) / 2
    tz = max(TRAVEL_Z, o.scene.top_z(exclude=(o.name,)) + (ctr[2] - mn[2]) * 2 + 0.06) if travel_z is None else travel_z
    g.move(np.array([g.tip()[0], g.tip()[1], max(tz, g.tip()[2])]), speed=speed)
    g.move(g.tip(), q, speed=speed)  # turn first, then measure where the held object hangs
    mn, mx = o.aabb()
    off = g.tip() - (mn + mx) / 2
    tip_goal = np.array([xy[0], xy[1], 0]) + np.array([off[0], off[1], 0])
    g.move(np.array([tip_goal[0], tip_goal[1], max(tz, g.tip()[2])]), q, speed=speed)
    for _ in range(int(recenter)):
        mn, mx = o.aabb()
        err = np.asarray(xy, float)[:2] - ((mn + mx) / 2)[:2]
        if np.linalg.norm(err) < 0.006:
            break
        g.move(g.tip() + np.array([err[0], err[1], 0.0]), q, speed=0.05)
    mn, mx = o.aabb()
    if os.environ.get("EVOTABLE_PICKDBG"):
        print(f"     place dbg over goal: obj ctr {np.round((mn + mx) / 2, 3)} want xy {np.round(xy, 3)} tip {np.round(g.tip(), 3)} "
              f"held off {np.round(off, 3)}", flush=True)
    drop = (mn[2] - support_z) - clearance
    g.move(g.tip() - np.array([0, 0, max(drop, 0.0)]), q, speed=0.06)
    if os.environ.get("EVOTABLE_PICKDBG"):
        arm_ = getattr(g, "active", g)
        if os.environ.get("PLACE_SNAP"):
            import l2_tasks as _lt
            _c = (o.aabb()[0] + o.aabb()[1]) / 2
            _lt._snap(o.scene, os.environ["PLACE_SNAP"] + f"_{o.name}_{o.scene.t}.png", _c + np.array([0.25, -0.30, 0.20]), _c)
            _lt._snap(o.scene, os.environ["PLACE_SNAP"] + f"_{o.name}_{o.scene.t}_top.png", _c + np.array([0.0, -0.02, 0.45]), _c)
        print(f"     place dbg before open: fingers {np.round(arm_.finger_positions(), 4).tolist() if hasattr(arm_, 'finger_positions') else None} obj ctr {np.round(o.aabb()[0]/2 + o.aabb()[1]/2, 3)} tip {np.round(g.tip(), 3)}", flush=True)
    g.open(width=release_width)
    if os.environ.get("EVOTABLE_PICKDBG"):
        print(f"     place dbg after open: fingers {np.round(arm_.finger_positions(), 4).tolist() if hasattr(arm_, 'finger_positions') else None} obj ctr {np.round(o.aabb()[0]/2 + o.aabb()[1]/2, 3)}", flush=True)
    g.move(g.tip() + np.array([0, 0, 0.10]), speed=0.2)
    mn, mx = o.aabb()
    print(f"   place {o.name} -> {np.round(xy,3)} got {np.round((mn+mx)/2,3)}", flush=True)


def push(g, start_tip, end_tip, yaw=0.0, closed=True, speed=0.08):
    """Push with the closed fingertips from start_tip to end_tip (approach from above)."""
    q = yaw_quat(yaw)
    if closed:
        g.close(40)
    g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], start_tip[2] + 0.08)]))
    g.move(np.asarray(start_tip) + np.array([0, 0, 0.08]), q)
    g.move(start_tip, q, speed=0.1)
    g.move(end_tip, q, speed=speed)
    g.move(np.asarray(end_tip) + np.array([0, 0, 0.08]), q)


def joint_frame_world(st, jd):
    """Origin and axis (world) of a joint, from body0's frame."""
    j = UsdPhysics.Joint(st.GetPrimAtPath(jd["path"]))
    t = j.GetBody0Rel().GetTargets()
    m = world_mat(st, str(t[0])) if t else Gf.Matrix4d(1)
    p = np.array(m.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get() or Gf.Vec3f(0, 0, 0))))
    q = Gf.Matrix4d(m).RemoveScaleShear().ExtractRotationQuat() * Gf.Quatd(j.GetLocalRot0Attr().Get() or Gf.Quatf(1, 0, 0, 0))
    ax = rotate(q, asset_patches.AXES.get(str(jd.get("axis", "X")), (1, 0, 0)))
    return p, ax


def turn_joint_by_pinch(g, o, jd, target, grasp_tip, grasp_quat, step_deg=3.0, tol=4.0, max_iter=80, sense=None,
                        release=True, regrasp=True, fixed_axis=False):
    """Pinch a link of a revolute joint at grasp_tip and swing the gripper about the joint axis until the
    joint reaches target (degrees). The direction is chosen from the measured response. regrasp=False keeps
    the current grasp (continue a motion with the hand still closed)."""
    st = o.scene.st
    if regrasp:
        g.open(30)
        g.move(grasp_tip + rotate(grasp_quat, (0, 0, 0.08)), grasp_quat)
        g.move(grasp_tip, grasp_quat, speed=0.08)
        g.close()
    sign = sense  # known joint sense (world rotation that increases the joint); None = learn it by probing
    stalled = 0
    # the hinge does not move for a fixed body: swing on one circle, measured once (a frame re-read every step
    # from the moving child link drifts and walks the hand off the handle)
    o_fix, ax_fix = joint_frame_world(st, jd)
    for _ in range(max_iter):
        v = asset_patches.joint_value(st, jd)
        err = target - v
        if abs(err) < tol:
            break
        o_pt, ax = (o_fix, ax_fix) if fixed_axis else joint_frame_world(st, jd)
        s = sign if sign is not None else 1.0
        dq = quat_from_axis_angle(ax, s * step_deg * (1 if err > 0 else -1))
        r = g.tip() - o_pt
        new_tip = o_pt + rotate(dq, r)
        if new_tip[2] < 0.005:  # the swing would drive the hand into the table: stop
            break
        g.move(new_tip, dq * g.quat, speed=0.08, rot_speed=40)
        v2 = asset_patches.joint_value(st, jd)
        # pinch lost (the link no longer follows the hand): stop instead of sweeping an empty hand around
        stalled = stalled + 1 if abs(v2 - v) < 0.3 else 0
        if stalled >= 3:
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   turn {jd['name'][-12:]} stalled at v={v2:.1f}: pinch lost", flush=True)
            break
        if os.environ.get("EVOTABLE_VERBOSE"):
            print(f"   turn {jd['name'][-12:]} v={v:.1f} -> {v2:.1f} target={target:.1f} sign={sign} tip={np.round(g.tip(), 3)}", flush=True)
        if sign is None and abs(v2 - v) > 0.3:
            sign = 1.0 if (v2 - v) * err > 0 else -1.0
            if sign < 0:  # moved the wrong way: undo and continue with the flipped sign
                g.move(o_pt + rotate(dq.GetInverse(), g.tip() - o_pt), dq.GetInverse() * g.quat, speed=0.08)
    if release:
        g.open()
        g.move(g.tip() + rotate(g.quat, (0, 0, 0.06)))
    return asset_patches.joint_value(st, jd)


def joint_sense(o, jd, probe=3.0):
    """Before start(): +1 if rotating the child link by +probe deg about the joint axis (world) increases
    joint_value(), else -1. The link is put back afterwards."""
    v0 = asset_patches.joint_value(o.scene.st, jd)
    _move_child(o, jd, probe)
    s = 1.0 if asset_patches.joint_value(o.scene.st, jd) > v0 else -1.0
    _move_child(o, jd, -probe)
    return s


def arc_push(g, o, jd, target, sense, tol=3.0, max_iter=4, gap=0.008, label=""):
    """Drive a revolute joint to target (deg) by pushing its child link with the fingertips near the link's
    far end and sweeping about the joint axis: from above when the far end must go down, from below (hand
    flipped) when it must go up, from the side otherwise."""
    st = o.scene.st
    body = jd["body1"][0]
    for _ in range(max_iter):
        v = asset_patches.joint_value(st, jd)
        err = target - v
        if abs(err) < tol:
            break
        dworld = sense * err
        org, ax = joint_frame_world(st, jd)
        pts = mesh_points_world(st, body)
        rel = pts - org
        rel_perp = rel - np.outer(rel @ ax, ax)
        rad = np.linalg.norm(rel_perp, axis=1)
        u = rel_perp[np.argmax(rad)] / rad.max()
        band = pts[(rel_perp @ u) > 0.7 * rad.max()]
        rp = band.mean(axis=0) - org
        rp = rp - (rp @ ax) * ax
        r = np.linalg.norm(rp)
        t = np.cross(ax, rp / r) * np.sign(dworld)
        if t[2] < -0.5:
            q = yaw_quat(0.0)
            c = band[np.argmax(band[:, 2])] + np.array([0, 0, 0.003])
            away = np.array([0, 0, 0.08])
        elif t[2] > 0.5:
            q = quat_from_axis_angle((1, 0, 0), 180.0)
            c = band[np.argmin(band[:, 2])] - np.array([0, 0, 0.003])
            out = np.array([rp[0], rp[1], 0.0])
            # come in and leave sideways (outward from the axis), never down through what lies below
            away = out / (np.linalg.norm(out) + 1e-9) * 0.10
        else:  # mostly horizontal motion: push the face that leads, fingers down
            q = yaw_quat(math.degrees(math.atan2(t[1], t[0])))
            lead = band @ (-t)
            c = band[np.argmax(lead)] - t * 0.003
            c[2] = max(band[:, 2].mean(), 0.004)
            away = np.array([0, 0, 0.08])
        horizontal = -0.5 <= t[2] <= 0.5
        # a sideways push comes down beside the link: leave room for the closed fingers' 2 cm depth
        clearance = gap + (0.012 if horizontal else 0.0)
        start = c - t * clearance
        sweep = dworld + np.sign(dworld) * math.degrees(clearance / max(r, 1e-3))
        g.close(40)
        lift = np.array([0, 0, 0.06]) if t[2] <= 0.5 else np.zeros(3)
        # transit above everything on the table, turn the hand there, then come down beside/above the link
        safe_z = max(o.scene.top_z() + 0.10, g.tip()[2])
        entry = start + away + lift
        g.move(np.array([g.tip()[0], g.tip()[1], safe_z]))
        g.move(np.array([g.tip()[0], g.tip()[1], safe_z]), q)
        g.move(np.array([entry[0], entry[1], safe_z]), q)
        g.move(entry, q)
        g.move(start + away, q)
        g.move(start, q, speed=0.05)
        n = max(2, int(abs(sweep) / 1.5))
        for k in range(1, n + 1):
            rq = quat_from_axis_angle(ax, sweep * k / n)
            g.move(org + rotate(rq, start - org), q, speed=0.04)
        g.move(g.tip() - t * (0.03 if t[2] <= 0.5 else 0.01), q, speed=0.05)
        g.move(g.tip() + away, q)
        g.move(np.array([g.tip()[0], g.tip()[1], max(o.scene.top_z() + 0.10, g.tip()[2])]), q)
        print(f"   arc_push {label}{jd['name'][-14:]} d={dworld:+.1f} t={np.round(t, 2)} -> {asset_patches.joint_value(st, jd):.1f} (target {target:.1f})", flush=True)
    return asset_patches.joint_value(st, jd)


def push_link(g, o, jd, target, tol=4.0, max_iter=12, seg_deg=25.0, edge=1.6, z_min=0.004):
    """Push a revolute link with the closed fingertips near its far edge, in arc segments, until the joint
    reaches target (degrees). The rotation sense that increases the joint value is learned from the
    first push that moves the joint."""
    st = o.scene.st
    g.close(40)
    sign = None
    for _ in range(max_iter):
        v = asset_patches.joint_value(st, jd)
        err = target - v
        if abs(err) < tol:
            break
        o_pt, ax = joint_frame_world(st, jd)
        if not np.all(np.isfinite(o_pt)) or np.linalg.norm(o_pt[:2]) > 1.5:
            print(f"   push_link {jd['name'][-24:]}: object left the table, giving up", flush=True)
            break
        mn, mx = aabb(st.GetPrimAtPath(jd["body1"][0]))
        c = (mn + mx) / 2
        r = c - o_pt
        r_ax = (r @ ax) * ax
        r = r - r_ax
        rn = np.linalg.norm(r)
        if rn < 1e-4:
            break
        rhat = r / rn
        p = o_pt + r_ax + rhat * rn * edge
        s_try = sign if sign is not None else 1.0
        d = s_try * (1.0 if err > 0 else -1.0)
        seg = min(abs(err), seg_deg)
        end = o_pt + rotate(quat_from_axis_angle(ax, d * seg), p - o_pt)
        t = np.cross(ax, rhat) * d
        t = t / (np.linalg.norm(t) + 1e-9)
        start = p - t * 0.03
        start[2] = max(start[2], z_min)
        end[2] = max(end[2], z_min)
        yaw = math.degrees(math.atan2(t[1], t[0]))
        push(g, start, end, yaw=yaw, closed=False, speed=0.06)
        v2 = asset_patches.joint_value(st, jd)
        print(f"   push_link {jd['name'][-24:]} v={v:.1f} target={target:.1f} sign={sign} d={d:+.0f} start={np.round(start,3)} end={np.round(end,3)} -> {v2:.1f}", flush=True)
        if sign is None and abs(v2 - v) > 0.5:
            sign = s_try if (v2 - v) * err > 0 else -s_try
    return asset_patches.joint_value(st, jd)


# ------------------------------------------------------------------ layout record (rebuild-by-seed check)
def _pose7(st, path, nd=4):
    tf = Gf.Transform(world_mat(st, path))
    t = tf.GetTranslation()
    q = tf.GetRotation().GetQuat()
    w, im = q.GetReal(), q.GetImaginary()
    if w < 0:  # q and -q are the same rotation: canonical sign
        w, im = -w, -im
    return [round(float(v), nd) + 0.0 for v in (t[0], t[1], t[2], w, im[0], im[1], im[2])]


def layout_record(sc, nd=4):
    """Initial layout of the task objects: per object its asset id, root pose and every rigid body pose
    (x, y, z, qw, qx, qy, qz; metres, rounded to 0.1 mm), plus joint values set through the PhysX API at
    start. Background/decor objects are excluded. Taken before start() it is a pure function of
    (task, variant, seed): two runs with the same seed must give the identical record."""
    objs = []
    for name in sorted(sc.objs):
        if name in sc.decor:
            continue
        o = sc.objs[name]
        rec = {"name": name, "aid": o.aid}
        if sc.st.GetPrimAtPath(o.root):
            rec["root"] = _pose7(sc.st, o.root, nd)
        rec["bodies"] = {b.split("/")[-1] if b.count("/") > 3 else b: _pose7(sc.st, b, nd) for b in sorted(o.bodies)
                         if sc.st.GetPrimAtPath(b)}
        objs.append(rec)
    joints = sorted([o.name, jd["name"], round(float(v), 3)] for o, jd, v in getattr(sc, "pending_joints", []))
    rec = {"objects": objs, "joints": joints}
    if not sc.frame.identity:
        rec["frame"] = sc.frame.to_dict()
    if sc.table is not DEFAULT_TABLE:
        rec["table"] = sc.table.to_dict()
    return rec


def layout_hash(layout):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def settled_positions(sc):
    """Body positions after the physics settle (for the replay-to-replay deviation check)."""
    out = {}
    for name, o in sc.objs.items():
        if name in sc.decor:
            continue
        for b in o.bodies:
            if sc.st.GetPrimAtPath(b):
                out[f"{name}:{b.split('/')[-1]}"] = [round(float(v), 4) for v in world_mat(sc.st, b).ExtractTranslation()]
    return out


# ------------------------------------------------------------------ turning a free object by pushing
def heading_of(st, path, local_axis=(0, -1, 0)):
    """World heading (deg) of a body's local axis projected on the table plane."""
    m = np.array(world_mat(st, path))
    v = np.asarray(local_axis, float) @ m[:3, :3]
    return math.degrees(math.atan2(v[1], v[0]))


def turn_by_push(g, base_path, heading_fn, target_deg, tol=8.0, max_strokes=14, step_deg=25.0, z=0.012,
                 lever=0.75, label=""):
    """Rotate a free object about the vertical with tangential pushes of the closed fingertips.

    base_path: rigid body whose footprint is pushed (oriented box); heading_fn() -> current heading (deg).
    Each stroke pushes on a long face at `lever` x the long half-length from the centre, on the side and in
    the direction that gives the needed torque, by an arc of at most step_deg; then re-measures."""
    st = g.scene.st
    for k in range(max_strokes):
        err = (target_deg - heading_fn() + 180.0) % 360.0 - 180.0
        if abs(err) < tol:
            break
        c, half, axes = obb(st.GetPrimAtPath(base_path))
        horiz = sorted(range(3), key=lambda i: abs(axes[2, i]))[:2]
        iu, iv = sorted(horiz, key=lambda i: -half[i])  # u long, v short
        u, v = axes[:, iu].copy(), axes[:, iv].copy()
        u[2] = v[2] = 0
        u /= np.linalg.norm(u)
        v /= np.linalg.norm(v)
        w = 1.0 if (u[0] * v[1] - u[1] * v[0]) > 0 else -1.0
        su = (1.0 if err > 0 else -1.0) * w          # torque = su * sv * (u x v)_z, sv = +1
        r = lever * half[iu]
        d = r * math.radians(min(abs(err), step_deg)) * 1.2
        p = c + su * r * u - (half[iv] + 0.03) * v
        start = np.array([p[0], p[1], z])
        end = start + v * (0.03 + d)
        yaw = math.degrees(math.atan2(v[1], v[0])) - 90.0
        push(g, start, end, yaw=yaw, speed=0.05)
        if os.environ.get("EVOTABLE_VERBOSE"):
            print(f"   turn_by_push {label} stroke {k} err {err:+.1f} -> {(target_deg - heading_fn() + 180) % 360 - 180:+.1f}", flush=True)
    return (target_deg - heading_fn() + 180.0) % 360.0 - 180.0


def turn_free_by_pinch(g, centre_fn, heading_fn, target_deg, grasp_tip, grasp_yaw, step_deg=8.0, tol=6.0,
                       max_iter=40, label="", direction=0, grasp_quat=None):
    """Rotate a free object about the vertical by pinching it (e.g. a fan guard, a laptop screen edge) and
    swinging the hand on a circle about the object's current centre. Each step re-measures the centre and
    the heading; stops when the heading is within tol, or when the object no longer follows (pinch lost)."""
    q = Gf.Quatd(grasp_quat) if grasp_quat is not None else yaw_quat(grasp_yaw)
    g.open(30)
    g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], grasp_tip[2] + 0.10)]))
    if grasp_quat is not None:  # side grasp: come in horizontally along the finger direction
        back = rotate(q, (0, 0, 0.08))
        g.move(np.asarray(grasp_tip) + back + np.array([0, 0, 0.10]), q)
        g.move(np.asarray(grasp_tip) + back, q, speed=0.08)
    else:
        g.move(np.asarray(grasp_tip) + np.array([0, 0, 0.08]), q)
    g.move(grasp_tip, q, speed=0.06)
    g.close()
    if os.environ.get("EVOTABLE_VERBOSE"):
        arm = getattr(g, "active", g)
        fin = np.round(arm.finger_positions(), 4).tolist() if getattr(arm, "art", None) is not None else None
        print(f"   turn_free {label} grasp at {np.round(grasp_tip, 3)} tip now {np.round(g.tip(), 3)} fingers {fin}", flush=True)
    stalled = 0
    regrasps = 0
    for k in range(max_iter):
        h0 = heading_fn()
        err = (target_deg - h0 + 180.0) % 360.0 - 180.0
        if abs(err) < tol:
            break
        if direction and err * direction < 0:  # forced turning direction: go the long way round
            err += 360.0 * direction
        d = math.copysign(min(step_deg, abs(err)), err)
        c = np.asarray(centre_fn(), float)
        dq = quat_from_axis_angle((0, 0, 1), d)
        r = g.tip() - np.array([c[0], c[1], g.tip()[2]])
        new_tip = np.array([c[0], c[1], g.tip()[2]]) + rotate(dq, r)
        g.move(new_tip, dq * g.quat, speed=0.06, rot_speed=30)
        moved = (heading_fn() - h0 + 180.0) % 360.0 - 180.0
        if os.environ.get("EVOTABLE_VERBOSE"):
            got = g.tip()
            print(f"   turn_free {label} step {k} err {err:+.1f} moved {moved:+.1f} tip cmd {np.round(new_tip, 3)} got {np.round(got, 3)} "
                  f"r {np.linalg.norm(r[:2]):.3f}", flush=True)
        stalled = stalled + 1 if abs(moved) < 0.3 * abs(d) else 0
        if stalled >= 3:
            if regrasps < 3:  # not seated: open, lift, re-seat 6 mm deeper on the same spot and continue
                regrasps += 1
                stalled = 0
                g.open(30)
                g.move(g.tip() + np.array([0, 0, 0.05]))
                g.move(g.tip() - np.array([0, 0, 0.05 + 0.006]), speed=0.06)
                g.close()
                continue
            break
    g.open(30)
    g.move(g.tip() + np.array([0, 0, 0.08]))
    return (target_deg - heading_fn() + 180.0) % 360.0 - 180.0


def gripper_clear(sc, objs, pad_xy=0.012, pad_z_lo=0.010, pad_z_hi=0.024):
    """True iff NO active robot gripper tip or lower finger zone is inside/pinning any target object's AABB.
    Fails CLOSED (False) on any non-finite (NaN/Inf) coordinate or invalid pose/AABB read."""
    grippers = getattr(sc, "grippers", None)
    if not grippers:
        return True
    pts = []
    for g in (getattr(sc, "physical_arms", None) or grippers.values()):
        try:
            tip = np.asarray(g.tip(), float)
            if tip.shape != (3,) or not bool(np.all(np.isfinite(tip))):
                return False
            pts.append(tip)
            q = getattr(g, "quat", None)
            if q is not None:
                palm = tip + np.asarray(rotate(q, (0.0, 0.0, 0.030)), float)
                if palm.shape != (3,) or not bool(np.all(np.isfinite(palm))):
                    return False
                pts.append(palm)
        except Exception:
            return False
    if not pts:
        return False
    for o in objs:
        if o is None:
            continue
        try:
            if isinstance(o, str):
                mn, mx = aabb(sc.st.GetPrimAtPath(o))
            else:
                mn, mx = o.aabb()
            mn = np.asarray(mn, float)
            mx = np.asarray(mx, float)
            if mn.shape != (3,) or mx.shape != (3,) or not (bool(np.all(np.isfinite(mn))) and bool(np.all(np.isfinite(mx)))) or bool(np.any(mn > mx)):
                return False
        except Exception:
            return False
        for pt in pts:
            if (mn[0] - pad_xy <= pt[0] <= mx[0] + pad_xy
                    and mn[1] - pad_xy <= pt[1] <= mx[1] + pad_xy
                    and mn[2] - pad_z_lo <= pt[2] <= mx[2] + pad_z_hi):
                return False
    return True


def retreat(g, z=0.35):
    """Move a hand out of the way: real arms go to their home pose, the floating hand to the right-front corner."""
    if hasattr(g, "park"):
        g.park()
    else:
        g.move(np.array([0.3, -0.4, z]))
