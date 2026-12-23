"""Load-time asset patches for the household tabletop benchmark.

Patches never edit the source files; they author overrides on the stage after the asset is referenced.
Tunable values can be overridden for sweeps with the env var EVOTABLE_PATCH_OVERRIDES (JSON dict).
"""
import json
import os
import re

from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

# Assets that failed E0/E1 beyond repair; loaders must skip them.
EXCLUDED = re.compile(r"(storage_box_a01|carton_7|desk_lamp005|electric_fan_10|electric_fan_1$)")

# ArtVIP objects that must be movable on the table (every ArtVIP asset is pinned to the world by a fixed joint).
MOVABLE_ARTVIP = re.compile(r"artvip__.*(laptop|cardboard_box|desk_lamp|table_fan|match)")

# Hinges that should "move under a push and stay where they are left": stick-slip hold with a torque cap
# (N*m for revolute, N for prismatic). PhysX jointFriction had no measurable effect in Isaac Sim 5.1.
HOLD = {
    r"artvip__.*laptop": 0.35,
    r"artvip__.*desk_lamp": 0.12,  # tall lamps (003: head ~45 cm up) tip before a 0.25 N*m hinge turns
    r"cardboard_box__carton_4$": 0.8,  # larger, heavier flaps sag shut / get knocked open at 0.3
    r"artvip__.*cardboard_box": 0.3,
    r"storage_basket_plastic_a01": 0.12,  # walls 0.10-0.13 kg: gravity torque <= 0.083 N*m
    r"storage_box_c01": 0.05,
    r"container_system_sterilising_a02": 0.05,
    # obj glasses temples: real hinges hold a temple wherever it is left; these free temples swing open when the
    # glasses are lifted or set down (H02 obj; the dev glasses do better without it)
    r"(misc_eyeGlasses_b01|accessory_eyeglasses_a01)": 0.02,
    # H02 task carry case & v5.0 toolboxes/cabinets: crisp realistic hinge friction (0.12-0.20 N*m)
    # so lids/doors stay where left yet respond smoothly to real robotic fingertips!
    r"storage_toolbox_carry_hardCase_c01": 0.12,
    r"storage_toolbox_carry_hardCase_b01": 0.12,
    r"storage_toolbox_standard_hardCase_d01": 0.12,
    r"storage_toolbox_foldout_hardCase_a01": 0.12,
    r"furniture_trashBin_lid_a01": 0.08,
    r"artvip__household_items__toolbox__drawer_kit_": 0.18,
    r"artvip__small_furniture__filing_cabinet__double_door_": 0.35,
    r"artvip__small_furniture__filing_cabinet__sliding_door_": 0.35,
}
# "damping": Coulomb-like friction from a damping-only drive with a force cap (no runtime controller).
# "stickslip": position drive + per-step FrictionHold/MaximalHold controllers (old; walls fell once jolted).
HOLD_MODE = os.environ.get("EVOTABLE_HOLD_MODE", "damping")

# Maximal-coordinate assets (no articulation): held by MaximalHold, which reads joint values from body poses.
ADD_ARTICULATION = re.compile(r"^$")  # building articulations from these assets failed in Isaac Sim 5.1
# Specific collision pairs to filter (latch hooks lock against the box body when the lid is on).
FILTER_PAIRS = {
    "storage_box_c01": [("lock_0", "body_01")],
}

# Bodies inside these assets should not collide with each other; joint limits bound the motion instead.
FILTER_INTERNAL = re.compile(
    r"(storage_basket_plastic_a01|storage_basket_plastic_mini_a01|storage_toolbox_|furniture_trashBin_lid_a01"
    r"|artvip__small_furniture__filing_cabinet__double_door_|artvip__small_furniture__filing_cabinet__sliding_door_"
    r"|artvip__household_items__toolbox__drawer_kit_)"
)

# Collider approximation overrides: thin box-like objects whose SDF colliders interpenetrate when stacked.
COLLIDER_OVERRIDE = {r"misc_notebook_a0": "convexHull",
                     # desk lamp 003: its SDF base never comes to rest on the table (base slides 12 mm, head rocks
                     # 5-13 mm for seconds after the start); a convex decomposition holds still from the first frame.
                     # Lamps 001/004/007/008 are already still (lamp_probe.py); left as authored
                     r"desk_lamp003$": "convexDecomposition",
                     # D2 dish pile: SDF dishes interpenetrate and explode when the board slides out from under them
                     r"^(dishware_plastic_(big|small)Plate_a01|kitchenware_bowl_b01|cutting_board_(K1NAWU4TGW|SN9N14FW83))$": "convexHull",
                     # Hollow vessels & waste bin use convexDecomposition so items drop cleanly INSIDE!
                     r"^(dishware_mug_a01|rw__cream_mug|furniture_trashBin_lid_a01|bin_waste_a01)$": "convexDecomposition"}

# Articulations whose authored state self-intersects (carton flaps are authored closed and overlapping):
# self-collision off, so the flaps neither explode at start nor block each other.
SELF_COLLISION_OFF = re.compile(r"cardboard_box")

# Per-body masses in kg (regex on the asset id -> {body-name prefix: kg}). ArtVIP desk lamps ship with
# 0.06-0.31 kg bases and tip over at the lightest touch; real desk lamps have ~1-2 kg weighted bases.
BODY_MASS = {r"desk_lamp": {"E_body": 2.0},
             # the ArtVIP stand fan weighs 0.24 kg in total and tips when touched; a real desk fan ~1.5 kg
             r"electric_fan_11": {"E_body_1": 1.2}}

# Realistic total masses in kg for assets whose authored mass is off.
MASS_TARGET = {
    "artvip__household_items__cardboard_box__carton_2": 1.6,
    "artvip__household_items__cardboard_box__carton_3": 1.3,
    "artvip__household_items__cardboard_box__carton_5": 1.5,
    "container_system_sterilising_a02": 3.0,
    "kitchenware_bowl_b01": 0.45,   # authored 1.14 kg for a 17 cm bowl; a ceramic bowl is ~0.4 kg
    "furniture_trashBin_lid_a01": 3.5,
    "artvip__household_items__toolbox__drawer_kit_10": 6.0,
    "artvip__household_items__toolbox__drawer_kit_7": 6.0,
    "artvip__small_furniture__filing_cabinet__double_door__double_door_3": 6.0,
    "artvip__small_furniture__filing_cabinet__sliding_door__sliding_door_20": 6.0,
}


def _rigid_owner(st, path):
    p = st.GetPrimAtPath(path)
    while p and p.GetPath() != Sdf.Path.absoluteRootPath:
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return p
        p = p.GetParent()
    return None


def retarget_joints_to_bodies(st, joints):
    """Point joint body relationships at the rigid-body prims (not their child meshes) and convert the
    joint-local frames accordingly, so that PhysX can build an articulation from the joints."""
    from pxr import Gf
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    for jd in joints:
        prim = make_editable(st, jd["path"])
        j = UsdPhysics.Joint(prim)
        for rel, lp_attr, lr_attr in ((j.GetBody0Rel(), j.GetLocalPos0Attr(), j.GetLocalRot0Attr()),
                                      (j.GetBody1Rel(), j.GetLocalPos1Attr(), j.GetLocalRot1Attr())):
            t = rel.GetTargets()
            if not t:
                continue
            owner = _rigid_owner(st, t[0])
            if owner is None or owner.GetPath() == t[0]:
                continue
            m_mesh = xc.GetLocalToWorldTransform(st.GetPrimAtPath(t[0]))
            m_body = xc.GetLocalToWorldTransform(owner)
            lp = lp_attr.Get() or Gf.Vec3f(0, 0, 0)
            p_world = m_mesh.Transform(Gf.Vec3d(lp))
            p_body = m_body.GetInverse().Transform(p_world)
            q_mesh = Gf.Matrix4d(m_mesh).RemoveScaleShear().ExtractRotationQuat()
            q_body = Gf.Matrix4d(m_body).RemoveScaleShear().ExtractRotationQuat()
            lr = lr_attr.Get() or Gf.Quatf(1, 0, 0, 0)
            q_new = q_body.GetInverse() * q_mesh * Gf.Quatd(lr)
            q_new.Normalize()
            rel.SetTargets([owner.GetPath()])
            lp_attr.Set(Gf.Vec3f(p_body))
            lr_attr.Set(Gf.Quatf(q_new))


def hold_torque(asset_id):
    for pat, cap in HOLD.items():
        if re.search(pat, asset_id):
            return cap
    return None


AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def joint_value(st, jd):
    """Joint coordinate (degrees or metres) from the world poses of the two joint frames."""
    import math
    from pxr import Gf
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    j = UsdPhysics.Joint(st.GetPrimAtPath(jd["path"]))
    fr = []
    for rel, lp, lr in ((j.GetBody0Rel(), j.GetLocalPos0Attr(), j.GetLocalRot0Attr()),
                        (j.GetBody1Rel(), j.GetLocalPos1Attr(), j.GetLocalRot1Attr())):
        t = rel.GetTargets()
        m = xc.GetLocalToWorldTransform(st.GetPrimAtPath(t[0])) if t else Gf.Matrix4d(1)
        p = m.Transform(Gf.Vec3d(lp.Get() or Gf.Vec3f(0, 0, 0)))
        q = Gf.Matrix4d(m).RemoveScaleShear().ExtractRotationQuat() * Gf.Quatd(lr.Get() or Gf.Quatf(1, 0, 0, 0))
        fr.append((p, q))
    (p0, q0), (p1, q1) = fr
    e = Gf.Vec3d(*AXES.get(str(jd.get("axis", "X")), AXES["X"]))
    if "Prismatic" in jd["type"]:
        d = Gf.Rotation(q0.GetInverse()).TransformDir(p1 - p0)
        return float(Gf.Dot(d, e))
    qr = q0.GetInverse() * q1
    ang = 2 * math.atan2(Gf.Dot(qr.GetImaginary(), e), qr.GetReal())
    ang = (ang + math.pi) % (2 * math.pi) - math.pi
    return math.degrees(ang)


class MaximalHold:
    """Stick-slip hold for maximal-coordinate joints: same rule as FrictionHold, but joint values come
    from body poses in USD and targets are written to the joint drive attributes."""

    def __init__(self, st, joints, dt, v_slip_deg=2.0, v_slip_m=0.002):
        self.st, self.dt = st, dt
        self.items = []
        for jd in joints:
            prim = st.GetPrimAtPath(jd["path"])
            name = "angular" if "Revolute" in jd["type"] else "linear"
            if not prim.HasAPI(UsdPhysics.DriveAPI, name):
                continue
            v = joint_value(st, jd)
            attr = UsdPhysics.DriveAPI(prim, name).GetTargetPositionAttr()
            attr.Set(v)
            self.items.append({"jd": jd, "attr": attr, "last": v, "target": v,
                               "vslip": v_slip_deg if name == "angular" else v_slip_m})

    def update(self):
        for it in self.items:
            v = joint_value(self.st, it["jd"])
            if abs(v - it["last"]) / self.dt > it["vslip"]:
                it["target"] = v
                it["attr"].Set(v)
            it["last"] = v


class FrictionHold:
    """Runtime stick-slip friction: while a held joint is not moving, its drive target stays put (so loads
    below the torque cap cannot move it); once it moves faster than v_slip the target follows it."""

    def __init__(self, art_root, physics_sim_view, v_slip=0.03):
        from isaacsim.core.prims import Articulation
        import numpy as np
        self.np = np
        self.art = Articulation(art_root, name=f"hold_{abs(hash(art_root))}")
        self.art.initialize(physics_sim_view)
        self.v_slip = v_slip
        self.target = np.asarray(self.art.get_joint_positions()).copy()
        self.art.set_joint_position_targets(self.target)

    def update(self):
        np = self.np
        q = np.asarray(self.art.get_joint_positions())
        v = np.asarray(self.art.get_joint_velocities())
        moving = np.abs(v) > self.v_slip
        self.target = np.where(moving, q, self.target)
        self.art.set_joint_position_targets(self.target)


# Joints that snap-lock when brought upright (collapsible crate walls click into place).
SNAP_LOCK = {r"storage_basket_plastic_a01": {"within": 2.5, "torque": 1.5}}


def snap_lock_spec(asset_id):
    for pat, spec in SNAP_LOCK.items():
        if re.search(pat, asset_id):
            return spec
    return None


class SnapLock:
    """Once a joint comes within `within` degrees of 0, switch its drive to a stiff position drive at 0
    with a `torque` cap: the part has clicked into place. Called every physics step."""

    def __init__(self, st, joints, within, torque):
        self.st, self.within, self.torque = st, within, torque
        self.items = []
        for jd in joints:
            prim = st.GetPrimAtPath(jd["path"])
            name = "angular" if "Revolute" in jd["type"] else "linear"
            self.items.append({"jd": jd, "drive": UsdPhysics.DriveAPI.Apply(prim, name), "locked": False})

    def update(self):
        for it in self.items:
            if it["locked"]:
                continue
            if abs(joint_value(self.st, it["jd"])) <= self.within:
                d = it["drive"]
                d.GetTargetPositionAttr().Set(0.0) if d.GetTargetPositionAttr() else d.CreateTargetPositionAttr(0.0)
                d.GetStiffnessAttr().Set(self.torque / 1.0)
                d.GetDampingAttr().Set(self.torque / 10.0)
                d.GetMaxForceAttr().Set(self.torque)
                it["locked"] = True

    def locked(self):
        return [it["locked"] for it in self.items]


def _overrides():
    try:
        return json.loads(os.environ.get("EVOTABLE_PATCH_OVERRIDES", "{}"))
    except json.JSONDecodeError:
        return {}


def make_editable(st, path):
    """Un-instance the ancestors of an instance proxy so its physics attributes can be authored."""
    prim = st.GetPrimAtPath(path)
    guard = 0
    while prim and prim.IsInstanceProxy() and guard < 10:
        p = prim.GetParent()
        while p and not p.IsInstance():
            p = p.GetParent()
        if not p:
            break
        p.SetInstanceable(False)
        prim = st.GetPrimAtPath(path)
        guard += 1
    return prim


def _bbox_volume(prim):
    c = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    r = c.ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        return 1e-6
    s = r.GetSize()
    return max(s[0] * s[1] * s[2], 1e-6)


def apply(st, asset_id, bodies, joints, anchors, keep_anchor=False):
    """Apply all patches that match asset_id. Returns a list of what was changed."""
    done = []
    ov = _overrides()
    # 1. free movable ArtVIP objects from their world anchor
    if anchors and not keep_anchor and (MOVABLE_ARTVIP.search(asset_id) or not asset_id.startswith("artvip")):
        for jp in anchors:
            st.GetPrimAtPath(jp).SetActive(False)
        done.append(f"unanchored {len(anchors)}")
    # 2. stick-slip hold: torque-capped drives on every movable joint; FrictionHold updates targets at runtime
    skip = set(ov.get("skip", []))
    cap = None if "hold" in skip else hold_torque(asset_id)
    if cap is not None:
        cap = float(ov.get("hold_torque", cap))
        if ADD_ARTICULATION.search(asset_id):
            retarget_joints_to_bodies(st, joints)
            done.append("joint bodies retargeted from meshes to rigid bodies")
            cnt = {}
            for jd in joints:
                for bdy in jd["body0"] + jd["body1"]:
                    cnt[bdy] = cnt.get(bdy, 0) + 1
            if cnt:
                hub = max(cnt, key=cnt.get)
                UsdPhysics.ArticulationRootAPI.Apply(make_editable(st, hub))
                done.append(f"articulation root on {hub.split('/')[-1]}")
        n = 0
        for jd in joints:
            if jd["path"] in anchors or not any(t in jd["type"] for t in ("Revolute", "Prismatic")):
                continue
            prim = make_editable(st, jd["path"])
            ang = "Revolute" in jd["type"]
            d = UsdPhysics.DriveAPI.Apply(prim, "angular" if ang else "linear")
            d.CreateTypeAttr("force")
            if HOLD_MODE == "damping":
                # resisting torque = D * speed, capped at `cap`: saturates at 0.05 deg/s or 0.05 mm/s
                # Explicitly clear any authored USD targetPosition so doors/drawers NEVER self-drift!
                d.CreateStiffnessAttr(0.0)
                d.CreateTargetPositionAttr(0.0)
                d.CreateDampingAttr(cap / 0.05 if ang else cap / 0.00005)
                d.CreateTargetVelocityAttr(0.0)
            else:
                # saturate after 2 degrees / 2 mm of deviation from the held position
                d.CreateStiffnessAttr(cap / 2.0 if ang else cap / 0.002)
                d.CreateDampingAttr(cap / 20.0 if ang else cap / 0.02)
            d.CreateMaxForceAttr(cap)
            n += 1
        done.append(f"{HOLD_MODE} hold on {n} joints (cap {cap})")
    # 3. filter collisions between bodies of the same asset
    for pa, pb in ([] if "pairs" in skip else FILTER_PAIRS.get(asset_id, [])):
        A = [make_editable(st, x) for x in bodies if pa in x.split("/")[-1]]
        B = [st.GetPrimAtPath(x) for x in bodies if pb in x.split("/")[-1]]
        for a_ in A:
            rel = UsdPhysics.FilteredPairsAPI.Apply(a_).CreateFilteredPairsRel()
            for b_ in B:
                rel.AddTarget(b_.GetPath())
        done.append(f"filtered {len(A)}x{len(B)} pairs {pa}-{pb}")
    if FILTER_INTERNAL.search(asset_id) or ov.get("filter_internal"):
        prims = [make_editable(st, b) for b in bodies]
        for i, a in enumerate(prims):
            rel = UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel()
            for b in prims[i + 1:]:
                rel.AddTarget(b.GetPath())
        done.append(f"filtered internal pairs among {len(prims)} bodies")
    # 4. total mass
    tgt = MASS_TARGET.get(asset_id)
    if tgt:
        vols = {b: _bbox_volume(st.GetPrimAtPath(b)) for b in bodies}
        tot = sum(vols.values())
        for b, v in vols.items():
            UsdPhysics.MassAPI.Apply(make_editable(st, b)).CreateMassAttr(tgt * v / tot)
        done.append(f"mass set to {tgt} kg")
    # 4a. per-body masses
    for pat, table in BODY_MASS.items():
        if re.search(pat, asset_id):
            for b in bodies:
                for pre, kg in table.items():
                    if b.split("/")[-1].startswith(pre):
                        UsdPhysics.MassAPI.Apply(make_editable(st, b)).CreateMassAttr(kg)
                        done.append(f"mass {b.split('/')[-1]} = {kg} kg")
    # 4b. collider approximation
    for pat, approx in COLLIDER_OVERRIDE.items():
        if re.search(pat, asset_id) and "collider" not in skip:
            top = st.GetPrimAtPath("/".join(bodies[0].split("/")[:4])) if bodies else None  # /World/objs/<name>
            meshes = [str(p.GetPath()) for p in Usd.PrimRange(top, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.MeshCollisionAPI)] if top else []
            for mp in meshes:
                UsdPhysics.MeshCollisionAPI(make_editable(st, mp)).CreateApproximationAttr(approx)
            done.append(f"collider {approx} on {len(meshes)} meshes")
    # 4c. articulation self-collision
    if SELF_COLLISION_OFF.search(asset_id) and bodies:
        top = st.GetPrimAtPath("/".join(bodies[0].split("/")[:4]))
        for p in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                PhysxSchema.PhysxArticulationAPI.Apply(make_editable(st, str(p.GetPath()))).CreateEnabledSelfCollisionsAttr(False)
                done.append("articulation self-collision off")
    # 5. diagnostics: deactivate named sub-prims (e.g. a lid) for blocking tests
    for sub in ov.get("deactivate", []):
        for b in bodies:
            if b.endswith(sub) or f"/{sub}" in b:
                make_editable(st, b).SetActive(False)
                done.append(f"deactivated {b}")
    return done
