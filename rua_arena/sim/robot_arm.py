"""Real-arm end effectors for EvoTable: an ARX X5 (or other Lula-described) arm on a fixed base, exposing the
same interface as evotable_sim.Gripper (move / open / close / tip / quat / press / release_press / set_force),
so every task oracle runs unchanged on a real robot.

    move(tip, quat)  fingertip point + palm orientation in the EvoTable gripper convention (fingers along -z,
                     closing along local y). Converted to the arm's flange pose, solved with Lula IK (warm started
                     from the current joints, several random restarts), interpolated in joint space and sent as
                     joint position targets every physics step. Raises Unreachable if IK fails.
    open / close     drive the two prismatic finger joints (force capped).

The base sits on the robot side of the table (world -y), table top at z = 0. Contacts, gravity and the arm's
own drive limits are simulated: unlike the floating gripper, the arm cannot push with unlimited force.
"""
import math
import os

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

import evotable_sim as es

E = os.environ.get("RUA_ASSETS_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets")))
HERE = os.path.dirname(os.path.abspath(__file__))


class Unreachable(RuntimeError):
    pass


# Finger "closed" targets lie 1 cm past the joint limit: a position drive closed on an object then pushes with
# its full force cap (stiffness x 1 cm >= max force) instead of stiffness x the last millimetre.
# Robot specs. flange: frame the IK solves for. tip_offset: fingertip point in the flange frame. approach /
# close_axis: flange-frame axes along which the fingers point and close. finger joints: prismatic, with the
# value that means "fully open" (metres per finger).
ROBOTS = {
    "x5": {
        "usd": f"{E}/assets/robots/x5/ARX.usd",
        "urdf": f"{E}/assets/robots/x5/X5A_limits.urdf",   # X5A.urdf has placeholder +-10 rad limits
        "joint_limits_deg": {"joint1": (-149, 149), "joint2": (0, 195), "joint3": (0, 180), "joint4": (-97, 97),
                             "joint5": (-97, 97), "joint6": (-180, 180)},
        "descriptor": f"{HERE}/descriptors/x5_descriptor.yaml",
        "flange": "link6",
        "joint_vel_max": [5.0, 5.0, 5.5, 5.5, 5.0, 5.0],   # rad/s, arx5-sdk X5 config
        "arm_joints": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        "finger_mimic": True,
        "finger_joints": ["joint7", "joint8"],
        "finger_open": [0.044, 0.044], "finger_closed": [-0.01, -0.01], "finger_limit": [0.0, 0.0], "max_width": 0.088,
        "tip_offset": np.array([0.1565, 0.0, 0.0]),    # finger ends 15.76 cm along link6 x (mesh), less 1 mm
        "approach": np.array([1.0, 0.0, 0.0]),          # fingers point along link6 +x
        "close_axis": np.array([0.0, 1.0, 0.0]),        # fingers close along link6 y
        "home_q": [0.0, 0.02, 0.02, 0.0, 0.0, 0.0],   # v5.9 RoboDojo/RoboTwin parallel tabletop pose (horizontal z~16.4 cm)
        "seed_lo": [-1.5, 0.1, 0.1, -1.5, -1.5, -1.5], "seed_hi": [1.5, 2.7, 2.7, 1.5, 1.5, 1.5],
        "arm_stiffness": 4400.0, "arm_damping": 40.0, "arm_max_force": 100.0,       # RoboDojo x5.py actuators
        # vendor limits (real-stanford/arx5-sdk config.h, model X5): joint_torque_max, gripper_torque_max 1.5 N*m on a
        # DM_J4310 driving 0.088 m of stroke over 5.03 rad -> ~86 N squeeze (ideal transmission)
        "joint_torque_max": [30.0, 40.0, 30.0, 15.0, 10.0, 10.0], "grip_N": 86.0,
        "finger_stiffness": 2300.0, "finger_damping": 100.0, "finger_max_force": 86.0,
    },
    "franka": {
        "usd": f"{E}/assets/robots/franka/Franka.usd",
        "urdf": f"{E}/assets/robots/franka/panda.urdf",
        "descriptor": f"{HERE}/descriptors/franka_descriptor.yaml",
        "flange": "panda_hand",
        "joint_vel_max": [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61],   # rad/s, Franka FCI specs
        "arm_joints": [f"panda_joint{i}" for i in range(1, 8)],
        "finger_mimic": True,
        "finger_joints": ["panda_finger_joint1", "panda_finger_joint2"],
        "finger_open": [0.04, 0.04], "finger_closed": [-0.01, -0.01], "finger_limit": [0.0, 0.0], "max_width": 0.08,
        "tip_offset": np.array([0.0, 0.0, 0.1113]),    # finger ends 11.23 cm along panda_hand z (mesh), less 1 mm
        "approach": np.array([0.0, 0.0, 1.0]),
        "close_axis": np.array([0.0, 1.0, 0.0]),
        # Balanced tabletop home pose (z_tip ~ 0.38m, pitch ~ 0°, full arm framed cleanly matching UR5e)
        "home_q": [0.0, -0.42, 0.0, -2.45, 0.0, 2.03, 0.785],
        "arm_stiffness": 4000.0, "arm_damping": 80.0, "arm_max_force": 87.0,
        "joint_torque_max": [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0],   # Franka FCI robot specifications
        "grip_N": 70.0,                                                       # Franka Hand continuous grasp force
        "finger_stiffness": 2000.0, "finger_damping": 100.0, "finger_max_force": 70.0,
        "seed_lo": [-2.0, -1.2, -2.0, -2.9, -2.0, 0.5, -2.0], "seed_hi": [2.0, 1.2, 2.0, -0.4, 2.0, 3.0, 2.0],
    },
    "ur5e": {   # Universal Robots UR5e + Robotiq 2F-85 (NVIDIA Isaac Sim 5.1 asset, Gripper variant)
        "usd": f"{E}/assets/robots/ur5e/ur5e.usd",
        "variants": {"Gripper": "Robotiq_2f_85"},
        "urdf": f"{E}/assets/robots/ur5e/ur5e_lula.urdf",
        "descriptor": f"{HERE}/descriptors/ur5e_descriptor.yaml",
        "flange": "wrist_3_link",
        "joint_vel_max": [3.14] * 6,   # rad/s, UR5e datasheet: 180 deg/s every joint
        "arm_joints": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
                       "wrist_3_joint"],
        "finger_joints": ["finger_joint"],                 # the other Robotiq joints mimic it
        "finger_open": [0.0], "finger_closed": [0.80], "max_width": 0.085,
        # knuckle drive cap = grip_N x 0.4 N*m/N: measured 84 N per pad on the bottle test (pad force is steeply
        # nonlinear in the cap: cap 30 -> 40 N, 40 -> 84 N, 50 -> 766 N; kept at 40, inside the 2F-85's 20-235 N)
        "keep_finger_drive": True, "finger_force_scale": 0.4,
        "pad_links": ("inner_finger", "outer_finger", "knuckle"),
        "refit_joints": ("robot_gripper_joint",),
        # the 2F-85's pads sweep down as they close: 14.8 cm from the wrist open, 16.2 cm closed. The fingertip
        # point is where the pads meet when closed (they come down onto a thin object from above as they close)
        "tip_offset": np.array([0.0, 0.0, 0.161]),
        "approach": np.array([0.0, 0.0, 1.0]),
        "close_axis": np.array([1.0, 0.0, 0.0]),        # fingers sit at x = +-5-7 cm
        # Straight forward-facing natural tabletop home pose (q2=-82°, q3=-92°, q4=-96° -> z_tip~0.37m, y~-0.17m matching Franka)
        "home_q": [3.14159265, -1.431170, -1.605703, -1.675516, 1.57079633, 0.0],
        "arm_stiffness": 6000.0, "arm_damping": 120.0, "arm_max_force": 150.0,
        "joint_torque_max": [150.0, 150.0, 150.0, 28.0, 28.0, 28.0],   # UR e-Series joint sizes 3/3/3/1/1/1
        "grip_N": 100.0,                                                # Robotiq 2F-85: 20-235 N, set to 100 N
        "finger_stiffness": 0.0, "finger_damping": 0.0, "finger_max_force": 100.0,
        "seed_lo": [-3.1, -3.1, -3.1, -3.1, -3.1, -3.1], "seed_hi": [3.1, 0.0, 3.1, 3.1, 3.1, 3.1],
    },
    "yam": {   # I2RT YAM with its linear gripper (i2rt URDF -> USD with Isaac's URDF importer)
        "usd": f"{E}/assets/robots/yam/yam.usd",
        "urdf": f"{E}/assets/robots/yam/yam.urdf",
        "descriptor": f"{HERE}/descriptors/yam_descriptor.yaml",
        "flange": "gripper",
        "joint_vel_max": [5.0] * 6,    # rad/s, ASSUMED (URDF velocity=1 is a placeholder; i2rt publishes none)
        "arm_joints": [f"joint{i}" for i in range(1, 7)],
        "finger_mimic": True,
        "tip_pads": None,   # flat fingertip pads tried (0.022, 0.002): fixed layout 3/3 but random 3/12 vs 14/20 without
        "finger_joints": ["joint7", "joint8"],
        "finger_open": [-0.04695, -0.04695], "finger_closed": [0.01, 0.01], "finger_limit": [0.0, 0.0], "max_width": 0.094,   # q=0: fingers meet
        "tip_offset": np.array([0.0, 0.0, 0.1458]),    # finger ends 14.68 cm along the gripper frame z (mesh), less 1 mm
        "approach": np.array([0.0, 0.0, 1.0]),
        "close_axis": np.array([1.0, 0.0, 0.0]),        # fingers sit at x = +-4.45 cm
        "home_q": [0.0, 0.02, 0.02, 0.0, 0.0, 0.0],   # v5.9 RoboDojo/RoboTwin parallel tabletop pose (horizontal z~18.1 cm)
        "arm_stiffness": 4400.0, "arm_damping": 40.0, "arm_max_force": 100.0,
        "joint_torque_max": [30.0, 40.0, 30.0, 15.0, 10.0, 10.0],  # DM4340 x3 / DM4310 x3 realistic torque cap (matching X5)
        "grip_N": 50.0,                      # i2rt default limit_gripper_force = 50 N
        # the official URDF carries only STL meshes (CAD-export colours, which the importer dropped: the arm
        # Real I2RT YAM multi-part anodized aluminum & CNC metallic appearance (URDF STLs carry no textures).
        # Each entry is (rgb, metallic, roughness, clearcoat).
        "look": {
            "default":   ((0.055, 0.058, 0.064), 0.70, 0.34, 0.15),
            "base":      ((0.085, 0.090, 0.098), 0.74, 0.36, 0.12),
            "link1":     ((0.180, 0.190, 0.205), 0.85, 0.26, 0.22),
            "link2":     ((0.032, 0.035, 0.040), 0.62, 0.34, 0.18),
            "link3":     ((0.150, 0.160, 0.175), 0.82, 0.27, 0.20),
            "link4":     ((0.042, 0.046, 0.052), 0.66, 0.32, 0.18),
            "link5":     ((0.640, 0.660, 0.690), 0.92, 0.20, 0.25),
            "gripper":   ((0.105, 0.112, 0.125), 0.78, 0.28, 0.18),
            "tip_left":  ((0.360, 0.380, 0.410), 0.70, 0.38, 0.10),
            "tip_right": ((0.360, 0.380, 0.410), 0.70, 0.38, 0.10),
        },
        "finger_stiffness": 2300.0, "finger_damping": 100.0, "finger_max_force": 50.0,
        "seed_lo": [-2.0, 0.0, 0.0, -1.6, -1.5, -2.0], "seed_hi": [2.0, 3.5, 3.0, 1.5, 1.5, 2.0],
    },
}

# Mounting: (x, y) of each base, facing +y (shared with layout generation, see reach.py)
from reach import MOUNTS  # noqa: E402


def _quat_wxyz(q):
    return np.array([q.GetReal(), *q.GetImaginary()])


def _rot(q):
    """3x3 rotation matrix (columns = local axes in world) of a Gf.Quatd."""
    return np.stack([es.rotate(q, e) for e in np.eye(3)], 1)


def _quat_from_rot(R):
    """Gf.Quatd from a 3x3 rotation matrix whose columns are the local axes in world."""
    R = np.asarray(R, float)
    m = Gf.Matrix4d(1.0)
    m.SetRotateOnly(Gf.Matrix3d(*[float(v) for v in R.T.flatten()]))  # Gf rows = local axes (row-vector convention)
    return Gf.Quatd(m.ExtractRotationQuat())


class Kin:
    """Stage-free kinematics of one mounted arm: EvoTable gripper pose <-> flange pose, Lula IK."""

    def __init__(self, robot, base_p, base_yaw):
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
        self.spec = ROBOTS[robot]
        self.base_p = np.asarray(base_p, float)
        self.base_q = es.yaw_quat(base_yaw)
        self.ik = LulaKinematicsSolver(robot_description_path=self.spec["descriptor"], urdf_path=self.spec["urdf"])
        self.ik.set_robot_base_pose(self.base_p, _quat_wxyz(self.base_q))
        self.rng = np.random.default_rng(0)
        a, c = self.spec["approach"], self.spec["close_axis"]          # flange-frame vectors
        # M maps flange-frame coordinates to gripper-frame coordinates: M a = -z, M c = y, M (c x a) = (y x -z)
        Fb = np.stack([a, c, np.cross(c, a)], 1)
        Gb = np.stack([np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), np.cross(np.array([0, 1.0, 0]), np.array([0, 0, -1.0]))], 1)
        self.M = Gb @ np.linalg.inv(Fb)                                # R_F = R_G @ M

    def home(self):
        """Home joints: the spec's, or the IK solution for a ready pose (fingertips down, 25 cm in front of the
        base, 30 cm above the table)."""
        if self.spec.get("home_q") is not None:
            return np.array(self.spec["home_q"], float)
        fwd = es.rotate(self.base_q, (1.0, 0.0, 0.0))
        q = None
        for ahead, up in ((0.15, 0.35), (0.18, 0.32), (0.22, 0.30), (0.25, 0.30)):
            q = self.solve(self.base_p + ahead * fwd + np.array([0, 0, up]), es.yaw_quat(0), n_restarts=40, tols=(0.05,),
                           max_tilt=15.0)
            if q is not None:
                break
        if q is None:
            raise RuntimeError(f"no home pose for {self.spec['urdf']}")
        return q

    def flange_goal(self, tip, quat):
        R_F = _rot(Gf.Quatd(quat)) @ self.M
        p_F = np.asarray(tip, float) - R_F @ self.spec["tip_offset"]
        return p_F, _quat_wxyz(_quat_from_rot(R_F))

    TILTS = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0)

    def solve(self, tip, quat, q_seed=None, n_restarts=8, tols=None, max_tilt=None, only=None):
        """Joints putting the fingertips at `tip` with palm orientation `quat`. If that exact orientation is out
        of reach, the hand may pitch about its closing axis (the pinch still closes across the same direction)
        by up to max_tilt degrees (spec, default 45), smallest tilt first. Returns None if nothing reaches."""
        max_tilt = self.spec.get("max_tilt", 45.0) if max_tilt is None else max_tilt
        fixed = ([np.asarray(q_seed, float)] if q_seed is not None else []) + \
            ([np.asarray(self.spec["home_q"], float)] if self.spec.get("home_q") is not None else [])
        rand = [self.rng.uniform(self.spec["seed_lo"], self.spec["seed_hi"]) for _ in range(n_restarts)]
        q0 = Gf.Quatd(quat)
        flip = Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 0, 1), 180.0).GetQuat())   # a parallel pinch is symmetric
        cands = [only] if only is not None else [(t, f) for t in self.TILTS if abs(t) <= max_tilt for f in (False, True)]
        for k, (tilt, fl) in enumerate(cands):
            qt = q0 * flip if fl else q0
            qt = qt * Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 1, 0), tilt).GetQuat()) if tilt else qt
            p_F, q_F = self.flange_goal(tip, qt)
            seeds = fixed + (rand if k < 2 else rand[:3])
            for tol in (tols or (0.05,)):
                for ws in seeds:
                    q, ok = self.ik.compute_inverse_kinematics(self.spec["flange"], p_F, q_F, warm_start=ws,
                                                               position_tolerance=0.001, orientation_tolerance=tol)
                    if ok:
                        self.last_tilt = tilt
                        self.last_cand = (tilt, fl)
                        return np.asarray(q, float)
        return None


class ArmGripper:
    def _apply_look(self, st, x):
        """Render-only appearance for robots whose asset has no materials: a PBR preview material per link,
        bound on every mesh (the "physics"-purpose pad materials are separate bindings and are untouched)."""
        from pxr import Sdf, UsdShade
        mats = {}
        for key, spec_val in self.spec["look"].items():
            if isinstance(spec_val, tuple) and len(spec_val) == 4 and isinstance(spec_val[0], tuple):
                rgb, metallic, roughness, clearcoat = spec_val
            else:
                rgb, metallic, roughness, clearcoat = spec_val, 0.35, 0.45, 0.0
            m = UsdShade.Material.Define(st, f"{self.mount}_look_{key}")
            sh = UsdShade.Shader.Define(st, f"{self.mount}_look_{key}/shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
            if clearcoat > 0:
                sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
                sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.20)
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            mats[key] = m
        # Prefer more specific link keys first (e.g. tip_left before tip)
        keys = sorted((k for k in mats if k != "default"), key=len, reverse=True)
        for p in Usd.PrimRange(x.GetPrim()):
            if not p.IsA(UsdGeom.Mesh):
                continue
            path = str(p.GetPath()).lower()
            key = next((k for k in keys if f"/{k}/" in path or path.endswith(f"/{k}") or f"/{k}_" in path), "default")
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mats[key], UsdShade.Tokens.strongerThanDescendants)

    def __init__(self, scene, name, robot="x5", base_xy=None, base_yaw=90.0):
        self.scene, self.name, self.spec = scene, name, ROBOTS[robot]
        st = scene.st
        # mount Xform (our transform) with the robot referenced under it: the asset authors its own op order on
        # its root prim, which would swallow a transform written there
        self.mount = f"/World/robot_{name}"
        self.root = f"{self.mount}/robot"
        mnt = UsdGeom.Xform.Define(st, self.mount)
        x = UsdGeom.Xform.Define(st, self.root)
        x.GetPrim().GetReferences().AddReference(self.spec["usd"])
        for vs, sel in self.spec.get("variants", {}).items():
            x.GetPrim().GetVariantSet(vs).SetVariantSelection(sel)
        bx, by = base_xy if base_xy is not None else MOUNTS[robot][name]
        self.base_p = np.array([bx, by, 0.002])
        self.base_q = es.yaw_quat(base_yaw)
        xf = UsdGeom.Xformable(mnt)
        xf.AddTranslateOp().Set(Gf.Vec3d(*self.base_p))
        xf.AddRotateZOp().Set(float(base_yaw))
        scene.app.update()
        roots = sorted((str(p.GetPath()) for p in Usd.PrimRange(x.GetPrim()) if p.HasAPI(UsdPhysics.ArticulationRootAPI)),
                       key=lambda q: q.count("/"))
        self.art_root = roots[0]
        # a tool brought in as its own articulation (e.g. the Robotiq 2F-85 on the UR5e) stays one: it is bolted
        # to the wrist by an ordinary fixed joint, and its finger joint is driven through its own articulation
        self.tool_root = roots[1] if len(roots) > 1 else None
        # joints that bolt a tool to the wrist: author their frames from the bodies' current relative pose
        for jn in self.spec.get("refit_joints", ()):
            for p in Usd.PrimRange(x.GetPrim()):
                if p.IsA(UsdPhysics.Joint) and p.GetName() == jn:
                    j = UsdPhysics.Joint(p)
                    b0, b1 = str(j.GetBody0Rel().GetTargets()[0]), str(j.GetBody1Rel().GetTargets()[0])
                    rel = es.world_mat(st, b1) * es.world_mat(st, b0).GetInverse()   # body1 pose in body0's frame
                    tr, rq = rel.ExtractTranslation(), rel.ExtractRotationQuat()
                    j.GetLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in tr]))
                    j.GetLocalRot0Attr().Set(Gf.Quatf(float(rq.GetReal()), *[float(v) for v in rq.GetImaginary()]))
                    j.GetLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
                    j.GetLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        # fix the base like Isaac Lab's fix_root_link: a fixed joint (body0 = world) whose world-side frame equals the
        # root link's current world pose, defined under the root link itself; gravity off on the arm links
        anchored = any(p.IsA(UsdPhysics.Joint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets()
                       for p in Usd.PrimRange(x.GetPrim()))
        self.joint_report = []
        for p in Usd.PrimRange(x.GetPrim()):
            if p.IsA(UsdPhysics.Joint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets():
                # the asset's own world anchor was authored at the asset origin: move its world-side frame to
                # where the mount puts the base
                j = UsdPhysics.Joint(p)
                b1 = str(j.GetBody1Rel().GetTargets()[0])
                m = es.world_mat(st, b1)
                tr, rq = m.ExtractTranslation(), m.ExtractRotationQuat()
                j.GetLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in tr]))
                j.GetLocalRot0Attr().Set(Gf.Quatf(float(rq.GetReal()), *[float(v) for v in rq.GetImaginary()]))
                j.GetLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
                j.GetLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        if not anchored:
            m = es.world_mat(st, self.art_root)
            tr = m.ExtractTranslation()
            rq = m.ExtractRotationQuat()
            fj = UsdPhysics.FixedJoint.Define(st, f"{self.art_root}/FixedJoint")
            fj.CreateBody1Rel().SetTargets([self.art_root])
            fj.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in tr]))
            fj.CreateLocalRot0Attr(Gf.Quatf(float(rq.GetReal()), *[float(v) for v in rq.GetImaginary()]))
            fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        for p in Usd.PrimRange(x.GetPrim()):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):   # (the tool too: it is carried by the arm, as RoboDojo does)
                PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
        self.anchored_in_asset = anchored
        self.kin = Kin(robot, self.base_p, base_yaw)
        self.M = self.kin.M
        self.home_q = self.kin.home()
        # agent episodes (agent_env.py): a start pose out of the front camera, EVOTABLE_START_Q_<ROBOT>="q1,q2,..."
        # (radians). It replaces the home pose for the whole episode; scripted oracle runs never set it
        ov = os.environ.get("EVOTABLE_START_Q_" + robot.upper())
        self.ready_q = None
        if ov:
            self.ready_q = self.home_q            # the usual home pose: unpark() goes there before the first move
            self.home_q = np.array([float(v) for v in ov.split(",")], float)
        # home pose as the authored joint state and drive target (PhysX builds the articulation from it)
        home = dict(zip(self.spec["arm_joints"], self.home_q))
        for p in Usd.PrimRange(x.GetPrim()):
            if p.GetName() in home and p.IsA(UsdPhysics.RevoluteJoint):
                deg = math.degrees(home[p.GetName()])
                PhysxSchema.JointStateAPI.Apply(p, "angular").CreatePositionAttr(deg)
                UsdPhysics.DriveAPI.Apply(p, "angular").CreateTargetPositionAttr(deg)
        # joint limits the asset leaves open (the IK's URDF carries the same ones)
        jl = self.spec.get("joint_limits_deg", {})
        for p in Usd.PrimRange(x.GetPrim()):
            if p.GetName() in jl and p.IsA(UsdPhysics.RevoluteJoint):
                rj = UsdPhysics.RevoluteJoint(p)
                rj.GetLowerLimitAttr().Set(float(jl[p.GetName()][0]))
                rj.GetUpperLimitAttr().Set(float(jl[p.GetName()][1]))
        # joint speed limits from the spec (some assets carry URDF placeholders, e.g. the YAM's 1 rad/s)
        jv = self.spec.get("joint_vel_max")
        if jv:
            for p in Usd.PrimRange(x.GetPrim()):
                if p.GetName() in self.spec["arm_joints"] and p.IsA(UsdPhysics.RevoluteJoint):
                    PhysxSchema.PhysxJointAPI.Apply(p).CreateMaxJointVelocityAttr(
                        float(math.degrees(jv[self.spec["arm_joints"].index(p.GetName())])))
        # drive gains
        for p in ([] if os.environ.get("ARM_NO_GAINS") else Usd.PrimRange(x.GetPrim())):
            if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in self.spec["arm_joints"]:
                d = UsdPhysics.DriveAPI.Apply(p, "angular")
                self.drive_types = getattr(self, "drive_types", set()) | {str(d.GetTypeAttr().Get())}
                d.CreateTypeAttr().Set("force")       # imported URDFs often author "acceleration" drives (inertia-scaled)
                # PhysX angular gains are per degree
                d.CreateStiffnessAttr(self.spec["arm_stiffness"] * math.pi / 180)
                d.CreateDampingAttr(self.spec["arm_damping"] * math.pi / 180)
                jt = self.spec.get("joint_torque_max")
                d.CreateMaxForceAttr(float(jt[self.spec["arm_joints"].index(p.GetName())]) if jt else self.spec["arm_max_force"])
            if p.GetName() in self.spec["finger_joints"] and self.spec.get("keep_finger_drive"):
                d = UsdPhysics.DriveAPI.Apply(p, "angular" if p.IsA(UsdPhysics.RevoluteJoint) else "linear")
                self.drive_types = getattr(self, "drive_types", set()) | {"finger(kept):" + str(d.GetTypeAttr().Get())}
                d.CreateTypeAttr().Set("force")
            if (p.GetName() in self.spec["finger_joints"] and not self.spec.get("keep_finger_drive")
                    and (p.IsA(UsdPhysics.PrismaticJoint) or p.IsA(UsdPhysics.RevoluteJoint))):
                d = UsdPhysics.DriveAPI.Apply(p, "linear" if p.IsA(UsdPhysics.PrismaticJoint) else "angular")
                self.drive_types = getattr(self, "drive_types", set()) | {"finger:" + str(d.GetTypeAttr().Get())}
                d.CreateTypeAttr().Set("force")
                d.CreateStiffnessAttr(self.spec["finger_stiffness"])
                d.CreateDampingAttr(self.spec["finger_damping"])
                d.CreateMaxForceAttr(self.spec["finger_max_force"])
        # one motor drives both fingers (X5, YAM, Franka Hand): the second finger mimics the first (q2 = q1) and only
        # the first is driven. Independent capped drives let a held object drift sideways until one finger hits its
        # limit; with the coupling the squeeze is shared, so the first finger's cap is twice the squeeze force.
        # off by default: with PhysX mimic joints the squeeze came out well below the cap on Franka/YAM (12-22 N for
        # 70/50 N); independent force-capped drives give the vendor force exactly (bottle test), and the YAM's
        # sideways drift turned out to be its convex-hull finger colliders, now convex-decomposed
        self.mimic = bool(self.spec.get("finger_mimic")) and bool(os.environ.get("ARM_MIMIC"))
        if self.mimic:
            fj = {p.GetName(): p for p in Usd.PrimRange(x.GetPrim()) if p.GetName() in self.spec["finger_joints"]}
            lead, follow = fj[self.spec["finger_joints"][0]], fj[self.spec["finger_joints"][1]]
            mj = PhysxSchema.PhysxMimicJointAPI.Apply(follow, "rotX")
            mj.CreateReferenceJointRel().SetTargets([lead.GetPath()])
            mj.CreateGearingAttr(-1.0)
            mj.CreateOffsetAttr(0.0)
            dfo = UsdPhysics.DriveAPI.Apply(follow, "linear")
            dfo.GetStiffnessAttr().Set(0.0); dfo.GetDampingAttr().Set(0.0); dfo.GetMaxForceAttr().Set(0.0)
            dle = UsdPhysics.DriveAPI.Apply(lead, "linear")
            dle.GetMaxForceAttr().Set(2.0 * float(self.spec["finger_max_force"]))
            # stiff enough that the vendor force cap, not stiffness x overshoot, limits the squeeze
            dle.GetStiffnessAttr().Set(20.0 * float(self.spec["finger_stiffness"]))
        self.flange_path = next(str(p.GetPath()) for p in Usd.PrimRange(x.GetPrim()) if p.GetName() == self.spec["flange"])
        # flat fingertip pads (thin boxes on the inner faces of the tips) for fingers whose collision mesh is a
        # tapered wedge: decomposed wedge tips make few, unstable contacts and a pinched bar slips out at mu 1.2
        if self.spec.get("tip_pads"):
            self._add_tip_pads(st, x)
        # rubber finger pads, as on the floating gripper (mu 1.2, combine max): every collider below a finger body
        pad = es.material(st, f"{self.mount}_padMat", float(os.environ.get("ARM_PAD_MU", 1.2)), combine="max")
        # instanced prototypes do not see bindings made outside them: un-instance the robot's prims first
        for _ in range(4):
            inst = [p for p in Usd.PrimRange(x.GetPrim(), Usd.TraverseInstanceProxies()) if p.IsInstance()]
            if not inst:
                break
            for p in inst:
                p.SetInstanceable(False)
        if self.spec.get("look"):
            self._apply_look(st, x)
        fin_bodies = set()
        for p in Usd.PrimRange(x.GetPrim()):
            if p.IsA(UsdPhysics.Joint) and p.GetName() in self.spec["finger_joints"]:
                fin_bodies.update(str(t) for t in UsdPhysics.Joint(p).GetBody1Rel().GetTargets())
        fin_bodies.update(str(p.GetPath()) for p in Usd.PrimRange(x.GetPrim())
                          if p.HasAPI(UsdPhysics.RigidBodyAPI) and any(k in p.GetName().lower() for k in self.spec.get("pad_links", ())))
        self.n_pads = 0
        if os.environ.get("ARM_NO_PADS"):
            fin_bodies = set()
        for b in fin_bodies:
            for p in Usd.PrimRange(st.GetPrimAtPath(b), Usd.TraverseInstanceProxies()):
                if p.HasAPI(UsdPhysics.CollisionAPI) or (p.IsA(UsdGeom.Gprim) and "/collisions/" in str(p.GetPath())):
                    tgt = p if not p.IsInstanceProxy() else st.GetPrimAtPath(b)
                    UsdShade.MaterialBindingAPI.Apply(tgt).Bind(pad, UsdShade.Tokens.strongerThanDescendants, "physics")
                    pc = PhysxSchema.PhysxCollisionAPI.Apply(tgt)
                    pc.CreateTorsionalPatchRadiusAttr(float(os.environ.get("ARM_PAD_PATCH", 0.005)))
                    pc.CreateMinTorsionalPatchRadiusAttr(float(os.environ.get("ARM_PAD_PATCH", 0.005)))
                    self.n_pads += 1
                    self.pad_proxy = getattr(self, "pad_proxy", 0) + int(p.IsInstanceProxy())
        self.art = None
        self.q_target = np.array(self.home_q, float)
        self.f_frac = 1.0
        self._max_force = self.spec["finger_max_force"]
        self.unreachable = 0
        self.quat = es.yaw_quat(0)

    def _add_tip_pads(self, st, x):
        zlen, th = self.spec["tip_pads"]          # pad length back from the fingertip, pad thickness (m)
        Ff = np.array(es.world_mat(st, self.flange_path))
        Fi = np.linalg.inv(Ff)
        bodies = {}
        for p in Usd.PrimRange(x.GetPrim()):
            if p.IsA(UsdPhysics.Joint) and p.GetName() in self.spec["finger_joints"]:
                bodies[p.GetName()] = str(UsdPhysics.Joint(p).GetBody1Rel().GetTargets()[0])
        zend = float(self.spec["tip_offset"][2]) + 0.001
        self.n_tip_pads = 0
        for jn, b in bodies.items():
            P = es.mesh_points_world(st, b)
            L = (np.c_[P, np.ones(len(P))] @ Fi)[:, :3]
            T = L[L[:, 2] > zend - zlen]
            # inner face: the side of the tip facing the gripper centre line (x = 0 in the flange frame)
            xin = T[:, 0].max() if np.median(T[:, 0]) < 0 else T[:, 0].min()
            sgn = -1.0 if np.median(T[:, 0]) < 0 else 1.0      # pad body extends away from the centre line
            ylo, yhi = T[:, 1].min(), T[:, 1].max()
            ctr_f = np.array([xin + sgn * th / 2, (ylo + yhi) / 2, zend - zlen / 2, 1.0])
            Bw = np.array(es.world_mat(st, b))
            ctr_b = (ctr_f @ Ff @ np.linalg.inv(Bw))[:3]
            R_fb = (Ff[:3, :3] @ np.linalg.inv(Bw)[:3, :3])         # flange axes in body coordinates (rows)
            lm = Gf.Matrix4d(1.0)
            for r, size in enumerate((th, (yhi - ylo), zlen)):
                v = R_fb[r] / np.linalg.norm(R_fb[r])
                lm.SetRow3(r, Gf.Vec3d(*(v * size)))
            lm.SetRow3(3, Gf.Vec3d(*ctr_b))
            pad = UsdGeom.Cube.Define(st, f"{b}/tip_pad")
            pad.CreateSizeAttr(1.0)
            pad.AddTransformOp().Set(lm)
            pad.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
            self.n_tip_pads += 1
            if os.environ.get("EVOTABLE_VERBOSE"):
                pm, px = es.aabb(pad.GetPrim())
                pmf = (np.c_[np.array([pm, px]), np.ones(2)] @ Fi)[:, :3]
                print(f"   TIP PAD {jn}: flange-frame corners {np.round(pmf, 4).tolist()} (meant centre {np.round(ctr_f[:3], 4)}, "
                      f"x {th*1000:.0f} mm, y {(yhi-ylo)*100:.1f} cm, z {zlen*100:.1f} cm)", flush=True)

    # ------------------------------------------------------------------ lifecycle
    def initialize(self):
        if os.environ.get("ARM_NO_INIT"):
            return
        from isaacsim.core.prims import SingleArticulation
        # assets that put ArticulationRootAPI on their world joint are addressed by the robot prim
        rp = self.scene.st.GetPrimAtPath(self.art_root)
        self.art = SingleArticulation(self.root if rp.IsA(UsdPhysics.Joint) else self.art_root)
        self.art.initialize()
        names = list(self.art.dof_names)
        self.i_arm = [names.index(j) for j in self.spec["arm_joints"]]
        self.fart = self.art
        if self.tool_root is not None and not all(j in names for j in self.spec["finger_joints"]):
            self.fart = SingleArticulation(self.tool_root)
            self.fart.initialize()
        fnames = list(self.fart.dof_names)
        self.i_fin = [fnames.index(j) for j in self.spec["finger_joints"]]
        if self.fart is self.art:
            self.idx = np.array(self.i_arm + self.i_fin)
            self.art.set_joint_positions(self._targets(), joint_indices=self.idx)
        else:
            self.idx = np.array(self.i_arm)
            self.art.set_joint_positions(self.q_target, joint_indices=self.idx)
            self.fart.set_joint_positions(self._finger_targets(), joint_indices=np.array(self.i_fin))
        self._apply()
        self.set_force(self.spec["finger_max_force"])   # assets that keep their own finger drive get the vendor force too
        self.quat = self._gripper_quat_from_flange()

    def _apply(self):
        if self.art is None:
            return
        from isaacsim.core.utils.types import ArticulationAction
        if self.fart is self.art:
            self.art.apply_action(ArticulationAction(joint_positions=self._targets(), joint_indices=self.idx))
        else:
            self.art.apply_action(ArticulationAction(joint_positions=self.q_target, joint_indices=self.idx))
            self.fart.apply_action(ArticulationAction(joint_positions=self._finger_targets(), joint_indices=np.array(self.i_fin)))

    def _finger_targets(self):
        """Fully closed: the overdriven target (full grip force). Partly open: width maps linearly between the
        real closed limit (fingers touching) and the open limit."""
        o, c = np.array(self.spec["finger_open"], float), np.array(self.spec["finger_closed"], float)
        if self.f_frac <= 0.0:
            return c
        lim = np.array(self.spec.get("finger_limit", self.spec["finger_closed"]), float)
        return lim + self.f_frac * (o - lim)

    def _targets(self):
        return np.concatenate([self.q_target, self._finger_targets()])

    def finger_positions(self):
        return self.fart.get_joint_positions()[self.i_fin]

    # ------------------------------------------------------------------ geometry
    def _flange_pose(self):
        m = np.array(es.world_mat(self.scene.st, self.flange_path))
        return m[3, :3], m[:3, :3].T  # position, rotation (columns = flange axes in world)

    def _gripper_quat_from_flange(self):
        _, R_F = self._flange_pose()
        return _quat_from_rot(R_F @ np.linalg.inv(self.M))

    def tip(self):
        p, R = self._flange_pose()
        return p + R @ self.spec["tip_offset"]

    def solve(self, tip, quat):
        return self.kin.solve(tip, quat, q_seed=self.q_target)

    # ------------------------------------------------------------------ Gripper interface
    def move(self, tip=None, quat=None, speed=0.25, rot_speed=90.0):
        quat = Gf.Quatd(quat) if quat is not None else Gf.Quatd(self.quat)
        tip = self.tip() if tip is None else np.asarray(tip, float)
        tr = getattr(self.scene, "tip_trace", None)
        if tr is not None:
            c = self.scene.frame.Finv(tip[:2])
            tr.append([self.name, round(float(c[0]), 3), round(float(c[1]), 3), round(float(tip[2]), 3)])
        orig_tip = tip.copy()
        q_goal = self.solve(tip, quat)
        goal_cand = getattr(self.kin, "last_cand", (0.0, False))
        while q_goal is None and tip[2] > 0.16:   # high travel / retreat point out of reach: go lower
            tip = tip + np.array([0, 0, -0.04])
            q_goal = self.solve(tip, quat)
            goal_cand = getattr(self.kin, "last_cand", (0.0, False))
        if q_goal is None:
            self.unreachable += 1
            raise Unreachable(f"{self.name}: no IK solution for tip {np.round(orig_tip, 3)}")
        # straight-line fingertip path (as the floating gripper moves): IK waypoints every 3 cm / 15 deg,
        # each warm-started from the previous; falls back to plain joint interpolation if a waypoint fails
        q0 = self.q_target.copy()
        p0, quat0 = self.tip(), Gf.Quatd(self.quat)
        dist = float(np.linalg.norm(tip - p0))
        ang = abs(Gf.Rotation(quat0.GetInverse() * quat).GetAngle())
        n_wp = int(max(dist / 0.03, ang / 15.0))
        self.line_fail = None
        path = [q0]
        for k in range(1, n_wp):
            t = k / n_wp
            qk = Gf.Slerp(t, quat0, quat)
            sol = self.kin.solve(p0 + (tip - p0) * t, qk, q_seed=path[-1], n_restarts=0, only=goal_cand)
            if sol is None or np.max(np.abs(sol - path[-1])) > 0.6:   # IK branch jump: give up on the line
                self.line_fail = (k, n_wp, "noIK" if sol is None else "jump")
                path = [q0]
                break
            path.append(sol)
        if len(path) > 1:   # finish on the same IK branch as the line
            end = self.kin.solve(tip, quat, q_seed=path[-1], n_restarts=0, only=goal_cand)
            if end is not None and np.max(np.abs(end - path[-1])) <= 0.6:
                q_goal = end
        path.append(q_goal)
        seg = np.array([np.max(np.abs(b - a)) for a, b in zip(path[:-1], path[1:])])
        vmax = np.asarray(self.spec.get("joint_vel_max") or [2.0] * len(q0), float) * 0.6
        t_joint = float(np.sum([np.max(np.abs(b - a) / vmax) for a, b in zip(path[:-1], path[1:])]))
        n = max(4, int(max(dist / speed, ang / rot_speed, math.degrees(seg.sum()) / 120.0, t_joint) / es.DT))
        cum = np.concatenate([[0], np.cumsum(seg)]) / max(seg.sum(), 1e-9)

        def cb(i):
            t = (i + 1) / n
            k = min(int(np.searchsorted(cum, t, side="right")) - 1, len(path) - 2)
            u = (t - cum[k]) / max(cum[k + 1] - cum[k], 1e-9)
            self.q_target = path[k] + (path[k + 1] - path[k]) * min(max(u, 0.0), 1.0)
        dev = [0.0]
        seg_dir = (tip - p0) / max(dist, 1e-9)

        def cb2(i):
            cb(i)
            if i % 10 == 0 and dist > 0.02:
                d_ = self.tip() - p0
                dev[0] = max(dev[0], float(np.linalg.norm(d_ - seg_dir * (d_ @ seg_dir))))
        self.scene.step(n, cb2)
        self.settle()
        self.last_track_err = float(np.linalg.norm(self.tip() - tip))
        if self.art is not None:   # a joint far from its target means the arm is blocked (contact): say so
            jerr = np.abs(np.asarray(self.art.get_joint_positions()[self.i_arm]) - self.q_target)
            self.last_joint_err = float(np.degrees(jerr.max()))
            if self.last_joint_err > 10 and os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   ARM {self.name}: blocked, joint {int(np.argmax(jerr)) + 1} off target by {self.last_joint_err:.0f} deg", flush=True)
        # end where commanded: if the drives settled off target (underdamped light links, contact), re-solve from the
        # measured joints and creep the rest of the way (as a real controller's final servo would)
        for _ in range(3):
            if self.last_track_err <= 0.003 or self.art is None:
                break
            qa = np.asarray(self.art.get_joint_positions()[self.i_arm], float)
            p_now, R_now = self.kin.ik.compute_forward_kinematics(self.spec["flange"], qa)
            err = tip - self.tip()
            q_fix = self.kin.solve(tip + err * 0.5, quat, q_seed=self.q_target, n_restarts=0, only=goal_cand)
            if q_fix is None:
                break
            q0b = self.q_target.copy()
            m_ = 40

            def cb3(i, q0b=q0b, q_fix=q_fix):
                self.q_target = q0b + (q_fix - q0b) * (i + 1) / m_
            self.scene.step(m_, cb3)
            self.settle()
            self.last_track_err = float(np.linalg.norm(self.tip() - tip))
        self.line_dev = dev[0]
        self.quat = quat

    def settle(self, tol=0.004, max_steps=150):
        """Step until the arm joints are within tol (rad) of their targets (at least 10 steps)."""
        self.scene.step(10)
        for _ in range(max_steps // 10):
            if self.art is None or np.max(np.abs(self.art.get_joint_positions()[self.i_arm] - self.q_target)) < tol:
                return
            self.scene.step(10)

    def set_compliance(self, scale=1.0):
        """Impedance-style hold: scale the arm joints' position-drive stiffness and damping (1 = nominal). A real arm
        does the same with joint impedance / MIT-mode gains; used to press lightly on things."""
        if self.art is None:
            return
        ctl = self.art.get_articulation_controller()
        if not hasattr(self, "_gains0"):
            kp, kd = ctl.get_gains()
            self._gains0 = (np.array(kp, float).copy(), np.array(kd, float).copy())
        kp, kd = self._gains0[0].copy(), self._gains0[1].copy()
        kp[self.i_arm] *= scale
        kd[self.i_arm] *= max(scale, 0.05) ** 0.5
        ctl.set_gains(kps=kp, kds=kd)

    def park(self):
        """Return to the home joint pose (out of the other arm's way): straight up 8 cm first, then in joint space."""
        try:
            self.move(self.tip() + np.array([0, 0, 0.08]))
        except Unreachable:
            pass
        q0, q1 = self.q_target.copy(), np.array(self.home_q, float)
        vmax = np.asarray(self.spec.get("joint_vel_max") or [2.0] * len(q0), float) * 0.6
        n = max(4, int(max(math.degrees(float(np.max(np.abs(q1 - q0)))) / 90.0, float(np.max(np.abs(q1 - q0) / vmax))) / es.DT))

        def cb(i):
            self.q_target = q0 + (q1 - q0) * (i + 1) / n
        self.scene.step(n, cb)
        self.settle()
        self.quat = self._gripper_quat_from_flange()

    def unpark(self):
        """From the agent start pose (EVOTABLE_START_Q_*) to the usual home pose, straight up 6 cm first and then
        in joint space, before the agent's first motion: a Cartesian move from the low start pose swept the arm
        across the table (it knocked the lamp and a toy in the smoke run). No-op once done or without a start pose."""
        if self.ready_q is None:
            return
        try:
            self.move(self.tip() + np.array([0, 0, 0.06]))
        except Unreachable:
            pass
        q0, q1 = self.q_target.copy(), np.array(self.ready_q, float)
        vmax = np.asarray(self.spec.get("joint_vel_max") or [2.0] * len(q0), float) * 0.6
        n = max(4, int(max(math.degrees(float(np.max(np.abs(q1 - q0)))) / 90.0, float(np.max(np.abs(q1 - q0) / vmax))) / es.DT))

        def cb(i):
            self.q_target = q0 + (q1 - q0) * (i + 1) / n
        self.scene.step(n, cb)
        self.settle()
        self.quat = self._gripper_quat_from_flange()
        self.home_q, self.ready_q = self.ready_q, None

    def open(self, wait=90, width=None):
        self.f_frac = 1.0 if width is None else max(0.0, min(1.0, width / self.spec["max_width"]))
        self.scene.step(wait)

    def close(self, wait=150):
        self.f_frac = 0.0
        self.scene.step(wait)

    def set_force(self, f):
        self._max_force = f
        if self.art is not None:
            ctl = self.fart.get_articulation_controller()
            mf = ctl.get_max_efforts()
            if getattr(self, "mimic", False):
                mf[self.i_fin[0]] = 2.0 * f
                mf[self.i_fin[1]] = 0.0
            else:
                mf[self.i_fin] = f * float(os.environ.get("ARM_FFS", self.spec.get("finger_force_scale", 1.0)))
            ctl.set_max_efforts(mf)

    def press(self, point, finger_dir, force=25.0, depth=0.006, approach=0.06):
        """Same contract as Gripper.press: side pinch orientation, lower finger pressed onto `point`."""
        q = es.side_pinch_quat(finger_dir)
        lower = es.rotate(q, (0, -es.MAX_OPEN, -0.01 - es.FINGER_LEN / 2))
        if lower[2] > 0:
            lower = es.rotate(q, (0, es.MAX_OPEN, -0.01 - es.FINGER_LEN / 2))
        tip = np.asarray(point, float) + np.array([0, 0, es.FINGER_T / 2 - depth]) - lower + es.rotate(q, (0, 0, -0.01 - es.FINGER_LEN / 2))
        self.close(60)
        self.move(tip + np.array([0, 0, approach]), q)
        self.move(tip, q, speed=0.03)
        self.set_force(force)
        self.open(120)
        return tip, q

    def release_press(self):
        self.close(60)
        self.set_force(self.spec["finger_max_force"])


class ArmPair:
    """One logical hand backed by two physical arms (single-arm tasks on a dual-arm robot). While the hand is
    open, each move is executed by the arm whose base is nearer to the target (the other arm parks); once the
    hand closes it keeps the arm that closed until it opens again. Same interface as Gripper."""

    def __init__(self, right, left):
        self.arms = {"right": right, "left": left}
        self.active = right
        self.holding = False
        self.scene = right.scene
        self.name = "right"

    @property
    def root(self):
        return self.active.root

    @property
    def quat(self):
        return self.active.quat

    def tip(self):
        return self.active.tip()

    def _pick_arm(self, tip):
        if self.holding or tip is None:
            return self.active
        tip = np.asarray(tip, float)
        order = sorted(self.arms.values(), key=lambda a: np.linalg.norm(tip[:2] - a.base_p[:2]))
        return order[0]

    def move(self, tip=None, quat=None, speed=0.25, rot_speed=90.0):
        arm = self._pick_arm(tip)
        if arm is not self.active:
            other = self.active
            self.active = arm
            other.park()
        try:
            arm.move(tip, quat, speed=speed, rot_speed=rot_speed)
        except Unreachable:
            if self.holding:
                raise
            alt = [a for a in self.arms.values() if a is not arm][0]
            self.active.park()
            self.active = alt
            alt.move(tip, quat, speed=speed, rot_speed=rot_speed)

    def open(self, wait=90, width=None):
        self.active.open(wait, width)
        self.holding = False

    def close(self, wait=150):
        self.active.close(wait)
        self.holding = True

    def set_force(self, f):
        self.active.set_force(f)

    def park(self):
        self.active.park()

    def set_compliance(self, scale=1.0):
        self.active.set_compliance(scale)

    def press(self, *a, **k):
        tip_q = self.active.press(*a, **k)
        self.holding = True
        return tip_q

    def release_press(self):
        self.active.release_press()
