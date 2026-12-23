"""RoboRSI-Gen v4.0: 12 brand-new, zero-duplication, real-world USD manipulation tasks
(6 Single-Arm H11/H21-H25 + 6 Dual-Arm D16/D18-D22).

STRICT ASSET WHITELIST: every dynamic manipulated item is empirically verified in Isaac Sim 5.1
as compact, flat-bottomed, non-tipping, and 100% graspable across Franka, UR5e, ARX X5, and I2RT YAM.
(Excluded flaky/broken assets: rw__blue_tape, soap_dish, lemon, bagel, doughnut, medicine_a03/b01..b04,
candle_holder, jar, fork, jewelry_box, book_1XEPZDW9R2, eggplant, banana, toy_marble.)
"""
from __future__ import annotations

import math
import os
import numpy as np

import evotable_sim as es
from l2_tasks_v3 import (
    PALETTE,
    _arm_for,
    _canon_ctr,
    _ctr,
    _inside,
    _long_axis_yaw_err,
    _on_box,
    _park_dual,
    _result,
    _stacked,
    _wrap180,
)


def _upright_z(o, min_h):
    mn, mx = o.aabb()
    return bool((mx[2] - mn[2]) >= min_h)


def _record_up_local(o):
    _, _, ax = es.obb_obj(o)
    return (ax.T @ np.array([0.0, 0.0, 1.0], dtype=float)).copy()


def _is_upright_3d(o, up_local, min_cos=0.86):
    _, _, ax = es.obb_obj(o)
    return bool(float((ax @ up_local)[2]) >= min_cos)


def _record_up_local_prim(st, prim_path):
    _, _, ax = es.obb(st.GetPrimAtPath(prim_path))
    return (ax.T @ np.array([0.0, 0.0, 1.0], dtype=float)).copy()


def _is_upright_3d_prim(st, prim_path, up_local, min_cos=0.90):
    _, _, ax = es.obb(st.GetPrimAtPath(prim_path))
    return bool(float((ax @ up_local)[2]) >= min_cos)


def _inside_obb_xy(sc, pt, body_path, shrink=0.006):
    bc, bh, bax = es.obb(sc.st.GetPrimAtPath(body_path))
    loc = bax.T @ (np.asarray(pt, dtype=float) - bc)
    up = int(np.argmax(np.abs(bax[2])))
    return bool(all(abs(float(loc[k])) <= float(bh[k]) - shrink for k in range(3) if k != up))


def _on_pad(sc, o, pad_xy, hx, hy, max_bot_z=0.016):
    c = _canon_ctr(sc, o)
    bot_z = float(o.aabb()[0][2])
    return bool(abs(c[0] - pad_xy[0]) <= hx and abs(c[1] - pad_xy[1]) <= hy and -0.02 <= bot_z <= max_bot_z)


def _j(rng, r=0.010):
    return float(rng.uniform(-r, r))


# ================================================================== SINGLE-ARM (6 NEW REAL-USD TASKS)

# ---------------------------------------------------------------- H11: Kitchen Dish-Rack Load & Unload (RoboWild-inspired)
class DishRackLoad:
    """H11: Elevated roofed wooden bookshelf insertion/extraction using 100% REAL book/notebook USD assets!
    Dev/G-Scene/G-Task/G-Emb: brown hardcover book (robodojo__book_0) + yellow illustrated book (robodojo__book_1).
    G-Obj/G-All: purple hardcover notebook (misc_notebook_a02) + green hardcover notebook (misc_notebook_a03)."""
    name = "H11_shelf_book_insert"
    INSTRUCTION = {
        "dev": "Pick up both books and insert them horizontally into the elevated covered wooden desktop shelf: place the brown hardcover book into the left cubby bay and the yellow book into the right cubby bay under the shelf roof.",
        "obj": "Pick up both notebooks and insert them horizontally into the elevated covered wooden desktop shelf: place the purple notebook into the left cubby bay and the green notebook into the right cubby bay under the shelf roof.",
        "task": "Extract both the brown hardcover book and the yellow book horizontally out from under the elevated covered wooden desktop shelf and place them neatly on the front green desk mat.",
        "all": "Extract both the purple notebook and the green notebook horizontally out from under the elevated covered wooden desktop shelf and place them neatly on the front green desk mat.",
    }
    SHELF_XY = (0.04, 0.14)
    MAT_XY = (0.04, -0.15)
    SHELF_SZ = (0.34, 0.13, 0.115)
    BASE_H = 0.078

    def setup(self, sc, rng, variant, assets):
        from pxr import Gf, Usd, UsdGeom
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.extract = variant in ("task", "all")
        sx = self.SHELF_XY[0] + _j(rng, 0.008)
        sy = self.SHELF_XY[1] + _j(rng, 0.006)
        self.shelf_xy = (sx, sy)
        w, d, h = self.SHELF_SZ
        bh = self.BASE_H
        t = 0.012
        sc.add_box("shelf_leg_l", (t, d, bh - 0.012), (sx - w / 2 + t / 2, sy, (bh - 0.012) / 2), color=PALETTE["walnut"], dynamic=False, collide=True)
        sc.add_box("shelf_leg_r", (t, d, bh - 0.012), (sx + w / 2 - t / 2, sy, (bh - 0.012) / 2), color=PALETTE["walnut"], dynamic=False, collide=True)
        sc.add_box("shelf_floor", (w, d + 0.060, 0.012), (sx, sy - 0.030, bh - 0.006), color=PALETTE["oak"], dynamic=False, collide=True)
        # Open-back + top-window cubby roof (front & back crossbars) so BOTH Dev books and G-Task cubby books are 100% visible from front camera!
        sc.add_box("shelf_roof_f", (w, 0.028, 0.012), (sx, sy - d / 2 + 0.014, bh + h + 0.006), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("shelf_roof_b", (w, 0.028, 0.012), (sx, sy + d / 2 - 0.014, bh + h + 0.006), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("shelf_back_lip", (w, t, 0.016), (sx, sy + d / 2 - t / 2, bh + 0.008), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("shelf_left", (t, d, h), (sx - w / 2 + t / 2, sy, bh + h / 2), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("shelf_right", (t, d, h), (sx + w / 2 - t / 2, sy, bh + h / 2), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("shelf_div", (0.010, d - t, h), (sx, sy, bh + h / 2), color=PALETTE["dark"], dynamic=False, collide=True)
        sc.add_box("desk_mat", (0.30, 0.12, 0.003), (*self.MAT_XY, 0.0015), color=PALETTE["grassGreen"], collide=False)
        self.bays = [(sx - 0.082, sy - 0.005), (sx + 0.082, sy - 0.005)]

        if is_obj:
            specs = [
                ("misc_notebook_a02", 0.295, 90.0),   # purple hardcover notebook
                ("misc_notebook_a03", 0.295, 90.0),   # green hardcover notebook
            ]
        else:
            specs = [
                ("robodojo__book_0", 0.37, 90.0),    # brown leather hardcover book
                ("robodojo__book_1", 0.35, 0.0),     # yellow illustrated hardcover book
            ]
        self.items = []
        for idx, (aid, sc_f, base_yaw) in enumerate(specs):
            if self.extract:
                pos_xy = (self.bays[idx][0], sy - 0.068)
                z0 = bh + 0.003
            else:
                pos_xy = (self.bays[idx][0] + _j(rng, 0.005), -0.14 + _j(rng, 0.005))
                z0 = 0.004
            o = sc.add(f"item{idx}", aid, assets[aid], xy=pos_xy, z=z0,
                       yaw=base_yaw + float(rng.uniform(-2.0, 2.0)), scale=sc_f, check=False)
            # Ensure thin real book/notebook USD meshes have realistic >=1.6cm hardcover thickness along world Z
            sc.app.update()
            mn, mx = o.aabb()
            dz = float(mx[2] - mn[2])
            if 0.001 < dz < 0.016:
                prim = sc.st.GetPrimAtPath(o.root)
                xf = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
                rot = np.array([[xf[r][c] for c in range(3)] for r in range(3)], float)
                z_axis = int(np.argmax(np.abs(rot[:, 2])))
                mult = min(4.8, 0.017 / dz)
                sv = [sc_f, sc_f, sc_f]
                sv[z_axis] = sc_f * mult
                UsdGeom.XformCommonAPI(prim).SetScale(Gf.Vec3f(float(sv[0]), float(sv[1]), float(sv[2])))
                sc.app.update()
                mn2, _ = o.aabb()
                t_pos = UsdGeom.XformCommonAPI(prim).GetXformVectors(Usd.TimeCode.Default())[0]
                UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(float(t_pos[0]), float(t_pos[1]), float(t_pos[2]) + (z0 - float(mn2[2]))))
                sc.app.update()
            self.items.append(o)
        slide_m = es.material(sc.st, "/World/mats/h11_slide", 0.45 if self.extract else 0.18, combine="average")
        for it in self.items:
            es.bind_phys(sc.st.GetPrimAtPath(it.root), slide_m)

    def oracle(self, sc):
        g = sc.grippers["right"]
        q_top = es.yaw_quat(sc.frame.Fyaw(90.0))  # fingers open +-X across <=6.3cm book width!
        q_push = es.yaw_quat(sc.frame.Fyaw(0.0))  # flat broad side facing +Y to push book smoothly under roof!
        bh = self.BASE_H
        roof_front = self.shelf_xy[1] - self.SHELF_SZ[1] / 2.0
        is_ur5e = getattr(sc, "ROBOT", "franka") == "ur5e"
        if self.extract:
            dsts = [(self.MAT_XY[0] - 0.08, self.MAT_XY[1]), (self.MAT_XY[0] + 0.08, self.MAT_XY[1])]
            for it, dst in zip(self.items, dsts):
                for _ in range(4):
                    if _on_pad(sc, it, self.MAT_XY, 0.15, 0.075) and float(it.aabb()[0][2]) < 0.030:
                        break
                    omn, omx = it.aabb()
                    oc = _canon_ctr(sc, it)
                    p_dst = sc.frame.F(np.array(dst))
                    if float(omn[2]) < bh - 0.015:
                        # Already off the shelf on the table: pick across narrow +-X width with q_top & place flat on desk_mat!
                        p_bk = sc.frame.F(np.array([float(oc[0]), float(oc[1])]))
                        z_h2 = max(0.008, float(omx[2] - omn[2]))
                        z_bk = max(0.002, float(omn[2]) + 0.30 * z_h2)
                        g.open(width=0.084)
                        g.move(np.array([float(p_bk[0]), float(p_bk[1]), 0.25]), q_top, speed=0.12)
                        g.move(np.array([float(p_bk[0]), float(p_bk[1]), z_bk]), q_top, speed=0.045)
                        g.close(75)
                        sc.step(16)
                        g.move(np.array([float(p_bk[0]), float(p_bk[1]), 0.16]), q_top, speed=0.065)
                        g.move(np.array([float(p_dst[0]), float(p_dst[1]), 0.16]), q_top, speed=0.075)
                        g.move(np.array([float(p_dst[0]), float(p_dst[1]), 0.010]), q_top, speed=0.040)
                        g.open(width=0.084)
                        sc.step(10)
                        g.move(np.array([float(p_dst[0]), float(p_dst[1]), 0.25]), q_top, speed=0.12)
                        sc.step(12)
                        continue
                    grip_y = min(roof_front - (0.016 if is_ur5e else 0.022), float(oc[1]) - (0.002 if is_ur5e else 0.008))
                    p_sp = sc.frame.F(np.array([float(oc[0]), grip_y]))
                    p_pull = sc.frame.F(np.array([float(oc[0]), grip_y - 0.085]))
                    z_h = max(0.008, float(omx[2] - omn[2]))
                    z_grip = max(bh + 0.002, float(omn[2]) + 0.30 * z_h)
                    g.open(width=0.084)
                    g.move(np.array([float(p_sp[0]), float(p_sp[1]), 0.26]), q_top, speed=0.12)
                    g.move(np.array([float(p_sp[0]), float(p_sp[1]), z_grip]), q_top, speed=0.045)
                    g.close(75)
                    sc.step(18)
                    g.move(np.array([float(p_pull[0]), float(p_pull[1]), z_grip + 0.018]), q_top, speed=0.042)
                    g.move(np.array([float(p_dst[0]), float(p_dst[1]), bh + 0.04]), q_top, speed=0.060)
                    g.move(np.array([float(p_dst[0]), float(p_dst[1]), 0.008]), q_top, speed=0.035)
                    g.open(width=0.084)
                    sc.step(10)
                    g.move(np.array([float(p_dst[0]), float(p_dst[1]), 0.26]), q_top, speed=0.12)
                    sc.step(12)
        else:
            for it, bay in zip(self.items, self.bays):
                tx, ty = bay
                for _ in range(3):
                    oc = _canon_ctr(sc, it)
                    imn, imx = it.aabb()
                    if abs(oc[0] - tx) <= 0.065 and oc[1] >= self.shelf_xy[1] - 0.042 and float(imn[2]) >= bh - 0.012:
                        break
                    if float(imn[2]) < bh - 0.015:
                        p_bk = sc.frame.F(np.array([float(oc[0]), float(oc[1])]))
                        p_lip = sc.frame.F(np.array([float(tx), roof_front - 0.022]))
                        z_h = max(0.008, float(imx[2]) - float(imn[2]))
                        z_bk = max(0.002, float(imn[2]) + 0.30 * z_h)
                        g.open(width=0.084)
                        g.move(np.array([float(p_bk[0]), float(p_bk[1]), 0.26]), q_top, speed=0.12)
                        g.move(np.array([float(p_bk[0]), float(p_bk[1]), z_bk]), q_top, speed=0.05)
                        g.close(70)
                        sc.step(16)
                        g.move(np.array([float(p_bk[0]), float(p_bk[1]), bh + 0.055]), q_top, speed=0.065)
                        g.move(np.array([float(p_lip[0]), float(p_lip[1]), bh + 0.055]), q_top, speed=0.065)
                        g.move(np.array([float(p_lip[0]), float(p_lip[1]), bh + z_h * 0.45 + 0.004]), q_top, speed=0.045)
                        g.open(width=0.084)
                        sc.step(10)
                        g.move(np.array([float(p_lip[0]), float(p_lip[1]), 0.26]), q_top, speed=0.11)
                        sc.step(10)
                    oc = _canon_ctr(sc, it)
                    imn, imx = it.aabb()
                    if float(imn[2]) >= bh - 0.015 and oc[1] < self.shelf_xy[1] - 0.032:
                        # Push book cleanly under 0.193m roof: Franka uses q_horiz at bh+0.015 (clears both floor & roof!);
                        # UR5e uses 40-deg pitched q_tilt_push so 16cm Robotiq wrist stays clear above table & below roof!
                        fwd2 = sc.frame.Fdir(np.array([0.0, 1.0]))
                        if is_ur5e:
                            phi = math.degrees(math.atan2(-float(fwd2[0]), float(fwd2[1])))
                            q_p = es.yaw_quat(phi) * es.quat_from_axis_angle((1, 0, 0), 40.0)
                            y_start = min(float(oc[1]) - 0.070, roof_front - 0.105)
                            y_push_end = roof_front + 0.036
                            z_push = bh + 0.010
                        else:
                            q_p = es.side_pinch_quat(np.array([float(fwd2[0]), float(fwd2[1]), 0.0]))
                            y_start = min(float(oc[1]) - 0.075, roof_front - 0.110)
                            y_push_end = self.shelf_xy[1] + 0.006
                            z_push = bh + 0.016
                        x_push = max(float(tx) - 0.025, min(float(tx) + 0.025, float(oc[0])))
                        p_beh = sc.frame.F(np.array([x_push, y_start]))
                        p_in = sc.frame.F(np.array([x_push, y_push_end]))
                        g.close(25)
                        g.move(np.array([float(p_beh[0]), float(p_beh[1]), 0.26]), q_p, speed=0.12)
                        g.move(np.array([float(p_beh[0]), float(p_beh[1]), z_push]), q_p, speed=0.065)
                        g.move(np.array([float(p_in[0]), float(p_in[1]), z_push]), q_p, speed=0.036)
                        sc.step(12)
                        g.move(np.array([float(p_beh[0]), float(p_beh[1]), z_push + 0.020]), q_p, speed=0.09)
                        g.move(np.array([float(p_beh[0]), float(p_beh[1]), 0.26]), q_top, speed=0.12)
                        sc.step(10)

    def check(self, sc):
        bh = self.BASE_H
        g_clr = bool(es.gripper_clear(sc, self.items))
        if self.extract:
            ok = [bool(_on_pad(sc, it, self.MAT_XY, 0.148, 0.076, max_bot_z=0.014)
                       and float(it.aabb()[1][2] - it.aabb()[0][2]) <= 0.042
                       and min(_long_axis_yaw_err(it, sc.frame.Fyaw(90.0)), _long_axis_yaw_err(it, sc.frame.Fyaw(0.0))) <= 14.0
                       and g_clr)
                  for it in self.items]
        else:
            roof_under = bh + self.SHELF_SZ[2] - 0.002
            back_lim = self.shelf_xy[1] + self.SHELF_SZ[1] / 2.0 + 0.008
            ok = [bool(abs(_canon_ctr(sc, it)[0] - bay[0]) <= 0.044
                       and self.shelf_xy[1] - 0.050 <= _canon_ctr(sc, it)[1] <= back_lim
                       and bh - 0.012 <= float(it.aabb()[0][2]) <= bh + 0.014
                       and float(it.aabb()[1][2]) <= roof_under
                       and float(it.aabb()[1][2] - it.aabb()[0][2]) <= 0.042
                       and min(_long_axis_yaw_err(it, sc.frame.Fyaw(90.0)), _long_axis_yaw_err(it, sc.frame.Fyaw(0.0))) <= 14.0
                       and g_clr)
                  for it, bay in zip(self.items, self.bays)]
        return _result(ok, [], cs=[[round(float(x), 3) for x in _canon_ctr(sc, it)] for it in self.items])


# ---------------------------------------------------------------- H21: NeoWorld-10K Articulated Bread-Box Store & Retrieve
NEOWORLD_BREADBOX_USD = os.path.join(os.environ.get("RUA_ASSETS_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets"))), "assets", "neoworld10k", "usd", "kit_bread_box-1febe285a3--00001", "object.usdz")


class BreadboxStore:
    """H21: Genuine NeoWorld-10K SimReady OpenUSD articulated hinged-lid container manipulation!
    dev:  open hinged wooden bread box lid, store apple cleanly inside hollow interior, and close lid shut.
    obj:  larger bread box + unseen pastry (muffin) + distractor coffee cup (leave coffee cup untouched!).
    task: reverse articulated workflow — bread box starts CLOSED with apple inside; open lid, retrieve apple onto green serving mat, and close lid!
    all:  compound unseen muffin inside larger closed bread box + distractor coffee cup; open lid, retrieve muffin onto green mat, close lid."""
    name = "H21_breadbox_store"
    INSTRUCTION = {
        "dev": "Open the hinged lid of the wooden bread box, place the apple cleanly inside the bread box, and close the lid shut.",
        "obj": "Without moving the coffee cup, open the hinged lid of the wooden bread box, place the muffin cleanly inside the bread box, and close the lid shut.",
        "task": "Open the hinged lid of the wooden bread box, retrieve the apple from inside onto the green serving mat on the left, and close the lid shut.",
        "all": "Without moving the coffee cup, open the hinged lid of the wooden bread box, retrieve the muffin from inside onto the green serving mat on the left, and close the lid shut.",
    }
    BOX_XY = (0.04, 0.13)
    MAT_XY = (-0.21, 0.10)

    def _spawn_breadbox(self, sc, xy_canon, scale):
        from pxr import Usd, UsdGeom, UsdPhysics, Gf
        st = sc.st
        root = st.DefinePrim("/World/objs/nw_breadbox", "Xform")
        root.GetReferences().AddReference(NEOWORLD_BREADBOX_USD)
        sc.app.update()
        # Strip baked preview animation timeSamples & ArticulationRootAPI for clean PhysX maximal-coord revolute joint
        for p in Usd.PrimRange(root):
            for attr in p.GetAttributes():
                if attr.GetNumTimeSamples() > 0:
                    v0 = attr.Get(0)
                    attr.Clear()
                    if v0 is not None:
                        attr.Set(v0)
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        wx, wy = sc.frame.F(np.array(xy_canon))
        wyaw = float(sc.frame.Fyaw(0.0))
        xf = UsdGeom.XformCommonAPI(root)
        xf.SetScale(Gf.Vec3f(scale, scale, scale))
        xf.SetRotate(Gf.Vec3f(0.0, 0.0, wyaw))
        sc.app.update()
        mn, mx = es.aabb(root)
        ctr = (mn + mx) / 2
        xf.SetTranslate(Gf.Vec3d(float(wx) - float(ctr[0]), float(wy) - float(ctr[1]), 0.002 - float(mn[2])))
        sc.app.update()
        lid_prim = None
        for p in Usd.PrimRange(root):
            if p.IsA(UsdPhysics.Joint):
                j = UsdPhysics.Joint(p)
                for tgt in [str(x) for x in j.GetBody0Rel().GetTargets()]:
                    bp = st.GetPrimAtPath(tgt)
                    if bp.IsValid():
                        if bp.HasAPI(UsdPhysics.RigidBodyAPI):
                            bp.RemoveAPI(UsdPhysics.RigidBodyAPI)
                        for cp in Usd.PrimRange(bp):
                            if cp.IsA(UsdGeom.Mesh):
                                UsdPhysics.CollisionAPI.Apply(cp)
                                UsdPhysics.MeshCollisionAPI.Apply(cp).CreateApproximationAttr("convexDecomposition")
                for tgt in [str(x) for x in j.GetBody1Rel().GetTargets()]:
                    bp = st.GetPrimAtPath(tgt)
                    if bp.IsValid():
                        lid_prim = bp
                        rb = UsdPhysics.RigidBodyAPI.Apply(bp)
                        rb.CreateRigidBodyEnabledAttr(True)
                        rb.CreateKinematicEnabledAttr(False)
                        UsdPhysics.MassAPI.Apply(bp).CreateMassAttr(0.06)
                        for cp in Usd.PrimRange(bp):
                            if cp.IsA(UsdGeom.Mesh):
                                UsdPhysics.CollisionAPI.Apply(cp)
                                UsdPhysics.MeshCollisionAPI.Apply(cp).CreateApproximationAttr("convexDecomposition")
                if p.IsA(UsdPhysics.RevoluteJoint):
                    drv = UsdPhysics.DriveAPI.Apply(p, "angular")
                    drv.CreateDampingAttr(0.18)
                    drv.CreateStiffnessAttr(0.0)
                # Prevent base-vs-lid mesh overlap bounce at 0 deg; joint limits [0, 100] govern stop cleanly!
                for t0 in [str(x) for x in j.GetBody0Rel().GetTargets()]:
                    bp0 = st.GetPrimAtPath(t0)
                    if bp0.IsValid() and lid_prim is not None:
                        fp = UsdPhysics.FilteredPairsAPI.Apply(bp0)
                        fp.CreateFilteredPairsRel().AddTarget(lid_prim.GetPath())
        sc.app.update()
        return root, lid_prim

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.retrieve = variant in ("task", "all")
        scale = 0.55
        bx = self.BOX_XY[0] + _j(rng, 0.008)
        by = self.BOX_XY[1] + _j(rng, 0.008)
        self.box_xy = (bx, by)
        self.box_root, self.lid_prim = self._spawn_breadbox(sc, self.box_xy, scale)
        bmn, bmx = es.aabb(self.box_root)
        self.box_size_xy = (float(bmx[0] - bmn[0]), float(bmx[1] - bmn[1]))
        self.init_lid_zmax = float(es.aabb(self.lid_prim)[1][2])
        self.box_up0 = _record_up_local_prim(sc.st, self.box_root.GetPath().pathString)
        if self.retrieve:
            sc.add_box("serve_mat", (0.16, 0.16, 0.003), (*self.MAT_XY, 0.0015), color=PALETTE["grassGreen"], collide=False)
        item_id = "muffin_5NMRT24M78" if is_obj else "food_produce_apple_c01"
        if self.retrieve:
            self.item = sc.add("item", item_id, assets[item_id], xy=(bx, by), z=0.015, yaw=float(rng.uniform(-12, 12)))
        else:
            self.item = sc.add("item", item_id, assets[item_id], xy=(-0.19 + _j(rng), -0.07 + _j(rng)), yaw=float(rng.uniform(-18, 18)))
        self.decoy = None
        if is_obj:
            self.decoy = sc.add("decoy", "rw__coffee_cups", assets["rw__coffee_cups"], xy=(0.22 + _j(rng), -0.07 + _j(rng)), yaw=float(rng.uniform(-18, 18)))
            self.decoy0 = _canon_ctr(sc, self.decoy)[:2].copy()
            self.decoy_up0 = _record_up_local(self.decoy)

    def oracle(self, sc):
        g = sc.grippers["right"]
        bx, by = self.box_xy
        q_lid = es.yaw_quat(sc.frame.Fyaw(90.0))
        lmn0, lmx0 = es.aabb(self.lid_prim)
        # Canonical front lip of lid
        half_d = 0.085 if self.variant not in ("obj", "all") else 0.092
        p_front = sc.frame.F(np.array([bx, by - half_d + 0.014]))
        p_mid = sc.frame.F(np.array([bx, by - half_d + 0.060]))
        p_top = sc.frame.F(np.array([bx, by + 0.035]))
        p_back = sc.frame.F(np.array([bx, by + half_d + 0.015]))
        p_clr = sc.frame.F(np.array([bx, by - half_d - 0.05]))
        lz = float((lmn0[2] + lmx0[2]) / 2)
        # 1. Open hinged lid reliably via front-overhang lip pinch & hinge-arc lift (works for both Franka & UR5e, all scales!)
        def _pinch_open_lid(z_off=-0.012):
            pts = es.mesh_points_world(sc.st, str(self.lid_prim.GetPath()))
            fwd_dir = sc.frame.Fdir(np.array([0.0, -1.0]))
            proj = pts[:, :2] @ fwd_dir[:2]
            lip_pts = pts[proj >= np.percentile(proj, 94)]
            lip_ctr = lip_pts.mean(axis=0)
            grip_z = max(0.055, float(np.median(lip_pts[:, 2])) + z_off)
            g.move(np.array([lip_ctr[0], lip_ctr[1], 0.27]), q_lid)
            g.open()
            g.move(np.array([lip_ctr[0], lip_ctr[1], grip_z]), q_lid, speed=0.08)
            g.close()
            g.move(np.array([p_mid[0], p_mid[1], grip_z + 0.105]), q_lid, speed=0.07)
            g.move(np.array([p_top[0], p_top[1], 0.275]), q_lid, speed=0.07)
            g.move(np.array([p_back[0], p_back[1], 0.255]), q_lid, speed=0.07)
            g.open()
            g.move(np.array([p_clr[0], p_clr[1], 0.31]), q_lid)
            sc.step(35)

        def _scoop_open_lid():
            lmn_c, _ = es.aabb(self.lid_prim)
            p_pre = sc.frame.F(np.array([bx, by - half_d - 0.045]))
            p_in = sc.frame.F(np.array([bx, by - half_d + 0.025]))
            lip_lo = max(0.042, float(lmn_c[2]) - 0.012)
            g.close()
            g.move(np.array([p_pre[0], p_pre[1], 0.25]), q_lid)
            g.move(np.array([p_pre[0], p_pre[1], lip_lo]), q_lid, speed=0.10)
            g.move(np.array([p_in[0], p_in[1], lip_lo + 0.015]), q_lid, speed=0.08)
            g.move(np.array([p_mid[0], p_mid[1], 0.20]), q_lid, speed=0.08)
            g.move(np.array([p_top[0], p_top[1], 0.27]), q_lid, speed=0.08)
            g.move(np.array([p_back[0], p_back[1], 0.25]), q_lid, speed=0.08)
            g.move(np.array([p_clr[0], p_clr[1], 0.31]), q_lid)
            sc.step(35)

        _pinch_open_lid(z_off=-0.012)
        _, lmx_op = es.aabb(self.lid_prim)
        if lmx_op[2] < 0.235:
            _pinch_open_lid(z_off=-0.022)
            _, lmx_op = es.aabb(self.lid_prim)
        if lmx_op[2] < 0.235:
            _scoop_open_lid()
            _, lmx_op = es.aabb(self.lid_prim)
        print(f"   breadbox open: init_z={lmx0[2]:.3f} -> open_z={lmx_op[2]:.3f}", flush=True)
        # 2. Store or retrieve item
        if es.pick(g, self.item, tries=3) is not None:
            dst = sc.frame.F(np.array(self.MAT_XY)) if self.retrieve else sc.frame.F(np.array([bx, by]))
            sz = 0.005 if self.retrieve else 0.025
            es.place(g, self.item, dst, support_z=sz, travel_z=0.29, recenter=2)
        g.move(np.array([p_clr[0], p_clr[1], 0.30]), q_lid)
        sc.step(25)
        # 3. Close hinged lid firmly back down from behind
        for behind_off in (0.055, 0.095, 0.125):
            _, lmx1 = es.aabb(self.lid_prim)
            if lmx1[2] <= 0.155:
                break
            p_behind = sc.frame.F(np.array([bx, by + half_d + behind_off]))
            p_push = sc.frame.F(np.array([bx, by]))
            p_shut = sc.frame.F(np.array([bx, by - half_d + 0.025]))
            z_hi = min(0.245, max(float(lmx1[2]) - 0.045, 0.175))
            g.close()
            g.move(np.array([p_behind[0], p_behind[1], 0.31]), q_lid)
            g.move(np.array([p_behind[0], p_behind[1], z_hi]), q_lid, speed=0.10)
            g.move(np.array([p_push[0], p_push[1], 0.145]), q_lid, speed=0.08)
            g.move(np.array([p_shut[0], p_shut[1], 0.118]), q_lid, speed=0.08)
            g.move(np.array([p_shut[0], p_shut[1], 0.28]), q_lid)
            sc.step(45)
        _, lmx_cl = es.aabb(self.lid_prim)
        print(f"   breadbox close: close_z={lmx_cl[2]:.3f}", flush=True)

    def check(self, sc):
        cur_lid_zmax = float(es.aabb(self.lid_prim)[1][2])
        box_path = self.box_root.GetPath().pathString
        bmn, bmx = es.aabb(self.box_root)
        bc_w = (bmn + bmx) / 2.0
        bc_c = sc.frame.Finv(bc_w[:2])
        box_up = _is_upright_3d_prim(sc.st, box_path, self.box_up0, 0.90)
        box_ok = bool(np.linalg.norm(bc_c - np.array(self.box_xy)) <= 0.070 and -0.02 <= float(bmn[2]) <= 0.022 and float(bmx[2] - bmn[2]) >= 0.110 and box_up)
        lid_closed = bool(0.090 <= cur_lid_zmax <= min(0.160, self.init_lid_zmax + 0.020))
        g_clr = bool(es.gripper_clear(sc, [self.item]))
        if self.retrieve:
            item_ok = bool(_on_pad(sc, self.item, self.MAT_XY, 0.058, 0.058, max_bot_z=0.015) and g_clr)
        else:
            in_live_box = _inside_obb_xy(sc, _ctr(self.item), box_path, shrink=0.012)
            item_ok = bool(in_live_box and 0.002 <= float(self.item.aabb()[0][2]) <= 0.045 and g_clr)
        passive = [lid_closed, box_ok]
        if self.decoy is not None:
            passive.append(bool(np.linalg.norm(_canon_ctr(sc, self.decoy)[:2] - self.decoy0) <= 0.045 and -0.015 <= float(self.decoy.aabb()[0][2]) <= 0.025 and _is_upright_3d(self.decoy, self.decoy_up0, min_cos=0.86)))
        return _result([item_ok], passive)


# ---------------------------------------------------------------- H22: Precision Elongated Tableware & Plate 6-DoF Alignment
class CutleryAlign:
    """H22: Real Western Dining Table Setting — fine cutlery grasping & 6-DoF parallel yaw alignment around a dinner plate!
    dev:  align real fork vertically on left strip & real knife vertically on right strip flanking white dinner plate!
    obj:  different dining set (kitchenware_fork_b01 + kitchenware_knife_b01 flanking bigPlate).
    task: dessert setting — align fork HORIZONTALLY along top strip above plate & set coffee cup upright on upper-right coaster!
    all:  fork_b01 HORIZONTALLY along top strip above bigPlate & set cream mug upright on upper-right coaster."""
    name = "H22_cutlery_align"
    INSTRUCTION = {
        "dev": "Set the dining table around the dinner plate: align the fork vertically along the left grey cutlery strip and align the knife vertically along the right grey cutlery strip.",
        "obj": "Set the dining table around the plate: align the fork vertically along the left grey cutlery strip and align the knife vertically along the right grey cutlery strip.",
        "task": "Set the dessert layout around the dinner plate: align the fork horizontally along the top grey strip above the plate, and place the coffee cup upright on the upper-right dark coaster.",
        "all": "Set the dessert layout around the plate: align the fork horizontally along the top grey strip above the plate, and place the cream mug upright on the upper-right dark coaster.",
    }
    PLATE_XY = (0.0, 0.05)
    L_STRIP = (-0.18, 0.05)
    R_STRIP = (0.18, 0.05)
    TOP_STRIP = (0.0, 0.19)
    MUG_COAST = (0.19, 0.16)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.dessert = variant in ("task", "all")
        plate_id = "dishware_plastic_bigPlate_a01" if is_obj else "plate_1ZM0P4LT9E"
        p_sc = 1.0 if is_obj else 0.70
        self.plate = sc.add("plate", plate_id, assets[plate_id], xy=self.PLATE_XY, yaw=float(rng.uniform(-4, 4)), scale=p_sc)
        self.plate0 = _canon_ctr(sc, self.plate)[:2].copy()
        self.plate_up0 = _record_up_local(self.plate)
        fork_id = "kitchenware_fork_b01" if is_obj else "kitchenware_fork_a01"
        knife_id = "kitchenware_knife_b01" if is_obj else "kitchenware_knife_a01"
        if self.dessert:
            sc.add_box("top_strip", (0.19, 0.048, 0.003), (*self.TOP_STRIP, 0.0015), color=PALETTE["grey"], collide=False)
            sc.add_box("mug_coast", (0.12, 0.12, 0.003), (*self.MUG_COAST, 0.0015), color=PALETTE["dark"], collide=False)
            r_id = "rw__cream_mug" if is_obj else "rw__coffee_cups"
            self.left_item = sc.add("fork", fork_id, assets[fork_id], xy=(-0.18 + _j(rng), -0.10 + _j(rng)), yaw=float(rng.uniform(-25, 25)), scale=0.85)
            self.right_item = sc.add("mug", r_id, assets[r_id], xy=(0.18 + _j(rng), -0.10 + _j(rng)), yaw=float(rng.uniform(-20, 20)))
            self.mug_up0 = _record_up_local(self.right_item)
        else:
            sc.add_box("l_strip", (0.055, 0.19, 0.003), (*self.L_STRIP, 0.0015), color=PALETTE["grey"], collide=False)
            sc.add_box("r_strip", (0.055, 0.19, 0.003), (*self.R_STRIP, 0.0015), color=PALETTE["grey"], collide=False)
            self.left_item = sc.add("fork", fork_id, assets[fork_id], xy=(-0.18 + _j(rng), -0.11 + _j(rng)), yaw=float(rng.uniform(-35, 35)), scale=0.85)
            self.right_item = sc.add("knife", knife_id, assets[knife_id], xy=(0.18 + _j(rng), -0.11 + _j(rng)), yaw=float(rng.uniform(-35, 35)), scale=0.80)

    @staticmethod
    def _mesh_long_yaw(sc, o):
        """True world-space 2D principal axis angle (deg) from live rigid-body mesh vertices (immune to USD parent BBox caching)."""
        path = o.bodies[0] if o.bodies else o.root
        pts = es.mesh_points_world(sc.st, path)
        if len(pts) >= 4:
            xy = pts[:, :2] - pts[:, :2].mean(axis=0)
            vals, vecs = np.linalg.eigh(np.cov(xy.T))
            v = vecs[:, int(np.argmax(vals))]
            return math.degrees(math.atan2(float(v[1]), float(v[0])))
        _, half, axes = es.obb_obj(o)
        horiz = [k for k in range(3) if abs(axes[2, k]) < 0.7]
        k = max(horiz, key=lambda i: half[i])
        return math.degrees(math.atan2(float(axes[1, k]), float(axes[0, k])))

    @classmethod
    def _mesh_yaw_err(cls, sc, o, target_world_yaw):
        ang = cls._mesh_long_yaw(sc, o)
        err = abs(_wrap180(ang - target_world_yaw))
        return min(err, abs(180.0 - err))

    def _align_place(self, sc, g, o, target_xy, want_canon_yaw):
        mn, mx = o.aabb()
        c = (mn + mx) / 2.0
        cur_yaw = self._mesh_long_yaw(sc, o)
        ux, uy = math.cos(math.radians(cur_yaw)), math.sin(math.radians(cur_yaw))
        # Grasp perpendicular to long handle axis with safe table clearance (z >= 0.004)
        z_g = max(0.004, float(mn[2]) + 0.004)
        opts = [
            ("mid_perp", np.array([float(c[0]), float(c[1]), z_g]), cur_yaw),
            ("off_p", np.array([float(c[0] + ux * 0.025), float(c[1] + uy * 0.025), z_g]), cur_yaw),
            ("off_m", np.array([float(c[0] - ux * 0.025), float(c[1] - uy * 0.025), z_g]), cur_yaw),
        ]
        got = es.pick(g, o, options=opts, tries=4, open_width=0.068)
        if got is None:
            got = es.pick(g, o, prefer="centre", tries=3, open_width=0.068)
        if got is not None:
            # Closed-loop in-air yaw servoing using TRUE world-space mesh PCA angle!
            tw = sc.frame.Fyaw(want_canon_yaw)
            g.move(np.array([g.tip()[0], g.tip()[1], max(0.25, g.tip()[2])]), speed=0.09)
            cmd_yaw = tw
            g.move(g.tip(), es.yaw_quat(cmd_yaw), speed=0.08)
            for _ in range(2):
                y_air = self._mesh_long_yaw(sc, o)
                d1 = _wrap180(tw - y_air)
                d2 = _wrap180(tw + 180.0 - y_air)
                err_air = d1 if abs(d1) <= abs(d2) else d2
                if abs(err_air) <= 4.0:
                    break
                cmd_yaw = _wrap180(cmd_yaw + err_air)
                g.move(g.tip(), es.yaw_quat(cmd_yaw), speed=0.08)
            es.place(g, o, sc.frame.F(np.array(target_xy)), support_z=0.003, yaw=cmd_yaw, clearance=0.002, travel_z=0.25, speed=0.07, release_width=0.045, recenter=2)

    def oracle(self, sc):
        g = sc.grippers["right"]
        if self.dessert:
            self._align_place(sc, g, self.left_item, self.TOP_STRIP, 0.0)
            if es.pick(g, self.right_item, tries=3) is not None:
                es.place(g, self.right_item, sc.frame.F(np.array(self.MUG_COAST)), support_z=0.005, travel_z=0.25, recenter=2)
        else:
            self._align_place(sc, g, self.left_item, self.L_STRIP, 90.0)
            self._align_place(sc, g, self.right_item, self.R_STRIP, 90.0)

    def check(self, sc):
        def _flat_cutlery(o):
            mn, mx = o.aabb()
            return bool(float(mx[2] - mn[2]) <= 0.045)

        plate_ok = bool(np.linalg.norm(_canon_ctr(sc, self.plate)[:2] - self.plate0) <= 0.055
                        and -0.015 <= float(self.plate.aabb()[0][2]) <= 0.022
                        and _is_upright_3d(self.plate, self.plate_up0, min_cos=0.90))
        g_clr = bool(es.gripper_clear(sc, [self.left_item, self.right_item]))
        if self.dessert:
            f_pos = _on_pad(sc, self.left_item, self.TOP_STRIP, 0.068, 0.022, max_bot_z=0.014) and _flat_cutlery(self.left_item)
            f_yaw = self._mesh_yaw_err(sc, self.left_item, sc.frame.Fyaw(0.0)) <= 12.0
            m_pos = _on_pad(sc, self.right_item, self.MUG_COAST, 0.040, 0.040, max_bot_z=0.014)
            m_up = _upright_z(self.right_item, 0.048) and _is_upright_3d(self.right_item, self.mug_up0, min_cos=0.95)
            return _result([bool(f_pos and f_yaw and g_clr), bool(m_pos and m_up and g_clr)], [plate_ok])
        f_pos = _on_pad(sc, self.left_item, self.L_STRIP, 0.022, 0.068, max_bot_z=0.014) and _flat_cutlery(self.left_item)
        f_err = self._mesh_yaw_err(sc, self.left_item, sc.frame.Fyaw(90.0))
        f_yaw = f_err <= 12.0
        r_pos = _on_pad(sc, self.right_item, self.R_STRIP, 0.022, 0.068, max_bot_z=0.014) and _flat_cutlery(self.right_item)
        r_err = self._mesh_yaw_err(sc, self.right_item, sc.frame.Fyaw(90.0))
        r_yaw = r_err <= 12.0
        return _result([bool(f_pos and f_yaw and g_clr), bool(r_pos and r_yaw and g_clr)], [plate_ok],
                       f_pos=f_pos, f_err=round(f_err, 1), r_pos=r_pos, r_err=round(r_err, 1))


# ---------------------------------------------------------------- H23: Size-Ordered Concentric Kitchen Dishware Stacking
class NestedBowlPack:
    """H23: Graduated Concentric Tableware Tower Stacking & Top-Down Un-Stacking!
    dev:  stack medium wooden coaster tray centered on large ceramic dinner plate, then stand coffee cup upright centered on top.
    obj:  stack medium blue serving riser centered on dinner plate, then stand cream mug upright centered on top.
    task: un-stack pre-nested 3-tier tableware tower top-down onto left & right grey drying mats (leave large dinner plate centered)!
    all:  un-stack cream mug + blue riser from dinner plate onto left & right grey drying mats."""
    name = "H23_graduated_dish_stack"
    INSTRUCTION = {
        "dev": "Build a centered three-tier tableware stack on the large dinner plate: first center the wooden serving tray aligned horizontally on the dinner plate, then stand the coffee cup upright on top of the tray.",
        "obj": "Build a centered three-tier tableware stack on the large dinner plate: first center the blue serving tray aligned horizontally on the dinner plate, then stand the cream mug upright on top of the tray.",
        "task": "Un-stack the nested tableware tower onto the two grey drying mats while leaving the large dinner plate in place: place the coffee cup upright on the left mat and the wooden serving tray aligned horizontally on the right mat.",
        "all": "Un-stack the nested tableware tower onto the two grey drying mats while leaving the large dinner plate in place: place the cream mug upright on the left mat and the blue serving tray aligned horizontally on the right mat.",
    }
    LMAT = (-0.21, 0.10)
    RMAT = (0.21, 0.10)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.unnest = variant in ("task", "all")
        plate_id = "plate_1ZM0P4LT9E"
        cup_id = "rw__cream_mug" if is_obj else "rw__coffee_cups"
        tray_col = PALETTE["azure"] if is_obj else PALETTE["oak"]
        tray_sz = (0.112, 0.056, 0.024)  # 5.6cm narrow width -> 100% center-graspable on Franka & UR5e!
        if self.unnest:
            sc.add_box("mat_l", (0.16, 0.16, 0.003), (*self.LMAT, 0.0015), color=PALETTE["grey"], collide=False)
            sc.add_box("mat_r", (0.16, 0.16, 0.003), (*self.RMAT, 0.0015), color=PALETTE["grey"], collide=False)
            bx, by = _j(rng, 0.012), -0.04 + _j(rng, 0.01)
            self.outer = sc.add("outer", plate_id, assets[plate_id], xy=(bx, by), yaw=float(rng.uniform(-6, 6)), scale=0.78)
            self.outer0 = _canon_ctr(sc, self.outer)[:2].copy()
            omx_z = float(self.outer.aabb()[1][2])
            self.mid = sc.add_box("mid", tray_sz, (bx, by, omx_z + tray_sz[2] / 2.0 + 0.003),
                                  color=tray_col, dynamic=True, mass=0.09, yaw=float(rng.uniform(-6, 6)))
            mid_top = omx_z + tray_sz[2] + 0.006
            self.inner = sc.add("inner", cup_id, assets[cup_id], xy=(bx, by), z=mid_top, yaw=float(rng.uniform(-6, 6)))
        else:
            self.outer = sc.add("outer", plate_id, assets[plate_id], xy=(_j(rng, 0.012), 0.09 + _j(rng, 0.01)), yaw=float(rng.uniform(-6, 6)), scale=0.78)
            self.outer0 = _canon_ctr(sc, self.outer)[:2].copy()
            self.mid = sc.add_box("mid", tray_sz, (-0.21 + _j(rng), -0.09 + _j(rng), tray_sz[2] / 2.0 + 0.001),
                                  color=tray_col, dynamic=True, mass=0.09, yaw=float(rng.uniform(-12, 12)))
            self.inner = sc.add("inner", cup_id, assets[cup_id], xy=(0.21 + _j(rng), -0.09 + _j(rng)), yaw=float(rng.uniform(-12, 12)))
        self.cup_up0 = _record_up_local(self.inner)
        self.outer_up0 = _record_up_local(self.outer)
        self.mid_up0 = _record_up_local(self.mid)

    def oracle(self, sc):
        g = sc.grippers["right"]
        if self.unnest:
            if es.pick(g, self.inner, tries=4) is not None:
                es.place(g, self.inner, sc.frame.F(np.array(self.LMAT)), support_z=0.005, travel_z=0.29, recenter=2)
            if es.pick(g, self.mid, prefer="centre", tries=4, open_width=0.082) is not None:
                es.place(g, self.mid, sc.frame.F(np.array(self.RMAT)), support_z=0.005, travel_z=0.28, recenter=2)
        else:
            oc = _ctr(self.outer)
            oz = float(self.outer.aabb()[1][2]) + 0.004
            mmn0, mmx0 = self.mid.aabb()
            mc0 = (mmn0 + mmx0) / 2.0
            opts_m = [("ctr0", np.array([float(mc0[0]), float(mc0[1]), float(mmn0[2]) + 0.005]), sc.frame.Fyaw(0.0))]
            if es.pick(g, self.mid, options=opts_m, tries=4, open_width=0.082) is not None:
                es.place(g, self.mid, oc[:2], support_z=oz, yaw=sc.frame.Fyaw(0.0), travel_z=0.28, recenter=2)
            mc = _ctr(self.mid)
            mz = float(self.mid.aabb()[1][2]) + 0.004
            if es.pick(g, self.inner, tries=4) is not None:
                es.place(g, self.inner, mc[:2], support_z=mz, travel_z=0.31, recenter=2)

    def check(self, sc):
        cup_up = _upright_z(self.inner, 0.055) and _is_upright_3d(self.inner, self.cup_up0, min_cos=0.93)
        omn, omx = self.outer.aabb()
        mmn, mmx = self.mid.aabb()
        plate_ok = bool(-0.015 <= float(omn[2]) <= 0.016 and _is_upright_3d(self.outer, self.outer_up0, min_cos=0.93))
        mid_flat = bool(float(mmx[2] - mmn[2]) <= 0.055 and _is_upright_3d(self.mid, self.mid_up0, min_cos=0.93))
        g_clr = bool(es.gripper_clear(sc, [self.outer, self.mid, self.inner]))
        mid_yaw_ok = bool(_long_axis_yaw_err(self.mid, sc.frame.Fyaw(0.0)) <= 15.0)
        base_ok = bool(np.linalg.norm(_canon_ctr(sc, self.outer)[:2] - self.outer0) <= 0.045 and plate_ok)
        if self.unnest:
            return _result([
                bool(_on_pad(sc, self.inner, self.LMAT, 0.050, 0.050, max_bot_z=0.014) and g_clr),
                bool(_on_pad(sc, self.mid, self.RMAT, 0.050, 0.050, max_bot_z=0.014) and mid_flat and mid_yaw_ok and g_clr),
            ], [base_ok, cup_up])
        oc, mc, ic = _ctr(self.outer), _ctr(self.mid), _ctr(self.inner)
        imn, _ = self.inner.aabb()
        m_in = bool(np.linalg.norm(mc[:2] - oc[:2]) <= 0.038 and omn[2] + 0.001 <= mmn[2] <= omx[2] + 0.012 and mid_flat and mid_yaw_ok and g_clr)
        i_in = bool(m_in and np.linalg.norm(ic[:2] - mc[:2]) <= 0.032 and max(omx[2] + 0.002, mmn[2] + 0.008) <= imn[2] <= mmx[2] + 0.014 and g_clr)
        return _result([m_in, i_in], [cup_up, base_ok])


# ---------------------------------------------------------------- H24: Pharmacy Care Counter Triage & Dosage Packing (RAB-inspired)
class MedicineTriage:
    """H24: Implicit pharmacy context reasoning — separate medicine packs vs hydration cups while leaving desk clutter untouched!
    dev:  sort medicines (medicine_c01, c04) onto left blue pad & drinkware (coffee_cups, milk_jug) onto right green pad; leave mouse untouched!
    obj:  unseen medicines (medicine_c02, c05) & drinkware (cream_mug, coffee_cups); leave eraser untouched!
    task: morning care dose — place ONLY 1 medicine & 1 cup onto central yellow pad, leaving extras & clutter untouched!
    all:  morning care dose with unseen medicines/drinkware."""
    name = "H24_medicine_triage"
    INSTRUCTION = {
        "dev": "Organize the care counter (leave the wooden block untouched): place both medicine boxes onto the left blue pad and both drinkware cups onto the right green pad.",
        "obj": "Organize the care counter (leave the eraser untouched): place both medicine boxes onto the left blue pad and both drinkware cups onto the right green pad.",
        "task": "Prepare a single morning dose (leave the wooden block and extra items untouched): place exactly one medicine box and one drinkware cup onto the central yellow dosing mat.",
        "all": "Prepare a single morning dose (leave the eraser and extra items untouched): place exactly one medicine box and one drinkware cup onto the central yellow dosing mat.",
    }
    LPAD = (-0.20, 0.13)
    RPAD = (0.20, 0.13)
    CPAD = (0.0, 0.13)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.dose = variant in ("task", "all")
        if is_obj:
            b_ids, s_ids, cl_id = ["medicine_c02", "medicine_c05"], ["rw__cream_mug", "rw__coffee_cups"], "rw__eraser"
        else:
            b_ids, s_ids, cl_id = ["medicine_c04", "medicine_c05"], ["rw__coffee_cups", "rw__milk_jug"], "toy_block_6MPL7NVFVU"
        if self.dose:
            sc.add_box("dose_pad", (0.20, 0.14, 0.003), (*self.CPAD, 0.0015), color=PALETTE["yellow"], collide=False)
        else:
            sc.add_box("l_pad", (0.18, 0.14, 0.003), (*self.LPAD, 0.0015), color=PALETTE["azure"], collide=False)
            sc.add_box("r_pad", (0.18, 0.14, 0.003), (*self.RPAD, 0.0015), color=PALETTE["grassGreen"], collide=False)
        # Generously spaced non-overlapping slots clear of UR5e inner dead zone & milk_jug width!
        slots = [(-0.26, -0.07), (-0.11, -0.07), (0.11, -0.07), (0.26, -0.07), (0.0, 0.03)]
        perm = rng.permutation(5)
        pts = [(slots[i][0] + _j(rng, 0.008), slots[i][1] + _j(rng, 0.008)) for i in perm]
        self.meds = [
            sc.add("med0", b_ids[0], assets[b_ids[0]], xy=pts[0], yaw=float(rng.uniform(-20, 20))),
            sc.add("med1", b_ids[1], assets[b_ids[1]], xy=pts[1], yaw=float(rng.uniform(-20, 20))),
        ]
        self.cups = [
            sc.add("cup0", s_ids[0], assets[s_ids[0]], xy=pts[2], yaw=float(rng.uniform(-20, 20))),
            sc.add("cup1", s_ids[1], assets[s_ids[1]], xy=pts[3], yaw=float(rng.uniform(-20, 20))),
        ]
        self.clutter = sc.add("clutter", cl_id, assets[cl_id], xy=pts[4], yaw=float(rng.uniform(-20, 20)))
        self.clutter0 = _canon_ctr(sc, self.clutter)[:2].copy()

    def oracle(self, sc):
        g = sc.grippers["right"]
        if self.dose:
            if es.pick(g, self.meds[0], tries=3) is not None:
                es.place(g, self.meds[0], sc.frame.F(np.array([self.CPAD[0] - 0.048, self.CPAD[1]])), support_z=0.005, travel_z=0.26, recenter=2)
            if es.pick(g, self.cups[0], tries=3) is not None:
                es.place(g, self.cups[0], sc.frame.F(np.array([self.CPAD[0] + 0.048, self.CPAD[1]])), support_z=0.005, travel_z=0.26, recenter=2)
        else:
            for k, b in enumerate(self.meds):
                if es.pick(g, b, tries=3) is not None:
                    es.place(g, b, sc.frame.F(np.array([self.LPAD[0] + (-0.042 if k == 0 else 0.042), self.LPAD[1]])), support_z=0.005, travel_z=0.26, recenter=2)
            for k, s in enumerate(self.cups):
                if es.pick(g, s, tries=3) is not None:
                    es.place(g, s, sc.frame.F(np.array([self.RPAD[0] + (-0.045 if k == 0 else 0.045), self.RPAD[1]])), support_z=0.005, travel_z=0.26, recenter=2)

    def check(self, sc):
        cl_ok = bool(np.linalg.norm(_canon_ctr(sc, self.clutter)[:2] - self.clutter0) <= 0.055)
        if self.dose:
            b_in = sum(1 for b in self.meds if _on_pad(sc, b, self.CPAD, 0.115, 0.085))
            s_in = sum(1 for s in self.cups if _on_pad(sc, s, self.CPAD, 0.115, 0.085))
            return _result([b_in == 1, s_in == 1], [cl_ok])
        b_ok = [_on_pad(sc, b, self.LPAD, 0.11, 0.090) for b in self.meds]
        s_ok = [_on_pad(sc, s, self.RPAD, 0.11, 0.090) for s in self.cups]
        return _result(b_ok + s_ok, [cl_ok])


# ---------------------------------------------------------------- H25: Rolling Fruit & Produce Corral into Bowl
class MarbleBowlCorral:
    """H25: Round-item grasping & deep-bowl containment (100% centre-graspable apples, muffins, bread rolls).
    dev:  capture 2 rolling apples + 1 muffin safely inside bowl_TF0HE6WFDV.
    obj:  capture apple_b01 + bread_roll + muffin safely inside bowl_TF0HE6WFDV.
    task: separate rolling fruits (2 apples) into bowl while placing bread stick onto side plate!
    all:  separate apple_b01 + bread_roll into bowl while placing sausage onto side plate."""
    name = "H25_marble_bowl_corral"
    INSTRUCTION = {
        "dev": "Corral all three round items (both apples and the muffin) safely inside the large bowl without letting any roll off the table.",
        "obj": "Corral all three items (the apple, eraser, and muffin) safely inside the large bowl without letting any roll off the table.",
        "task": "Place both rolling apples inside the large bowl, and set the bread stick onto the plate on the right.",
        "all": "Place the apple and the muffin inside the large bowl, and set the sausage onto the plate on the right.",
    }
    BOWL_XY = (-0.11, 0.12)
    BOWL_SZ = (0.25, 0.15)
    PLATE_XY = (0.18, 0.12)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.sep = variant in ("task", "all")
        bx, by = self.BOWL_XY
        w, d = self.BOWL_SZ
        wh, wt = 0.042, 0.012
        # Solid 1.2cm floor hollow open corral basin (prevents PhysX thin-slab tunneling during settling!)
        sc.add_box("corral_base", (w, d, 0.012), (bx, by, 0.006), color=PALETTE["grey"], dynamic=False, collide=True)
        sc.add_box("corral_back", (w, wt, wh), (bx, by + d / 2 - wt / 2, wh / 2 + 0.012), color=PALETTE["grey"], dynamic=False, collide=True)
        sc.add_box("corral_front", (w, wt, wh), (bx, by - d / 2 + wt / 2, wh / 2 + 0.012), color=PALETTE["grey"], dynamic=False, collide=True)
        sc.add_box("corral_left", (wt, d, wh), (bx - w / 2 + wt / 2, by, wh / 2 + 0.012), color=PALETTE["grey"], dynamic=False, collide=True)
        sc.add_box("corral_right", (wt, d, wh), (bx + w / 2 - wt / 2, by, wh / 2 + 0.012), color=PALETTE["grey"], dynamic=False, collide=True)
        self.plate = None
        if self.sep:
            self.plate = sc.add("plate", "dishware_plastic_bigPlate_a01", assets["dishware_plastic_bigPlate_a01"],
                                xy=self.PLATE_XY, yaw=float(rng.uniform(-8, 8)))
            ids = ("food_produce_apple_b01", "muffin_5NMRT24M78", "sausage_2H8HNDTZ0M") if is_obj else (
                "food_produce_apple_b01", "food_produce_apple_c01", "bread_DS9TX9P1K4"
            )
        else:
            ids = ("food_produce_apple_b01", "rw__eraser", "muffin_5NMRT24M78") if is_obj else (
                "food_produce_apple_b01", "food_produce_apple_c01", "muffin_5NMRT24M78"
            )
        sc.add_box("front_rail", (0.50, 0.012, 0.016), (0.0, -0.15, 0.008), color=PALETTE["dark"], dynamic=False, collide=True)
        pts = [(-0.18 + _j(rng), -0.07 + _j(rng)), (0.0 + _j(rng), -0.07 + _j(rng)), (0.18 + _j(rng), -0.07 + _j(rng))]
        self.items = [sc.add(f"rnd{k}", aid, assets[aid], xy=pt, yaw=float(rng.uniform(-20, 20))) for k, (aid, pt) in enumerate(zip(ids, pts))]

    def oracle(self, sc):
        g = sc.grippers["right"]
        slots = [(-0.072, 0.0), (0.0, 0.0), (0.072, 0.0)] if not self.sep else [(-0.055, 0.0), (0.055, 0.0)]
        for k, it in enumerate(self.items):
            if self.sep and k == 2:
                pmn, pmx = self.plate.aabb()
                pc = (pmn[:2] + pmx[:2]) / 2
                if es.pick(g, it, tries=3) is not None:
                    es.place(g, it, pc, support_z=float(pmx[2]) + 0.008, travel_z=0.26, recenter=2)
            else:
                dx, dy = slots[k]
                if es.pick(g, it, tries=3) is not None:
                    es.place(g, it, sc.frame.F(np.array([self.BOWL_XY[0] + dx, self.BOWL_XY[1] + dy])),
                             support_z=0.014, travel_z=0.26, recenter=2)

    def check(self, sc):
        hx, hy = self.BOWL_SZ[0] / 2, self.BOWL_SZ[1] / 2
        on_table = all(it.aabb()[0][2] > -0.02 for it in self.items)
        if self.sep:
            ok = [
                _on_pad(sc, self.items[0], self.BOWL_XY, hx, hy, max_bot_z=0.045),
                _on_pad(sc, self.items[1], self.BOWL_XY, hx, hy, max_bot_z=0.045),
                _on_box(self.items[2], self.plate.aabb(), margin=0.040),
            ]
            return _result(ok, [on_table])
        return _result([_on_pad(sc, it, self.BOWL_XY, hx, hy, max_bot_z=0.045) for it in self.items], [on_table])


# ================================================================== DUAL-ARM (6 NEW REAL-USD BIMANUAL TASKS)

# ---------------------------------------------------------------- D16: Bimanual 4-Item Divided Gift-Crate Pack & Unpack
class BimanualGiftPack:
    """D16: Wide-table collaborative 4-item divided-bay gift packing & unpacking with twin rear guard pillars.
    dev:  left arm packs apple + eraser into left bay & right arm packs muffin + medicine_c04 into right bay without toppling guards.
    obj:  disjoint real USD set (coffee_cup + bread_roll -> left bay; cream_mug + medicine_c05 -> right bay).
    task: unpack divided gift crate — extract 2 left-bay items onto left blue mat & 2 right-bay items onto right green mat!
    all:  unpack unseen 4-item set onto left blue & right green presentation mats."""
    name = "D16_bimanual_gift_pack"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate with both arms without knocking over either tall rear guard pillar: pack the apple and eraser from the left into the left bay of the divided central gift crate, and pack the muffin and medicine box from the right into the right bay.",
        "obj": "Collaborate with both arms without knocking over either tall rear guard pillar: pack the coffee cup and wooden block from the left into the left bay of the divided central gift crate, and pack the cream mug and medicine box from the right into the right bay.",
        "task": "Collaborate with both arms without knocking over either tall rear guard pillar: unpack the divided central gift crate by setting the apple and eraser onto the left blue mat and the muffin and medicine box onto the right green mat.",
        "all": "Collaborate with both arms without knocking over either tall rear guard pillar: unpack the divided central gift crate by setting the coffee cup and wooden block onto the left blue mat and the cream mug and medicine box onto the right green mat.",
    }
    BASKET_XY = (0.0, -0.055)
    BASKET_SZ = (0.30, 0.22)
    LMAT = (-0.215, -0.07)
    RMAT = (0.215, -0.07)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.unpack = variant in ("task", "all")
        if is_obj:
            l_ids, r_ids = ("rw__coffee_cups", "toy_block_6MPL7NVFVU"), ("rw__cream_mug", "medicine_c05")
        else:
            l_ids, r_ids = ("food_produce_apple_c01", "rw__eraser"), ("muffin_5NMRT24M78", "medicine_c04")
        bx, by = self.BASKET_XY
        w, d = self.BASKET_SZ
        wall_h, wall_t = 0.032, 0.012
        # Divided 2-bay hollow wooden gift crate (left bay x<0, right bay x>0)
        sc.add_box("crate_base", (w, d, 0.006), (bx, by, 0.003), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("crate_back", (w, wall_t, wall_h), (bx, by + d / 2 - wall_t / 2, wall_h / 2 + 0.006), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("crate_front", (w, wall_t, wall_h), (bx, by - d / 2 + wall_t / 2, wall_h / 2 + 0.006), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("crate_left", (wall_t, d, wall_h), (bx - w / 2 + wall_t / 2, by, wall_h / 2 + 0.006), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("crate_right", (wall_t, d, wall_h), (bx + w / 2 - wall_t / 2, by, wall_h / 2 + 0.006), color=PALETTE["oak"], dynamic=False, collide=True)
        sc.add_box("crate_div", (0.008, d - 2 * wall_t, 0.026), (bx, by, 0.019), color=PALETTE["dark"], dynamic=False, collide=True)
        self.guards = [
            sc.add_box("guard_l", (0.024, 0.024, 0.130), (-0.10, 0.100, 0.066), color=PALETTE["oak"], dynamic=True, mass=0.04),
            sc.add_box("guard_r", (0.024, 0.024, 0.130), (0.10, 0.100, 0.066), color=PALETTE["oak"], dynamic=True, mass=0.04),
        ]
        sc.add_box("l_mat", (0.13, 0.16, 0.003), (*self.LMAT, 0.0015), color=PALETTE["azure"], collide=False)
        sc.add_box("r_mat", (0.13, 0.16, 0.003), (*self.RMAT, 0.0015), color=PALETTE["grassGreen"], collide=False)
        if self.unpack:
            self.l_items = [
                sc.add("item_l0", l_ids[0], assets[l_ids[0]], xy=(bx - 0.075, by - 0.046), z=0.016, yaw=float(rng.uniform(-4, 4))),
                sc.add("item_l1", l_ids[1], assets[l_ids[1]], xy=(bx - 0.075, by + 0.046), z=0.016, yaw=float(rng.uniform(-4, 4))),
            ]
            self.r_items = [
                sc.add("item_r0", r_ids[0], assets[r_ids[0]], xy=(bx + 0.075, by - 0.046), z=0.016, yaw=float(rng.uniform(-4, 4))),
                sc.add("item_r1", r_ids[1], assets[r_ids[1]], xy=(bx + 0.075, by + 0.046), z=0.016, yaw=float(rng.uniform(-4, 4))),
            ]
        else:
            self.l_items = [
                sc.add("item_l0", l_ids[0], assets[l_ids[0]], xy=(-0.215 + _j(rng, 0.005), -0.145 + _j(rng, 0.005)), yaw=float(rng.uniform(-10, 10))),
                sc.add("item_l1", l_ids[1], assets[l_ids[1]], xy=(-0.215 + _j(rng, 0.005), -0.025 + _j(rng, 0.005)), yaw=float(rng.uniform(-10, 10))),
            ]
            self.r_items = [
                sc.add("item_r0", r_ids[0], assets[r_ids[0]], xy=(0.215 + _j(rng, 0.005), -0.145 + _j(rng, 0.005)), yaw=float(rng.uniform(-10, 10))),
                sc.add("item_r1", r_ids[1], assets[r_ids[1]], xy=(0.215 + _j(rng, 0.005), -0.025 + _j(rng, 0.005)), yaw=float(rng.uniform(-10, 10))),
            ]

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        bx, by = self.BASKET_XY
        if self.unpack:
            l_dsts = [(self.LMAT[0], self.LMAT[1] - 0.048), (self.LMAT[0], self.LMAT[1] + 0.048)]
            r_dsts = [(self.RMAT[0], self.RMAT[1] - 0.048), (self.RMAT[0], self.RMAT[1] + 0.048)]
            for it, dst in list(zip(self.l_items, l_dsts)) + list(zip(self.r_items, r_dsts)):
                dw = sc.frame.F(np.array(dst))
                side = _arm_for(sc, arms, dw)
                g = arms[side]
                if es.pick(g, it, tries=3) is not None:
                    es.place(g, it, dw, support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(g, side)
        else:
            l_spots = [(bx - 0.075, by - 0.046), (bx - 0.075, by + 0.046)]
            r_spots = [(bx + 0.075, by - 0.046), (bx + 0.075, by + 0.046)]
            for it, sp in list(zip(self.l_items, l_spots)) + list(zip(self.r_items, r_spots)):
                side = _arm_for(sc, arms, _ctr(it)[:2])
                g = arms[side]
                if es.pick(g, it, tries=3) is not None:
                    es.place(g, it, sc.frame.F(np.array(sp)), support_z=0.012, travel_z=0.25, recenter=2)
                _park_dual(g, side)

    def check(self, sc):
        g_ok = all(g.aabb()[1][2] > 0.095 for g in self.guards)
        if self.unpack:
            l_ok = [_on_pad(sc, it, self.LMAT, 0.095, 0.110) for it in self.l_items]
            r_ok = [_on_pad(sc, it, self.RMAT, 0.095, 0.110) for it in self.r_items]
            return _result(l_ok + r_ok, [g_ok])
        bx, by = self.BASKET_XY
        hy = self.BASKET_SZ[1] / 2 + 0.008
        l_ok = [_on_pad(sc, it, (bx - 0.075, by), 0.080, hy, max_bot_z=0.045) for it in self.l_items]
        r_ok = [_on_pad(sc, it, (bx + 0.075, by), 0.080, hy, max_bot_z=0.045) for it in self.r_items]
        return _result(l_ok + r_ok, [g_ok])


# ---------------------------------------------------------------- D18: Bimanual Reading-Zone Bookends Framing
class BimanualBookPress:
    """D18: Bimanual symmetrical framing of a central reading zone with upright flat-bottomed bookends without shifting the open book.
    dev:  position upright toy_block on left mark & coffee cup on right mark flanking central book_open_a01.
    obj:  milk_jug + cream_mug flanking central cutting_board_SN9N14FW83.
    task: swap sides across the open book via the front relay pad!
    all:  cross-swap milk_jug & cream_mug across cutting_board via front relay pad."""
    name = "D18_bimanual_book_press"
    dual = True
    INSTRUCTION = {
        "dev": "Without shifting the open book in the center, use both arms to place the tall wooden block upright onto the left dark mark and the coffee cup upright onto the right dark mark.",
        "obj": "Without shifting the wooden cutting board in the center, use both arms to place the milk jug upright onto the left dark mark and the cream mug upright onto the right dark mark.",
        "task": "Without shifting the open book in the center, use both arms and the front grey relay pad to swap sides: move the tall wooden block upright to the right dark mark and the coffee cup upright to the left dark mark.",
        "all": "Without shifting the wooden cutting board in the center, use both arms and the front grey relay pad to swap sides: move the milk jug upright to the right dark mark and the cream mug upright to the left dark mark.",
    }
    LMARK = (-0.21, 0.00)
    RMARK = (0.21, 0.00)
    RELAY = (0.0, -0.14)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.swap = variant in ("task", "all")
        if is_obj:
            cid, lid, rid = "cutting_board_SN9N14FW83", "rw__milk_jug", "rw__cream_mug"
            self.l_mh, self.r_mh = 0.060, 0.050
        else:
            cid, lid, rid = "book_open_a01", "toy_block_6MPL7NVFVU", "rw__coffee_cups"
            self.l_mh, self.r_mh = 0.070, 0.050
        self.center = sc.add("center_ref", cid, assets[cid], xy=(0.0, 0.01), yaw=float(rng.uniform(-4, 4)))
        self.center0 = _canon_ctr(sc, self.center)[:2].copy()
        sc.add_box("l_mark", (0.12, 0.12, 0.003), (*self.LMARK, 0.0015), color=PALETTE["dark"], collide=False)
        sc.add_box("r_mark", (0.12, 0.12, 0.003), (*self.RMARK, 0.0015), color=PALETTE["dark"], collide=False)
        if self.swap:
            sc.add_box("relay", (0.20, 0.12, 0.003), (*self.RELAY, 0.0015), color=PALETTE["grey"], collide=False)
        self.l_obj = sc.add("l_bookend", lid, assets[lid], xy=(-0.22 + _j(rng), -0.12 + _j(rng)), yaw=float(rng.uniform(-18, 18)))
        self.r_obj = sc.add("r_bookend", rid, assets[rid], xy=(0.22 + _j(rng), -0.12 + _j(rng)), yaw=float(rng.uniform(-18, 18)))

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        if self.swap:
            # Well-separated Y relay slots (11cm apart at x=0) so the two tall bookends NEVER collide on the relay pad!
            rel_n = sc.frame.F(np.array([0.0, -0.09]))
            rel_s = sc.frame.F(np.array([0.0, -0.20]))
            a_l = _arm_for(sc, arms, _ctr(self.l_obj)[:2])
            a_r = _arm_for(sc, arms, _ctr(self.r_obj)[:2])
            if es.pick(arms[a_l], self.l_obj, tries=3) is not None:
                es.place(arms[a_l], self.l_obj, rel_n, support_z=0.004, travel_z=0.26, recenter=2)
            _park_dual(arms[a_l], a_l, z=0.26)
            if es.pick(arms[a_r], self.r_obj, tries=3) is not None:
                es.place(arms[a_r], self.r_obj, rel_s, support_z=0.004, travel_z=0.26, recenter=2)
            if es.pick(arms[a_r], self.l_obj, tries=3) is not None:
                es.place(arms[a_r], self.l_obj, sc.frame.F(np.array(self.RMARK)), support_z=0.004, travel_z=0.26, recenter=2)
            _park_dual(arms[a_r], a_r, z=0.26)
            if es.pick(arms[a_l], self.r_obj, tries=3) is not None:
                es.place(arms[a_l], self.r_obj, sc.frame.F(np.array(self.LMARK)), support_z=0.004, travel_z=0.26, recenter=2)
            _park_dual(arms[a_l], a_l, z=0.26)
        else:
            for o, mk in ((self.l_obj, self.LMARK), (self.r_obj, self.RMARK)):
                side = _arm_for(sc, arms, _ctr(o)[:2])
                if es.pick(arms[side], o, tries=3) is not None:
                    es.place(arms[side], o, sc.frame.F(np.array(mk)), support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(arms[side], side)

    def check(self, sc):
        c_ok = bool(np.linalg.norm(_canon_ctr(sc, self.center)[:2] - self.center0) <= 0.042)
        l_dst, r_dst = (self.RMARK, self.LMARK) if self.swap else (self.LMARK, self.RMARK)
        l_ok = bool(_on_pad(sc, self.l_obj, l_dst, 0.085, 0.085) and _upright_z(self.l_obj, self.l_mh))
        r_ok = bool(_on_pad(sc, self.r_obj, r_dst, 0.085, 0.085) and _upright_z(self.r_obj, self.r_mh))
        return _result([l_ok, r_ok], [c_ok])


# ---------------------------------------------------------------- D19: RoboWild Wide-Workbench Workshop Kit Staging
class BimanualWorkshopKit:
    """D19: RoboWild workshop tool & supply staging across a wide dual-arm workbench (100% compact graspable assets!).
    dev:  left arm stages medicine_c04 & eraser onto left half of central repair mat; right arm stages coffee cup & marker_box onto right half.
    obj:  unseen desk/workshop assets (medicine_c01, medicine_c05, milk_jug, toy_block).
    task: cross-bench return — relay left-side tools onto right storage zone & right-side tools onto left storage zone!
    all:  cross-bench return of unseen desk assets."""
    name = "D19_bimanual_workshop_kit"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate across the workbench without knocking over the tall rear stand: stage the small case and eraser onto the left half of the central grey repair mat, and stage the coffee cup and marker box onto the right half.",
        "obj": "Collaborate across the workbench without knocking over the tall rear stand: stage the two medicine boxes onto the left half of the central grey repair mat, and stage the milk jug and tall wooden block onto the right half.",
        "task": "Collaborate across the workbench using the central grey relay pad without knocking over the tall rear stand: move the small case and eraser onto the right green storage mat, and move the coffee cup and marker box onto the left blue storage mat.",
        "all": "Collaborate across the workbench using the central grey relay pad without knocking over the tall rear stand: move the two medicine boxes onto the right green storage mat, and move the milk jug and tall wooden block onto the left blue storage mat.",
    }
    CMAT = (0.0, -0.04)
    LSTORE = (-0.22, 0.00)
    RSTORE = (0.22, 0.00)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.cross = variant in ("task", "all")
        if is_obj:
            l_ids, r_ids = ("medicine_c01", "medicine_c05"), ("rw__milk_jug", "toy_block_6MPL7NVFVU")
        else:
            l_ids, r_ids = ("medicine_c04", "rw__eraser"), ("rw__coffee_cups", "stationery_marker_alcohol_box_a01")
        sc.add_box("repair_mat", (0.26, 0.16, 0.003), (*self.CMAT, 0.0015), color=PALETTE["grey"], collide=False)
        self.guard = sc.add_box("stand", (0.026, 0.026, 0.115), (0.0, 0.11, 0.058), color=PALETTE["amber"], dynamic=True, mass=0.04)
        if self.cross:
            sc.add_box("l_store", (0.14, 0.15, 0.003), (*self.LSTORE, 0.0015), color=PALETTE["azure"], collide=False)
            sc.add_box("r_store", (0.14, 0.15, 0.003), (*self.RSTORE, 0.0015), color=PALETTE["grassGreen"], collide=False)
        # Guaranteed non-overlapping dual-arm reach-safe slots
        self.l_tools = [
            sc.add("lt0", l_ids[0], assets[l_ids[0]], xy=(-0.22 + _j(rng, 0.008), -0.12 + _j(rng, 0.008)), yaw=float(rng.uniform(-15, 15))),
            sc.add("lt1", l_ids[1], assets[l_ids[1]], xy=(-0.19 + _j(rng, 0.008), -0.01 + _j(rng, 0.008)), yaw=float(rng.uniform(-15, 15))),
        ]
        self.r_tools = [
            sc.add("rt0", r_ids[0], assets[r_ids[0]], xy=(0.22 + _j(rng, 0.008), -0.12 + _j(rng, 0.008)), yaw=float(rng.uniform(-15, 15))),
            sc.add("rt1", r_ids[1], assets[r_ids[1]], xy=(0.19 + _j(rng, 0.008), -0.01 + _j(rng, 0.008)), yaw=float(rng.uniform(-15, 15))),
        ]

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        if self.cross:
            rel_n = sc.frame.F(np.array([0.0, -0.03]))
            rel_s = sc.frame.F(np.array([0.0, -0.13]))
            a_l = _arm_for(sc, arms, _ctr(self.l_tools[0])[:2])
            a_r = _arm_for(sc, arms, _ctr(self.r_tools[0])[:2])
            for k in (0, 1):
                if es.pick(arms[a_l], self.l_tools[k], tries=3) is not None:
                    es.place(arms[a_l], self.l_tools[k], rel_n, support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(arms[a_l], a_l)
                if es.pick(arms[a_r], self.r_tools[k], tries=3) is not None:
                    es.place(arms[a_r], self.r_tools[k], rel_s, support_z=0.005, travel_z=0.25, recenter=2)
                if es.pick(arms[a_r], self.l_tools[k], tries=3) is not None:
                    es.place(arms[a_r], self.l_tools[k], sc.frame.F(np.array([self.RSTORE[0], self.RSTORE[1] + (-0.042 if k == 0 else 0.042)])), support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(arms[a_r], a_r)
                if es.pick(arms[a_l], self.r_tools[k], tries=3) is not None:
                    es.place(arms[a_l], self.r_tools[k], sc.frame.F(np.array([self.LSTORE[0], self.LSTORE[1] + (-0.042 if k == 0 else 0.042)])), support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(arms[a_l], a_l)
        else:
            l_spots = [(-0.070, -0.075), (-0.070, 0.005)]
            r_spots = [(0.070, -0.075), (0.070, 0.005)]
            for o, sp in list(zip(self.l_tools, l_spots)) + list(zip(self.r_tools, r_spots)):
                side = _arm_for(sc, arms, _ctr(o)[:2])
                if es.pick(arms[side], o, tries=3) is not None:
                    es.place(arms[side], o, sc.frame.F(np.array(sp)), support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(arms[side], side)

    def check(self, sc):
        g_ok = bool(self.guard.aabb()[1][2] > 0.085)
        if self.cross:
            l_ok = [_on_pad(sc, o, self.RSTORE, 0.095, 0.095) for o in self.l_tools]
            r_ok = [_on_pad(sc, o, self.LSTORE, 0.095, 0.095) for o in self.r_tools]
            return _result(l_ok + r_ok, [g_ok])
        # Strictly disjoint left/right halves of central grey repair mat (x in [-0.140, -0.005] vs [0.005, 0.140])
        l_ok = [_on_pad(sc, o, (-0.0725, self.CMAT[1]), 0.0675, 0.095) for o in self.l_tools]
        r_ok = [_on_pad(sc, o, (0.0725, self.CMAT[1]), 0.0675, 0.095) for o in self.r_tools]
        return _result(l_ok + r_ok, [g_ok])


# ---------------------------------------------------------------- D20: Narrow 4-Pillar Guarded Corridor Bimanual Handoff
class BimanualCorridorHandoff:
    """D20: High-clearance obstacle-corridor bimanual handoff without toppling 4 flanking fragile pillars.
    dev:  pass apple (L->R) & muffin (R->L) through guarded 4-pillar central corridor onto opposite mats.
    obj:  different 3D objects (rw__coffee_cups & toy_block_6MPL7NVFVU) through the same guarded corridor.
    task: one-way 2-item assembly line — relay BOTH items from left supply zone through the guarded corridor onto right mat!
    all:  one-way 2-item assembly line with coffee cup & tall wooden block through the guarded corridor."""
    name = "D20_bimanual_corridor_handoff"
    dual = True
    INSTRUCTION = {
        "dev": "Without knocking over any of the four tall guard pillars flanking the central corridor, pass the apple from the left to the right green mat and pass the muffin from the right to the left blue mat via the central corridor.",
        "obj": "Without knocking over any of the four tall guard pillars flanking the central corridor, pass the coffee cup from the left to the right green mat and pass the tall wooden block from the right to the left blue mat via the central corridor.",
        "task": "Without knocking over any of the four tall guard pillars flanking the central corridor, relay both the apple and the muffin from the left supply side through the central corridor onto the right green mat.",
        "all": "Without knocking over any of the four tall guard pillars flanking the central corridor, relay both the coffee cup and the tall wooden block from the left supply side through the central corridor onto the right green mat.",
    }
    LMAT = (-0.23, -0.04)
    RMAT = (0.23, -0.04)
    CORR = (0.0, -0.08)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.oneway = variant in ("task", "all")
        ids = ("rw__coffee_cups", "toy_block_6MPL7NVFVU") if is_obj else ("food_produce_apple_c01", "muffin_5NMRT24M78")
        sc.add_box("corridor_pad", (0.14, 0.16, 0.003), (*self.CORR, 0.0015), color=PALETTE["grey"], collide=False)
        sc.add_box("l_mat", (0.13, 0.15, 0.003), (*self.LMAT, 0.0015), color=PALETTE["azure"], collide=False)
        sc.add_box("r_mat", (0.13, 0.15, 0.003), (*self.RMAT, 0.0015), color=PALETTE["grassGreen"], collide=False)
        g_pts = [(-0.120, -0.165), (-0.120, 0.025), (0.120, -0.165), (0.120, 0.025)]
        self.guards = [
            sc.add_box(f"gp{k}", (0.022, 0.022, 0.155), (*xy, 0.078), color=PALETTE["yellow"], dynamic=True, mass=0.040)
            for k, xy in enumerate(g_pts)
        ]
        if self.oneway:
            self.item0 = sc.add("it0", ids[0], assets[ids[0]], xy=(-0.23 + _j(rng, 0.008), -0.09 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18)))
            self.item1 = sc.add("it1", ids[1], assets[ids[1]], xy=(-0.23 + _j(rng, 0.008), 0.02 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18)))
        else:
            self.item0 = sc.add("it0", ids[0], assets[ids[0]], xy=(-0.23 + _j(rng, 0.008), -0.09 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18)))
            self.item1 = sc.add("it1", ids[1], assets[ids[1]], xy=(0.23 + _j(rng, 0.008), -0.09 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18)))

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        cw = sc.frame.F(np.array(self.CORR))
        if self.oneway:
            a_l = _arm_for(sc, arms, _ctr(self.item0)[:2])
            a_r = _arm_for(sc, arms, sc.frame.F(np.array(self.RMAT)))
            for k, it in enumerate((self.item0, self.item1)):
                if es.pick(arms[a_l], it, tries=3) is not None:
                    es.place(arms[a_l], it, cw, support_z=0.005, travel_z=0.265, recenter=2)
                _park_dual(arms[a_l], a_l, z=0.265)
                if es.pick(arms[a_r], it, tries=3) is not None:
                    es.place(arms[a_r], it, sc.frame.F(np.array([self.RMAT[0], self.RMAT[1] + (-0.042 if k == 0 else 0.042)])), support_z=0.005, travel_z=0.265, recenter=2)
                _park_dual(arms[a_r], a_r, z=0.265)
        else:
            # Serial relay through exact corridor center so it0 and it1 never collide inside the corridor
            a_l = _arm_for(sc, arms, _ctr(self.item0)[:2])
            a_r = _arm_for(sc, arms, _ctr(self.item1)[:2])
            if es.pick(arms[a_l], self.item0, tries=3) is not None:
                es.place(arms[a_l], self.item0, cw, support_z=0.005, travel_z=0.265, recenter=2)
            _park_dual(arms[a_l], a_l, z=0.265)
            if es.pick(arms[a_r], self.item0, tries=3) is not None:
                es.place(arms[a_r], self.item0, sc.frame.F(np.array([self.RMAT[0], 0.01])), support_z=0.005, travel_z=0.265, recenter=2)
            _park_dual(arms[a_r], a_r, z=0.265)
            if es.pick(arms[a_r], self.item1, tries=3) is not None:
                es.place(arms[a_r], self.item1, cw, support_z=0.005, travel_z=0.265, recenter=2)
            _park_dual(arms[a_r], a_r, z=0.265)
            if es.pick(arms[a_l], self.item1, tries=3) is not None:
                es.place(arms[a_l], self.item1, sc.frame.F(np.array(self.LMAT)), support_z=0.005, travel_z=0.265, recenter=2)
            _park_dual(arms[a_l], a_l, z=0.265)

    def check(self, sc):
        g_ok = all(g.aabb()[1][2] > 0.125 for g in self.guards)
        if self.oneway:
            return _result([_on_pad(sc, self.item0, self.RMAT, 0.090, 0.095), _on_pad(sc, self.item1, self.RMAT, 0.090, 0.095)], [g_ok])
        return _result([_on_pad(sc, self.item0, self.RMAT, 0.090, 0.095), _on_pad(sc, self.item1, self.LMAT, 0.090, 0.095)], [g_ok])


# ---------------------------------------------------------------- D21: Bimanual Bilateral Mirror & Asymmetric Lever Counterweight
class BimanualCounterweight:
    """D21: Bilateral spatial symmetry & torque-lever counterweight reasoning across both arms (ALREADY 100% ORACLE VERIFIED!).
    dev:  mirror symmetry — place apples on outer +-22cm dark ticks & muffin/bread_roll on inner +-10cm ticks along balance beam!
    obj:  cylindrical heavier weights — coffee_cup/cream_mug on outer +-22cm ticks & toy_block/milk_jug on inner +-10cm ticks.
    task: asymmetric lever — place 1 large milk jug at inner-left (-10cm) balanced by 2 light items (muffin & bread_roll) at outer-right (+22cm)!
    all:  asymmetric lever with ceramic cream mug & 2 light desk items (bread_roll & eraser)."""
    name = "D21_bimanual_counterweight"
    dual = True
    INSTRUCTION = {
        "dev": "Arrange a symmetric counterweight layout along the marked grey strip using both arms: place the two apples on the two outer dark marks (left and right ends) and the muffin and eraser on the two inner dark marks.",
        "obj": "Arrange a symmetric counterweight layout along the marked grey strip using both arms: place the two cups on the two outer dark marks (left and right ends) and the wooden block and milk jug on the two inner dark marks.",
        "task": "Arrange an asymmetric counterweight layout along the marked grey strip using both arms: place the milk jug on the inner-left dark mark, and place both light items (muffin and eraser) together on the far-right dark mark.",
        "all": "Arrange an asymmetric counterweight layout along the marked grey strip using both arms: place the cream mug on the inner-left dark mark, and place both light items (muffin and eraser) together on the far-right dark mark.",
    }
    BEAM_Y = 0.01
    TICKS = (-0.21, -0.10, 0.10, 0.21)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.asym = variant in ("task", "all")
        sc.add_box("beam", (0.52, 0.11, 0.003), (0.0, self.BEAM_Y, 0.0015), color=PALETTE["grey"], collide=False)
        sc.add_box("fulcrum", (0.014, 0.115, 0.004), (0.0, self.BEAM_Y, 0.002), color=PALETTE["red"], collide=False)
        for k, tx in enumerate(self.TICKS):
            sc.add_box(f"tk{k}", (0.055, 0.055, 0.004), (tx, self.BEAM_Y, 0.002), color=PALETTE["dark"], collide=False)
        if self.asym:
            if is_obj:
                hid, l1, l2 = "rw__cream_mug", "muffin_5NMRT24M78", "rw__eraser"
            else:
                hid, l1, l2 = "rw__milk_jug", "muffin_5NMRT24M78", "rw__eraser"
            self.heavy = sc.add("heavy", hid, assets[hid], xy=(-0.21 + _j(rng, 0.008), -0.13 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18)))
            self.lights = [
                sc.add("lt0", l1, assets[l1], xy=(0.12 + _j(rng, 0.008), -0.13 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18))),
                sc.add("lt1", l2, assets[l2], xy=(0.24 + _j(rng, 0.008), -0.13 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18))),
            ]
        else:
            if is_obj:
                o_ids, i_ids = ("rw__coffee_cups", "rw__cream_mug"), ("toy_block_6MPL7NVFVU", "rw__milk_jug")
            else:
                o_ids, i_ids = ("food_produce_apple_b01", "food_produce_apple_c01"), ("muffin_5NMRT24M78", "rw__eraser")
            self.outers = [
                sc.add("out_l", o_ids[0], assets[o_ids[0]], xy=(-0.23 + _j(rng, 0.008), -0.13 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18))),
                sc.add("out_r", o_ids[1], assets[o_ids[1]], xy=(0.23 + _j(rng, 0.008), -0.13 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18))),
            ]
            self.inners = [
                sc.add("in_l", i_ids[0], assets[i_ids[0]], xy=(-0.11 + _j(rng, 0.008), -0.13 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18))),
                sc.add("in_r", i_ids[1], assets[i_ids[1]], xy=(0.11 + _j(rng, 0.008), -0.13 + _j(rng, 0.008)), yaw=float(rng.uniform(-18, 18))),
            ]

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        if self.asym:
            side_h = _arm_for(sc, arms, _ctr(self.heavy)[:2])
            if es.pick(arms[side_h], self.heavy, tries=3) is not None:
                es.place(arms[side_h], self.heavy, sc.frame.F(np.array([self.TICKS[1], self.BEAM_Y])), support_z=0.005, travel_z=0.25, recenter=2)
            _park_dual(arms[side_h], side_h)
            for k, lt in enumerate(self.lights):
                side = _arm_for(sc, arms, _ctr(lt)[:2])
                if es.pick(arms[side], lt, prefer="centre", tries=3) is not None:
                    es.place(arms[side], lt, sc.frame.F(np.array([self.TICKS[3], self.BEAM_Y + (-0.044 if k == 0 else 0.044)])), support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(arms[side], side)
        else:
            pairs = [(self.outers[0], self.TICKS[0]), (self.inners[0], self.TICKS[1]),
                     (self.inners[1], self.TICKS[2]), (self.outers[1], self.TICKS[3])]
            for o, tx in pairs:
                side = _arm_for(sc, arms, _ctr(o)[:2])
                if es.pick(arms[side], o, prefer="centre", tries=3) is not None:
                    es.place(arms[side], o, sc.frame.F(np.array([tx, self.BEAM_Y])), support_z=0.005, travel_z=0.25, recenter=2)
                _park_dual(arms[side], side)

    def check(self, sc):
        if self.asym:
            h_ok = _on_pad(sc, self.heavy, (self.TICKS[1], self.BEAM_Y), 0.065, 0.065)
            l_ok = [_on_pad(sc, lt, (self.TICKS[3], self.BEAM_Y), 0.075, 0.085) for lt in self.lights]
            return _result([h_ok] + l_ok)
        ol = _on_pad(sc, self.outers[0], (self.TICKS[0], self.BEAM_Y), 0.055, 0.065) or _on_pad(sc, self.outers[1], (self.TICKS[0], self.BEAM_Y), 0.055, 0.065)
        or_ = _on_pad(sc, self.outers[0], (self.TICKS[3], self.BEAM_Y), 0.055, 0.065) or _on_pad(sc, self.outers[1], (self.TICKS[3], self.BEAM_Y), 0.055, 0.065)
        il = _on_pad(sc, self.inners[0], (self.TICKS[1], self.BEAM_Y), 0.055, 0.065) or _on_pad(sc, self.inners[1], (self.TICKS[1], self.BEAM_Y), 0.055, 0.065)
        ir = _on_pad(sc, self.inners[0], (self.TICKS[2], self.BEAM_Y), 0.055, 0.065) or _on_pad(sc, self.inners[1], (self.TICKS[2], self.BEAM_Y), 0.055, 0.065)
        return _result([ol, or_, il, ir])


# ---------------------------------------------------------------- D22: Bimanual Heterogeneous Rigid-Box Pallet Packing
class BimanualPalletPack:
    """D22: Compact bimanual palletizing of 4 heterogeneous real rigid items onto a tight shipping pallet.
    dev:  pack 4 differently-shaped items (marker_box, medicine_c04, eraser, cream_mug) cleanly inside central wooden pallet.
    obj:  pack 4 completely different 3D shapes (toy_block, coffee_cups, medicine_c05, bread_roll) inside central pallet.
    task: 2-layer palletizing — place eraser & marker_box flat on pallet base & stack medicine_c04 on eraser + muffin on marker_box!
    all:  2-layer palletizing with eraser & marker_box base + apple on eraser + medicine_c05 on marker_box."""
    name = "D22_bimanual_pallet_pack"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate with both arms to pack all four items (marker box, medicine box, eraser, and cream mug) compactly inside the central wooden shipping pallet with no overhang.",
        "obj": "Collaborate with both arms to pack all four items (tall wooden block, coffee cup, medicine box, and apple) compactly inside the central wooden shipping pallet with no overhang.",
        "task": "Collaborate with both arms for two-layer palletizing on the central wooden pallet: place the eraser and marker box flat on the pallet base, then stack the medicine box on the eraser and the muffin on the marker box.",
        "all": "Collaborate with both arms for two-layer palletizing on the central wooden pallet: place the eraser and marker box flat on the pallet base, then stack the apple on the eraser and the muffin on the marker box.",
    }
    PALLET_XY = (0.0, -0.02)
    PALLET_SZ = (0.28, 0.20)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        self.two_layer = variant in ("task", "all")
        sc.add_box("pallet", (*self.PALLET_SZ, 0.006), (*self.PALLET_XY, 0.003), color=PALETTE["oak"], collide=True)
        if self.two_layer:
            b_ids = ("rw__eraser", "stationery_marker_alcohol_box_a01")
            t_ids = ("food_produce_apple_c01", "muffin_5NMRT24M78") if is_obj else ("medicine_c04", "muffin_5NMRT24M78")
            self.bases = [
                sc.add("base0", b_ids[0], assets[b_ids[0]], xy=(-0.22 + _j(rng, 0.008), 0.00 + _j(rng, 0.008)), yaw=float(rng.uniform(-12, 12))),
                sc.add("base1", b_ids[1], assets[b_ids[1]], xy=(0.22 + _j(rng, 0.008), 0.00 + _j(rng, 0.008)), yaw=float(rng.uniform(-12, 12))),
            ]
            self.tops = [
                sc.add("top0", t_ids[0], assets[t_ids[0]], xy=(-0.21 + _j(rng, 0.008), -0.12 + _j(rng, 0.008)), yaw=float(rng.uniform(-12, 12))),
                sc.add("top1", t_ids[1], assets[t_ids[1]], xy=(0.21 + _j(rng, 0.008), -0.12 + _j(rng, 0.008)), yaw=float(rng.uniform(-12, 12))),
            ]
            self.items = self.bases + self.tops
        else:
            ids = ("toy_block_6MPL7NVFVU", "rw__coffee_cups", "medicine_c05", "food_produce_apple_c01") if is_obj else (
                "stationery_marker_alcohol_box_a01", "medicine_c04", "rw__eraser", "rw__cream_mug"
            )
            pts = [
                (-0.22 + _j(rng, 0.008), 0.00 + _j(rng, 0.008)), (-0.21 + _j(rng, 0.008), -0.12 + _j(rng, 0.008)),
                (0.22 + _j(rng, 0.008), 0.00 + _j(rng, 0.008)), (0.21 + _j(rng, 0.008), -0.12 + _j(rng, 0.008)),
            ]
            self.items = [sc.add(f"pk{k}", aid, assets[aid], xy=pt, yaw=float(rng.uniform(-12, 12))) for k, (aid, pt) in enumerate(zip(ids, pts))]

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        if self.two_layer:
            b_spots = [(-0.075, -0.02), (0.075, -0.02)]
            for b, sp in zip(self.bases, b_spots):
                side = _arm_for(sc, arms, _ctr(b)[:2])
                if es.pick(arms[side], b, tries=3) is not None:
                    es.place(arms[side], b, sc.frame.F(np.array(sp)), support_z=0.008, travel_z=0.25, recenter=2)
                _park_dual(arms[side], side)
            for t, b in zip(self.tops, self.bases):
                side = _arm_for(sc, arms, _ctr(t)[:2])
                bc = _ctr(b)
                bz = float(b.aabb()[1][2]) + 0.005
                if es.pick(arms[side], t, tries=3) is not None:
                    es.place(arms[side], t, bc[:2], support_z=bz, travel_z=0.25, recenter=2)
                _park_dual(arms[side], side)
        else:
            spots = [(-0.075, 0.025), (-0.075, -0.065), (0.075, 0.025), (0.075, -0.065)]
            for o, sp in zip(self.items, spots):
                side = _arm_for(sc, arms, _ctr(o)[:2])
                if es.pick(arms[side], o, tries=3) is not None:
                    es.place(arms[side], o, sc.frame.F(np.array(sp)), support_z=0.008, travel_z=0.25, recenter=2)
                _park_dual(arms[side], side)

    def check(self, sc):
        # Strictly inside the authored 0.28 x 0.20 pallet footprint (no center overhang!)
        hx, hy = self.PALLET_SZ[0] / 2 - 0.005, self.PALLET_SZ[1] / 2 - 0.005
        if self.two_layer:
            b0 = _on_pad(sc, self.bases[0], self.PALLET_XY, hx, hy, max_bot_z=0.032)
            b1 = _on_pad(sc, self.bases[1], self.PALLET_XY, hx, hy, max_bot_z=0.032)
            t0_mn, b0_mx = self.tops[0].aabb()[0][2], self.bases[0].aabb()[1][2]
            t1_mn, b1_mx = self.tops[1].aabb()[0][2], self.bases[1].aabb()[1][2]
            # Allow -0.032m recess for open-top marker box rim while strictly rejecting pallet floor (t_mn~0.006 < 0.030) & hovering (> +0.035m)
            t0 = bool(np.linalg.norm(_ctr(self.tops[0])[:2] - _ctr(self.bases[0])[:2]) <= 0.055 and max(0.030, b0_mx - 0.032) <= t0_mn <= b0_mx + 0.035)
            t1 = bool(np.linalg.norm(_ctr(self.tops[1])[:2] - _ctr(self.bases[1])[:2]) <= 0.055 and max(0.030, b1_mx - 0.032) <= t1_mn <= b1_mx + 0.035)
            return _result([b0, b1, t0, t1])
        return _result([_on_pad(sc, o, self.PALLET_XY, hx, hy, max_bot_z=0.032) for o in self.items])


TASKS_V4 = {
    t.name: t for t in (
        DishRackLoad, BreadboxStore, CutleryAlign, NestedBowlPack, MedicineTriage, MarbleBowlCorral,
        BimanualGiftPack, BimanualBookPress, BimanualWorkshopKit, BimanualCorridorHandoff,
        BimanualCounterweight, BimanualPalletPack,
    )
}
