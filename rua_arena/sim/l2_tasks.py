"""EvoTable L2 task definitions: generator (setup), privileged oracle, and checker.

Each task exposes: setup(scene, rng, variant, assets) / oracle(scene) / check(scene) -> dict(success, score, subgoals).
Tasks can also implement after_start(scene) to record the settled state before the first check.
`assets` maps asset ids to root usd paths (from e0/all.tsv).
"""
import math
import os

import numpy as np

import evotable_sim as es

PENCILS = ["azure", "black", "burntSienna", "grassGreen", "lushGreen", "orange", "plum", "red", "softPeach", "trueBlue", "white", "yellow"]
MARKERS = ["burntSienna", "chromeOrange", "lemonYellow", "pink", "prussianBlue", "ultramarine", "vermilion", "violet", "yellowGreen"]


def _scatter(rng, n, xr, yr, min_d, sc=None, r_obj=0.03):
    """n canonical points in the box, min_d apart; with `sc`, also clear (by r_obj) of every region already
    reserved in sc.placed (e.g. robot base keep-outs), checked in world coordinates."""
    pts = []
    for _ in range(2000):
        p = np.array([rng.uniform(*xr), rng.uniform(*yr)])
        if sc is not None:
            w = sc.frame.F(p)
            if any(b[0][0] - r_obj < w[0] < b[1][0] + r_obj and b[0][1] - r_obj < w[1] < b[1][1] + r_obj
                   for b in sc.placed):
                continue
        if all(np.linalg.norm(p - q) >= min_d for q in pts):
            pts.append(p)
            if len(pts) == n:
                break
    return pts


def _long_axis_yaw_err(o, ref_deg):
    """Angle (deg, 0..90) between an object's long horizontal axis and the reference yaw."""
    _, half, axes = es.obb_obj(o)
    horiz = sorted(range(3), key=lambda k: abs(axes[2, k]))[:2]
    b = max(horiz, key=lambda k: half[k])
    yaw = math.degrees(math.atan2(axes[1, b], axes[0, b]))
    d = abs((yaw - ref_deg + 90) % 180 - 90)
    return d


class PencilsByCard:
    """H07: lay out the pencils whose colours appear on the card, left to right, along the paper's top edge.
    obj variant: coloured blocks instead of pencils, stacked into a tower on the mat in the card's order."""
    name = "H07_pencils_by_card"
    INSTRUCTION = {
        "dev": "Lay the pencils whose colours are on the card along the top edge of the paper, in the same "
               "left-to-right order as on the card, each pointing away from you.",
        "obj": "Lay the markers whose colours are on the card along the top edge of the paper, in the same "
               "left-to-right order as on the card, each pointing away from you.",
        "task": "Build a tower on the grey mat from the blocks whose colours are on the card: the card's left "
               "colour at the bottom, its right colour on top.",
        "all": "Build a tower on the grey mat from the blocks whose colours are on the card: the card's left "
               "colour at the bottom, its right colour on top."}
    BLOCKS = ["red", "yellow", "trueBlue", "grassGreen", "orange", "plum", "white", "azure", "black"]
    ALL_BLOCKS = ["plum", "amber", "teal", "pink", "yellowGreen", "vermilion", "violet", "chromeOrange", "burntSienna"]
    BLOCK = 0.04

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        if variant in ("task", "all"):
            return self._setup_blocks(sc, rng, all_mode=(variant == "all"))
        kind = "marker" if variant == "obj" else "pencil"
        colors = MARKERS if kind == "marker" else PENCILS
        pick = list(rng.choice(colors, size=7, replace=False))
        self.targets = list(rng.choice(pick, size=4, replace=False))
        self.paper_c = np.array([0.0, 0.10])
        sc.add_box("paper", (0.297, 0.21, 0.002), (self.paper_c[0], self.paper_c[1], 0.001), color=(0.97, 0.97, 0.95))
        sc.add_box("card", (0.10, 0.06, 0.002), (-0.30, 0.25, 0.001), color=(1, 1, 1), collide=False)
        for k, c in enumerate(self.targets):  # the card shows the target colours left to right
            sc.add_box(f"swatch{k}", (0.018, 0.03, 0.001), (-0.336 + 0.024 * k, 0.25, 0.0025),
                       color=COLOR_RGB.get(c, (0.5, 0.5, 0.5)), collide=False)
        self.objs = {}
        for c in pick:
            aid = f"stationery_{kind}_{'alcohol' if kind == 'marker' else 'watercolor'}_{c}_a01"
            # lying roughly left-right; the asset's long axis is its local Y
            self.objs[c] = sc.add_random(c, aid, assets[aid], rng, ((-0.32, 0.32), (-0.34, -0.05)), yaw_range=(70, 110), margin=0.008, tries=400)
        # pencils stand side by side across the top half of the paper, each pointing away from the viewer
        self.slot_x = self.paper_c[0] + np.array([-0.09, -0.03, 0.03, 0.09])
        self.band_y = self.paper_c[1] + 0.05

    def _setup_blocks(self, sc, rng, all_mode=False):
        palette = self.ALL_BLOCKS if all_mode else self.BLOCKS
        pick = list(rng.choice(palette, size=7, replace=False))
        self.targets = list(rng.choice(pick, size=4, replace=False))
        self.paper_c = np.array([0.0, 0.10])
        sc.add_box("mat", (0.20, 0.20, 0.002), (self.paper_c[0], self.paper_c[1], 0.001), color=(0.55, 0.57, 0.6))
        sc.add_box("card", (0.10, 0.06, 0.002), (-0.30, 0.25, 0.001), color=(1, 1, 1), collide=False)
        for k, c in enumerate(self.targets):
            sc.add_box(f"swatch{k}", (0.018, 0.03, 0.001), (-0.336 + 0.024 * k, 0.25, 0.0025),
                       color=COLOR_RGB[c], collide=False)
        pts = _scatter(rng, len(pick), (-0.32, 0.32), (-0.36, -0.08), 0.085, sc=sc)
        if len(pts) < len(pick):
            raise RuntimeError("H07 blocks: could not scatter the blocks")
        self.objs = {}
        b = 0.044 if all_mode else self.BLOCK
        self._blk_h = b
        for c, p in zip(pick, pts):
            self.objs[c] = sc.add_box(f"blk_{c}", (b, b, b), (float(p[0]), float(p[1]), b / 2 + 0.0005),
                                      color=COLOR_RGB[c], dynamic=True, mass=0.035, yaw=float(rng.uniform(-45, 45)))

    def _oracle_blocks(self, sc):
        g = sc.grippers["right"]
        base = sc.frame.F(self.paper_c)
        bh = getattr(self, "_blk_h", self.BLOCK)
        for i, c in enumerate(self.targets):
            o = self.objs[c]
            if es.pick(g, o, open_width=0.07) is None:
                continue
            es.place(g, o, base, support_z=0.002 + bh * i, yaw=sc.frame.Fyaw(0.0), clearance=0.003,
                     speed=0.1, release_width=0.07)

    def _check_blocks(self, sc):
        sub = []
        bh = getattr(self, "_blk_h", self.BLOCK)
        prev_xy = None
        for i, c in enumerate(self.targets):
            ctr = _canon_ctr(sc, self.objs[c])
            level = 0.002 + bh * (i + 0.5)
            if i == 0:
                xy_ok = bool(np.all(np.abs(ctr[:2] - self.paper_c) <= 0.050))
            else:
                xy_ok = bool(np.linalg.norm(ctr[:2] - prev_xy) <= 0.018 and np.all(np.abs(ctr[:2] - self.paper_c) <= 0.060))
            yaw_mod90 = min(_long_axis_yaw_err(self.objs[c], sc.frame.Fyaw(0.0)), _long_axis_yaw_err(self.objs[c], sc.frame.Fyaw(90.0)))
            g_clr = es.gripper_clear(sc, [self.objs[c]])
            sub.append(bool(xy_ok and abs(ctr[2] - level) < 0.010 and g_clr))
            prev_xy = ctr[:2]
        intruders = 0
        for c, o in self.objs.items():
            if c not in self.targets:
                ctr = _canon_ctr(sc, o)
                if np.all(np.abs(ctr[:2] - self.paper_c) < 0.10):
                    intruders += 1
        return _result(sub + [all(sub)], [intruders == 0], intruders=intruders)

    def oracle(self, sc):
        if self.variant in ("task", "all"):
            return self._oracle_blocks(sc)
        g = sc.grippers["right"]
        for i, c in enumerate(self.targets):
            o = self.objs[c]
            _, half, _ = es.obb_obj(o)
            w = 2 * float(np.min(half)) + 0.03  # pencil width + 3 cm
            if es.pick(g, o, prefer="centre", open_width=w) is None:
                continue
            # slots are 6 cm apart: release narrowly so the fingers do not knock the neighbouring pencil. A pinch
            # is symmetric: of the two hand yaws that lay the pencil along the slot, take the one nearer the
            # current hand yaw (turning a held pencil by up to 180 deg can spin it in the fingers)
            hx = es.rotate(g.quat, (1.0, 0, 0))
            hy = math.degrees(math.atan2(hx[1], hx[0]))
            want = min((sc.frame.Fyaw(-90.0), sc.frame.Fyaw(90.0)), key=lambda a: abs(_wrap180(a - hy)))
            es.place(g, o, sc.frame.F((self.slot_x[i], self.band_y)), support_z=0.002, yaw=want,
                     release_width=w)

    def check(self, sc):
        if self.variant in ("task", "all"):
            return self._check_blocks(sc)
        sub = []
        xs = []
        for i, c in enumerate(self.targets):
            o = self.objs[c]
            ctr = _canon_ctr(sc, o)
            omn_p, omx_p = o.aabb()
            in_band = (abs(ctr[0] - self.paper_c[0]) < 0.14) and (self.paper_c[1] - 0.02 < ctr[1] < self.paper_c[1] + 0.13) and (-0.005 <= float(omn_p[2]) <= 0.020) and (float(omx_p[2] - omn_p[2]) <= 0.032)
            par = _long_axis_yaw_err(o, sc.frame.Fyaw(90.0)) <= 16.0
            sub.append(bool(in_band and par and es.gripper_clear(sc, [o])))
            xs.append(ctr[0])
        order = all(xs[i] < xs[i + 1] - 0.005 for i in range(len(xs) - 1))
        intruders = 0
        for c, o in self.objs.items():
            if c in self.targets:
                continue
            ctr = _canon_ctr(sc, o)
            if abs(ctr[0] - self.paper_c[0]) < 0.14 and self.paper_c[1] - 0.02 < ctr[1] < self.paper_c[1] + 0.13:
                intruders += 1
        all_on_table = all(-0.015 <= float(o.aabb()[0][2]) <= 0.055 and sc.table.contains(_ctr(o)[:2], margin=-0.01) for o in self.objs.values())
        return _result(sub + [all(sub) and order], [intruders == 0, all_on_table], order=order, intruders=intruders)


class FoldGlasses:
    """H02: fold both temples and put the glasses into the tray, lenses up.
    obj variant: other glasses, and the larger basket (the longest obj glasses, 17 cm folded, cannot lie flat
    in the mini basket; tilted, they fail the inside test on the wire floor)."""
    name = "H02_fold_glasses"
    DEV = ["misc_eyeGlasses_a01"]
    OBJ = ["misc_eyeGlasses_b01", "accessory_eyeglasses_a01"]
    TRAY = {"dev": ("storage_basket_plastic_mini_a01", (0.27, 0.13)), "obj": ("storage_basket_plastic_a01", (0.28, 0.15))}
    # glasses region (x, y): on arms the temples are pushed from both sides; at y < -0.2 the Franka's hand is
    # too close to its base for the near-side pushes, so the glasses start further back than on the floating hand
    REG = ((-0.15, 0.0), (-0.14, 0.02))    # x <= 0: the temple pushes must not shove the tray
    CASE = "storage_toolbox_carry_hardCase_c01"   # 29 x 36 x 11 cm carry case, lid hinged on its long side
    CASE_LID = "joint_body_01"
    CASE_XY = (0.30, 0.02)   # turned -90 deg: 36 cm along x (0.12..0.48), hinge on the far side (y ~0.165)
    CASE_YAW = -90.0
    MAT = (0.26, 0.20)                     # task (unfold): grey mat left of the basket, the glasses opened there
    MAT_C = np.array([-0.08, -0.04])
    INSTRUCTION = {
        "dev": "Fold both arms of the glasses and put the glasses into the basket.",
        "obj": "Fold both arms of the glasses and put the glasses into the basket.",
        "task": "Take the glasses out of the basket, open both arms and leave them lying on the grey mat.",
    }

    def setup(self, sc, rng, variant, assets):
        is_obj = variant in ("obj", "all")
        is_task = variant in ("task", "all")
        aid = str(rng.choice(self.OBJ if is_obj else self.DEV))
        self.seed_ = int(rng.bit_generator.state["state"]["state"]) % 100000 if os.environ.get("H02_DBG") else 0
        self.variant_ = variant
        self.case = None
        if is_task and os.environ.get("H02_TASK", "unfold") == "case":
            # G-Task: put the folded glasses into a hard case and close its lid (one more step). The case's
            # hinge is on its left (-x) side; the lid starts open, standing up past vertical (resting on its
            # limit side), and is pushed back over with the fingertips.
            cid = self.CASE
            self.case = sc.add("case", cid, assets[cid], xy=self.CASE_XY, yaw=self.CASE_YAW)
            self.lid = next(j for j in self.case.joints if self.CASE_LID in j["name"])
            # the lid stands open 68-76 deg from the far hinge, leaning toward the robot and held by its hinge
            # friction (asset_patches.HOLD); its free edge is the near edge, pushed down to close it
            self.lid_open = -float(rng.uniform(68.0, 76.0))
            self._open_lid(sc, self.lid_open)
            self.lid_sense = es.joint_sense(self.case, self.lid)
            self.tray = self.case
        else:
            tray, txy = self.TRAY["obj" if is_obj else "dev"]
            self.tray = sc.add("tray", tray, assets[tray], xy=txy, yaw=0.0)
        self.unfold = is_task and self.case is None
        if self.unfold:
            # G-Task (reverse): the glasses start folded in the basket; take them out, open both temples and
            # leave them open on the mat
            sc.add_box("mat", (self.MAT[0], self.MAT[1], 0.002), (self.MAT_C[0], self.MAT_C[1], 0.001),
                       color=(0.45, 0.45, 0.48), collide=False)
        if getattr(self, "unfold", False):
            tmn, tmx = self.tray.aabb()
            c = (tmn + tmx) / 2
            self.g = sc.add("glasses", aid, assets[aid], xy=(float(c[0]), float(c[1])), yaw=float(rng.uniform(80, 100)),
                            z=tmn[2] + 0.012)
        else:
            self.g = sc.add_random("glasses", aid, assets[aid], rng, self.REG, yaw_range=(-25, 25))
        self.temples = [j for j in self.g.joints if "Revolute" in j["type"]]
        self.folded = [j["upperLimit"] if abs(j.get("upperLimit", 0)) > abs(j.get("lowerLimit", 0)) else j["lowerLimit"] for j in self.temples]
        # lens front (the side away from the temples), in the frame body's own axes: from the hinges toward the
        # open temples is "back". Read here, with the temples open as authored
        self.frame_body = self.temples[0]["body0"][0]
        hs = [es.joint_frame_world(sc.st, j)[0] for j in self.temples]
        tips = [es.mesh_points_world(sc.st, j["body1"][0]).mean(axis=0) for j in self.temples]
        back = np.mean([t - h for t, h in zip(tips, hs)], axis=0)
        R = np.array(es.world_mat(sc.st, self.frame_body))[:3, :3]
        fl = -back @ np.linalg.inv(R)
        self.front_local = fl / np.linalg.norm(fl)
        if getattr(self, "unfold", False):
            self.temple_sense = {}
            for jd, f in zip(self.temples, self.folded):
                es.set_joint_value(self.g, jd, f * float(rng.uniform(0.92, 1.0)))
                # +1 if a world rotation about the hinge axis (as read) increases the joint value
                self.temple_sense[jd["path"]] = es.joint_sense(self.g, jd)

    def _open_lid(self, sc, value):
        """Before start(): turn the lid to `value` together with the latch bodies hinged on it (set_joint_value
        moves only the lid body; the latches left behind blew the case apart at start)."""
        st = sc.st
        lid_body = self.lid["body1"][0]
        kids = [j["body1"][0] for j in self.case.joints if j["body0"] and j["body0"][0] == lid_body]
        cur = es.asset_patches.joint_value(st, self.lid)
        org, ax = es.joint_frame_world(st, self.lid)
        for sgn in (1.0, -1.0):
            delta = sgn * (value - cur)
            from pxr import Gf, UsdGeom
            for b in [lid_body] + kids:
                prim = es.asset_patches.make_editable(st, b)
                m = es.world_mat(st, str(prim.GetPath()))
                r = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*ax), delta))
                new = m * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(-org))) * r * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*org))
                parent = es.world_mat(st, str(prim.GetParent().GetPath()))
                UsdGeom.Xformable(prim).MakeMatrixXform().Set(new * parent.GetInverse())
            sc.app.update()
            got = es.asset_patches.joint_value(st, self.lid)
            if abs(got - value) < 1.0:
                return got
            # wrong rotation sense: undo and try the other one
            for b in [lid_body] + kids:
                prim = st.GetPrimAtPath(b)
                m = es.world_mat(st, str(prim.GetPath()))
                r = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*ax), -delta))
                new = m * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(-org))) * r * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*org))
                parent = es.world_mat(st, str(prim.GetParent().GetPath()))
                UsdGeom.Xformable(prim).MakeMatrixXform().Set(new * parent.GetInverse())
            sc.app.update()
        return es.asset_patches.joint_value(st, self.lid)

    def _dbg(self, sc, tag):
        if not os.environ.get("H02_DBG"):
            return
        st = sc.st
        mn, mx = self.g.aabb()
        c, half, axes = es.obb_obj(self.g)
        jv = [round(es.asset_patches.joint_value(st, j), 1) for j in self.temples]
        tmn, tmx = self.tray.aabb()
        print(f"   H02DBG {tag}: glasses aabb {np.round(mn,3)}..{np.round(mx,3)} obb half {np.round(half,3)} joints {jv} "
              f"tray {np.round(tmn,3)}..{np.round(tmx,3)}", flush=True)
        d = os.environ["H02_DBG"]
        cc = (mn + mx) / 2
        _snap(sc, f"{d}/s{getattr(self, 'seed_', 0)}_{es.Scene.ROBOT}_{tag}.png", cc + np.array([0.18, -0.22, 0.16]), cc)

    def _tip_back(self, sc, g):
        """Glasses standing on the frame's bottom rim (temples folded behind): push the top rim from the lens
        side toward the temples so they fall back onto the folded temples, lenses up."""
        R = np.array(es.world_mat(sc.st, self.frame_body))[:3, :3]
        f = self.front_local @ R
        if f[2] < -0.5:                       # already lying lenses down: a push from above cannot turn them over
            return
        fxy = np.array([f[0], f[1]]); fxy /= max(np.linalg.norm(fxy), 1e-6)
        mn, mx = self.g.aabb()
        c = (mn + mx) / 2
        zt = float(mx[2])
        start = np.array([c[0] + fxy[0] * 0.05, c[1] + fxy[1] * 0.05, zt - 0.010])
        yaw = math.degrees(math.atan2(-fxy[0], fxy[1]))     # fingers across the push direction: a flat paddle
        g.close()
        g.move(np.array([start[0], start[1], zt + 0.06]), es.yaw_quat(yaw))
        g.move(start, es.yaw_quat(yaw), speed=0.08)
        g.move(start - np.array([fxy[0], fxy[1], 0.0]) * 0.09, es.yaw_quat(yaw), speed=0.05)
        g.move(g.tip() + np.array([0, 0, 0.08]))
        sc.step(120)
        # lying on their back the temples swing in a vertical plane, propping the frame up on their tips: a press
        # down on the bridge folds them flat under the frame
        if self._lens_z(sc) > 0.5:
            mn, mx = self.g.aabb()
            c, lng, sht, dist = self._frame(sc)
            yaw = math.degrees(math.atan2(-lng[0], lng[1]))     # fingers along the bridge
            top = float(mx[2])
            g.move(np.array([c[0], c[1], top + 0.05]), es.yaw_quat(yaw))
            g.move(np.array([c[0], c[1], max(0.012, top - 0.025)]), es.yaw_quat(yaw), speed=0.03)
            sc.step(60)
            g.move(np.array([c[0], c[1], top + 0.08]), es.yaw_quat(yaw), speed=0.08)
            sc.step(60)
        if os.environ.get("EVOTABLE_VERBOSE"):
            print(f"   H02 tipped back: lens z {self._lens_z(sc):+.2f} temples {[round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.temples]}", flush=True)

    def _lens_z(self, sc):
        """z component of the lens front (unit): +1 lenses facing straight up, -1 lenses down on the floor."""
        R = np.array(es.world_mat(sc.st, self.frame_body))[:3, :3]
        return float((self.front_local @ R)[2])

    def _frame(self, sc):
        """(centre xy, long-axis unit xy, short-axis unit xy, hinge distance) of the frame. The long axis runs
        through the two temple hinges; the folded temples lie across the frame at an angle, so the whole-object
        PCA / box is off by up to 45 deg. The centre across the frame is the middle of the object's mesh
        points along the short axis (5-95 percentile)."""
        hs = [es.joint_frame_world(sc.st, jd)[0][:2] for jd in self.temples[:2]]
        lng = hs[1] - hs[0]
        dist = float(np.linalg.norm(lng))
        lng = lng / max(dist, 1e-6)
        sht = np.array([-lng[1], lng[0]])
        pts = es.mesh_points_world(sc.st, self.g.root)[:, :2]
        mid = (hs[0] + hs[1]) / 2
        v = (pts - mid) @ sht
        lo, hi = np.percentile(v, 5), np.percentile(v, 95)
        return mid + sht * (lo + hi) / 2, lng, sht, dist

    def _frame_grasps(self, sc):
        """Top-down pinches across the frame's short side (the lens height): bridge, then both lens centres."""
        c, lng, sht, dist = self._frame(sc)
        mn, mx = self.g.aabb()
        z = mn[2] + 0.005
        yaw = math.degrees(math.atan2(-sht[0], sht[1]))     # fingers close along the frame's short side
        return [(name, np.array([*(c + lng * dist * f), z]), yaw)
                for name, f in (("bridge", 0.0), ("lensA", 0.25), ("lensB", -0.25))]

    def _oracle_unfold(self, sc):
        """Lift the folded glasses out of the basket by the bridge, set them on the mat lenses down... (flat),
        then push each temple open with the fingertips."""
        g = sc.grippers["right"]
        self._dbg(sc, "0start")
        if es.pick(g, self.g, options=self._frame_grasps(sc), tries=8, lift=0.16) is None:
            return
        _, lng, _, _ = self._frame(sc)
        y_g = math.degrees(math.atan2(lng[1], lng[0]))
        gy = math.degrees(2 * math.atan2(g.quat.GetImaginary()[2], g.quat.GetReal()))
        # frame long axis along x on the mat: the temples then open toward +y (away from the robot)
        es.place(g, self.g, tuple(self.MAT_C), support_z=0.002, yaw=gy + ((0.0 - y_g + 90) % 180 - 90),
                 release_width=0.07, recenter=2)
        self._dbg(sc, "1onmat")
        for rnd in range(2):
            for jd in self.temples:
                if abs(es.asset_patches.joint_value(sc.st, jd)) > 10.0:
                    self._open_temple(sc, g, jd)
        g.open(30)
        g.move(g.tip() + np.array([0, 0, 0.1]))
        self._dbg(sc, "2open")

    def _open_temple(self, sc, g, jd, step=12.0, max_steps=14):
        """Swing one temple open (joint -> 0) by pushing its tip from the outside, fingertips closed and down
        beside the tip at table level: each step re-reads the hinge and the tip, comes down just outside the
        tip and sweeps a small arc about the hinge axis; stops when the glasses' centre has moved > 2 cm."""
        st = sc.st
        body = jd["body1"][0]
        c0 = _ctr(self.g)[:2].copy()
        g.close(40)
        for _ in range(max_steps):
            v = es.asset_patches.joint_value(st, jd)
            if abs(v) <= 8.0:
                break
            if np.linalg.norm(_ctr(self.g)[:2] - c0) > 0.02:
                print("   H02 unfold: glasses moved > 2 cm, stop", flush=True)
                break
            org, ax = es.joint_frame_world(st, jd)
            pts = es.mesh_points_world(st, body)
            rel = pts[:, :2] - org[:2]
            tip = pts[np.argmax(np.linalg.norm(rel, axis=1))]
            r = tip[:2] - org[:2]
            rn = np.linalg.norm(r)
            if rn < 0.03:
                break
            # rotation sense (about world z) that drives the joint toward 0, from the hinge axis and joint sense
            sgn_z = float(np.sign(ax[2])) or 1.0
            want = -np.sign(v)                     # joint must change by -v
            dz = want * self.temple_sense.get(jd["path"], 1.0) * sgn_z
            seg = min(step, abs(v))
            t = np.array([-r[1], r[0]]) / rn * dz  # tangent of the tip's arc in the opening direction
            start = np.array([tip[0] - t[0] * 0.012, tip[1] - t[1] * 0.012, 0.006])
            q = es.yaw_quat(math.degrees(math.atan2(t[1], t[0])))
            g.move(np.array([start[0], start[1], 0.08]), q)
            g.move(start, q, speed=0.06)
            n = 3
            for k in range(1, n + 1):
                a = math.radians(dz * seg * k / n)
                ca, sa = math.cos(a), math.sin(a)
                p = org[:2] + np.array([ca * (start[0] - org[0]) - sa * (start[1] - org[1]),
                                        sa * (start[0] - org[0]) + ca * (start[1] - org[1])])
                g.move(np.array([p[0], p[1], 0.006]), q, speed=0.04)
            g.move(g.tip() + np.array([0, 0, 0.06]), q)
            v2 = es.asset_patches.joint_value(st, jd)
            print(f"   H02 unfold {jd['name'][-16:]} {v:.1f} -> {v2:.1f}", flush=True)
            if abs(v2) > abs(v) + 2.0:      # pushed the wrong way (sense guess wrong): flip
                self.temple_sense[jd["path"]] = -self.temple_sense.get(jd["path"], 1.0)

    def oracle(self, sc):
        if getattr(self, "unfold", False):
            return self._oracle_unfold(sc)
        g = sc.grippers["right"]
        self._dbg(sc, "0start")
        # folding the second temple can swing the first one open again (it lies across it): re-push in a 2nd pass.
        # Pushed fully home, the last temple presses on the frame and tips the standing glasses forward onto their
        # lenses (every run, ROBOTS_WIP.md): each temple stops H02_FOLD_SHORT deg short of its stop (the check
        # allows 15), the glasses stay standing on the frame's bottom rim, and are then tipped back lenses-up.
        short = float(os.environ.get("H02_FOLD_SHORT", 0.0))
        for rnd in range(2):
            for jd, tgt in zip(self.temples, self.folded):
                aim = tgt - math.copysign(short, tgt)
                if abs(es.asset_patches.joint_value(sc.st, jd) - aim) > 6.0 and abs(es.asset_patches.joint_value(sc.st, jd) - tgt) > short + 3.0:
                    # near the fold the push points at the lenses and shoves the standing glasses over forward:
                    # stop well short, tip them back, and let a press on the bridge fold the temples the rest
                    es.push_link(g, self.g, jd, aim, tol=4.0)
                if os.environ.get("EVOTABLE_VERBOSE"):
                    print(f"   H02 fold {jd['name'][-12:]} -> {es.asset_patches.joint_value(sc.st, jd):.1f} lens z {self._lens_z(sc):+.2f}", flush=True)
        g.open(30)
        g.move(g.tip() + np.array([0, 0, 0.1]))
        if os.environ.get("H02_TIP_BACK", "0") == "1" and self._lens_z(sc) < 0.5:
            self._tip_back(sc, g)
        self._dbg(sc, "1folded")
        if os.environ.get("EVOTABLE_VERBOSE"):
            print(f"   H02 lens z after folding {self._lens_z(sc):+.2f}", flush=True)
        _, lng, _, _ = self._frame(sc)
        y_g = math.degrees(math.atan2(lng[1], lng[0]))
        if es.pick(g, self.g, options=self._frame_grasps(sc), tries=8) is None:
            return
        self._dbg(sc, "2picked")
        if not all(abs(es.asset_patches.joint_value(sc.st, jd) - t) <= 12 for jd, t in zip(self.temples, self.folded)):
            # the lift swung a temple open (it hangs free from a hinge outside the pinch): set the glasses back
            # down where they were, fold again, pick again
            mn, mx = self.g.aabb()
            es.place(g, self.g, ((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2), support_z=0.0)
            for jd, tgt in zip(self.temples, self.folded):
                if abs(es.asset_patches.joint_value(sc.st, jd) - tgt) > 8.0:
                    es.push_link(g, self.g, jd, tgt, tol=5.0)
            g.open(30)
            g.move(g.tip() + np.array([0, 0, 0.1]))
            _, lng, _, _ = self._frame(sc)
            y_g = math.degrees(math.atan2(lng[1], lng[0]))
            if es.pick(g, self.g, options=self._frame_grasps(sc), tries=8) is None:
                return
            self._dbg(sc, "2repicked")
        # line the frame's long axis up with the tray's long axis before lowering the glasses in
        if self.case is not None:
            bmn, bmx = es.aabb(sc.st.GetPrimAtPath(self.lid["body0"][0]))      # the case's bottom half
            c_t = (bmn[:2] + bmx[:2]) / 2
            c_t[1] -= 0.02                                                    # stay clear of the raised lid
            y_t = 0.0                                                         # its long side runs along x
            pts = es.mesh_points_world(sc.st, self.lid["body0"][0])
            near = pts[np.linalg.norm(pts[:, :2] - c_t, axis=1) < 0.05]
            floor = float(near[:, 2].max()) if len(near) else bmn[2]
            tmn = np.array([bmn[0], bmn[1], floor - 0.04 + 0.015])         # set down 1.5 cm above the insert
        else:
            y_t, c_t = _pca_yaw(sc, self.tray)
            tmn, tmx = self.tray.aabb()
        gy = math.degrees(2 * math.atan2(g.quat.GetImaginary()[2], g.quat.GetReal()))
        # the tray is a wire basket: fingers opened to full width inside it hook its bars and lift the basket
        # on the way out, so let go 4 cm above the floor with the fingers opened only a little
        # obj glasses' temples swing freely: dropped from 4 cm into the large basket, a temple flops open
        # (seen on 2 of 6 fresh seeds), so there the glasses go down to 1.5 cm
        drop = 0.04 if self.variant_ != "obj" else 0.015
        es.place(g, self.g, (c_t[0], c_t[1]), support_z=tmn[2] + drop, yaw=gy + ((y_t - y_g + 90) % 180 - 90),
                 release_width=0.07, recenter=2)
        self._dbg(sc, "3placed")
        if self.case is not None:
            g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], 0.40)]))
            es.arc_push(g, self.case, self.lid, 0.0, self.lid_sense, tol=4.0, max_iter=4, label="case lid ")
            self._dbg(sc, "4closed")

    def check(self, sc):
        st = sc.st
        folded = [abs(es.asset_patches.joint_value(st, j) - t) <= 15 for j, t in zip(self.temples, self.folded)]
        if getattr(self, "unfold", False):
            # task: both temples open (within 15 deg of their open limit, 0) and the glasses lying on the mat
            # (centre over the mat, 1 cm inset; resting on it)
            opened = [abs(es.asset_patches.joint_value(st, j)) <= 15 for j in self.temples]
            gmn, gmx = self.g.aabb()
            gc = (gmn + gmx) / 2
            on_mat = bool(np.all(np.abs(gc[:2] - self.MAT_C) <= np.array(self.MAT) / 2 - 0.01) and gmn[2] < 0.03)
            return _result(opened + [on_mat], temples=[round(es.asset_patches.joint_value(st, j), 1) for j in self.temples])
        if getattr(self, "case", None) is not None:
            # task: glasses folded, inside the case's bottom half (centre over it, below the closed lid's top),
            # lid closed to within 10 deg
            bmn, bmx = es.aabb(st.GetPrimAtPath(self.lid["body0"][0]))
            gmn, gmx = self.g.aabb()
            gc = (gmn + gmx) / 2
            lid = es.asset_patches.joint_value(st, self.lid)
            inside = bool(bmn[0] + 0.01 < gc[0] < bmx[0] - 0.01 and bmn[1] + 0.01 < gc[1] < bmx[1] - 0.01
                          and gmn[2] > bmn[2] - 0.005 and gmx[2] < bmx[2] + 0.06)
            return _result(folded + [inside, abs(lid) <= 10.0], lid=round(lid, 1))
        gmn, gmx = self.g.aabb()
        tmn, tmx = self.tray.aabb()
        gc = (gmn + gmx) / 2
        inside = bool(tmn[0] < gc[0] < tmx[0] and tmn[1] < gc[1] < tmx[1] and gmn[2] > tmn[2] - 0.005 and gmx[2] < tmx[2] + 0.05)
        lz = self._lens_z(sc)
        if os.environ.get("H02_LENS_CHECK", "0") == "1":   # lenses facing up (within 60 deg), as glasses are put away
            return _result(folded + [inside, lz > 0.5], lens_z=round(lz, 2))
        return _result(folded + [inside], lens_z=round(lz, 2))


TASKS = {t.name: t for t in (PencilsByCard, FoldGlasses)}


# ---------------------------------------------------------------- shared helpers
def _pca_yaw(sc, o):
    """Yaw (deg) of the long horizontal axis of an object's mesh vertices (whole object)."""
    pts = es.mesh_points_world(sc.st, o.root)
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    w, v = np.linalg.eigh(xy.T @ xy)
    return math.degrees(math.atan2(v[1, 1], v[0, 1])), pts[:, :2].mean(axis=0)


def _result(active, passive=(), **extra):
    """Score protocol: Score is computed from ACTIVE subgoals only (things the agent must achieve).
    PASSIVE constraints (things that hold if the agent does nothing: the stack still stands, the book was
    not moved) gate success and halve the score when violated, but never earn points on their own."""
    active = [bool(a) for a in active]
    passive = [bool(p) for p in passive]
    ok = bool(active) and all(active) and all(passive)
    frac = sum(active) / len(active) if active else 0.0
    score = 100.0 if ok else 80.0 * frac * (1.0 if all(passive) else 0.5)
    return {"success": ok, "score": score, "subgoals": active, "constraints": passive, **extra}


def _inside(o, box, shrink=0.005, top_margin=0.03):
    mn, mx = o.aabb()
    c = (mn + mx) / 2
    bmn, bmx = box
    return bool(bmn[0] + shrink < c[0] < bmx[0] - shrink and bmn[1] + shrink < c[1] < bmx[1] - shrink
                and mn[2] > bmn[2] - 0.01 and c[2] < bmx[2] + top_margin)


COLOR_RGB = {  # swatch colours for the card (approximate pigment colours of the assets)
    "azure": (0.25, 0.60, 0.95), "black": (0.05, 0.05, 0.05), "burntSienna": (0.55, 0.25, 0.12),
    "grassGreen": (0.30, 0.65, 0.20), "lushGreen": (0.10, 0.45, 0.20), "orange": (1.0, 0.50, 0.05),
    "plum": (0.45, 0.15, 0.40), "red": (0.85, 0.08, 0.08), "softPeach": (1.0, 0.80, 0.65),
    "trueBlue": (0.08, 0.20, 0.75), "white": (0.97, 0.97, 0.97), "yellow": (1.0, 0.90, 0.10),
    "chromeOrange": (1.0, 0.55, 0.0), "lemonYellow": (1.0, 0.95, 0.30), "pink": (1.0, 0.55, 0.70),
    "prussianBlue": (0.05, 0.15, 0.35), "ultramarine": (0.20, 0.20, 0.85), "vermilion": (0.90, 0.25, 0.10),
    "violet": (0.50, 0.25, 0.75), "yellowGreen": (0.65, 0.85, 0.20),
    "amber": (0.95, 0.72, 0.12), "teal": (0.10, 0.65, 0.65)}


def _canon_aabb(sc, o):
    """Axis-aligned box of an object in the task's canonical layout frame (from its oriented box corners)."""
    c, half, axes = es.obb_obj(o)
    corners = np.array([c + axes @ (half * np.array(sgn)) for sgn in
                        [(a, b, d) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]])
    xy = sc.frame.Finv(corners[:, :2])
    return (np.array([*xy.min(0), corners[:, 2].min()]), np.array([*xy.max(0), corners[:, 2].max()]))


def _canon_ctr(sc, o):
    c = _ctr(o)
    return np.array([*sc.frame.Finv(c[:2]), c[2]])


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


def _inside_obb_xy(sc, pt, body_path, shrink=0.005):
    """Horizontal containment of world point pt inside the oriented box of rigid body body_path (rotation-safe)."""
    bc, bh, bax = es.obb(sc.st.GetPrimAtPath(body_path))
    loc = bax.T @ (np.asarray(pt, dtype=float) - bc)
    up = int(np.argmax(np.abs(bax[2])))
    return bool(all(abs(float(loc[k])) <= float(bh[k]) - shrink for k in range(3) if k != up))


def _inside_body(sc, o, body_path, shrink=0.005, top_margin=0.03, up_local=None, min_cos=0.88):
    """Centre of o inside the oriented box of a rigid body (e.g. a drawer), any yaw; rejects 90/180-deg flips when up_local is passed."""
    from pxr import Usd  # noqa: F401
    bc, bh, bax = es.obb(sc.st.GetPrimAtPath(body_path))
    mn, mx = o.aabb()
    c = (mn + mx) / 2
    loc = bax.T @ (c - bc)
    if up_local is not None:
        up = int(np.argmax(np.abs(up_local)))
        upright = float((bax @ up_local)[2]) >= min_cos
    else:
        up = int(np.argmax(np.abs(bax[2])))
        upright = float(abs(bax[2, up])) >= min_cos
    sgn_up = 1.0 if float(bax[2, up]) >= 0.0 else -1.0
    loc_up = sgn_up * float(loc[up])
    ok = all(abs(loc[k]) < bh[k] - shrink for k in range(3) if k != up)
    ok_up = (-bh[up] - 0.010 <= loc_up <= bh[up] + top_margin)
    return bool(upright and ok and ok_up and float(mn[2]) < float(bc[2] + bh[up] + top_margin))


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _ctr(o):
    mn, mx = o.aabb()
    return (mn + mx) / 2


def _revolutes(o):
    return [j for j in o.joints if "Revolute" in j["type"] and abs(j.get("upperLimit", 0) - j.get("lowerLimit", 0)) > 1]


def _far_limit(jd):
    lo, hi = jd.get("lowerLimit", 0.0), jd.get("upperLimit", 0.0)
    return hi if abs(hi) > abs(lo) else lo


# ---------------------------------------------------------------- carton flaps
# ArtVIP carton flaps: limits run from 0 (closed, flat over the opening) to about +-120 (folded down outside).
def carton_open(sc, box, flaps, rng, lo=0.62, hi=0.80):
    """Before start(): stand every flap open (75-96 degrees from closed) and work out the closing order:
    flaps that sit lower when closed (inner flaps) must be closed first."""
    zs, ctrs = [], []
    for j in flaps:
        es.set_joint_value(box, j, 0.0)
        mn, mx = es.aabb(sc.st.GetPrimAtPath(j["body1"][0]))
        zs.append(float(mx[2]))
        ctrs.append((mn + mx) / 2)
        want = _far_limit(j) * rng.uniform(lo, hi)
        got = es.set_joint_value(box, j, want)
        print(f"   flap {j['name'][-8:]} closed-z {zs[-1]:.3f} open want {want:.1f} got {got:.1f}", flush=True)
    order = sorted(range(len(flaps)), key=lambda i: zs[i])
    box.rim_z = float(min(zs))   # top of the walls (closed inner flaps): items are dropped in from just above
    box.flap_closed_ctr = ctrs   # world centres of the flaps when closed (which wall each flap is on)
    print("   carton flaps closed-top z", [round(z, 4) for z in zs], "order", [flaps[i]["name"][-6:] for i in order], flush=True)
    return order


def _flap_edge_xy(sc, flap):
    mn, mx = es.aabb(sc.st.GetPrimAtPath(flap["body1"][0]))
    return ((mn + mx) / 2)[:2]


def _arm_for(sc, arms, xy):
    """The arm (of {name: gripper}) whose base is nearest to the world point xy."""
    import reach as _reach
    mounts = _reach.MOUNTS.get(es.Scene.ROBOT, {})
    best, bd = None, 1e9
    for name, gg in arms.items():
        base = np.array(mounts.get(name, (0.0, -0.5)))
        d = float(np.linalg.norm(np.asarray(xy) - base))
        if d < bd:
            best, bd = name, d
    return best


def _hold_carton(sc, arm, box, flaps):
    """Press the carton down with the closed fingertips on the top edge of its wall nearest this arm's base,
    so the other arm's flap pushes cannot shove it across the table (D1: one hand holds the carton)."""
    import reach as _reach
    base = np.array(_reach.MOUNTS.get(es.Scene.ROBOT, {}).get(arm.name if hasattr(arm, "name") else "left", (0, -0.5)))
    ctrs = getattr(box, "flap_closed_ctr", None)
    if not ctrs:
        return None
    bc = np.mean(ctrs, axis=0)
    rim = float(getattr(box, "rim_z", bc[2]))
    # wall-top points between the carton centre and each flap's closed centre: the nearest to this arm's base
    pts = [bc + (np.asarray(c) - bc) * 1.8 for c in ctrs]
    p = min(pts, key=lambda q: np.linalg.norm(q[:2] - base))
    p = np.array([p[0], p[1], rim - float(os.environ.get("D1_HOLD_DEPTH", 0.012))])
    try:
        arm.close(40)
        arm.move(p + np.array([0, 0, 0.08]))
        arm.move(p, speed=0.04)
        print(f"   hold carton with {getattr(arm, 'name', '?')} at {np.round(p, 3)}", flush=True)
        return p
    except Exception as e:  # noqa: BLE001
        print(f"   hold carton failed: {str(e)[:90]}", flush=True)
        return None


def carton_close(sc, g, box, flaps, order, arms=None, passes=None):
    """Close the flaps in order (inner flaps first). arms: {name: gripper} of a dual robot; each flap is then
    pushed by the arm whose base is nearest the flap's free edge, the other arm parked out of the way.
    A real arm's hand brushes the flaps already closed and can lift them open again, so up to `passes`
    rounds re-close every flap still more than 15 degrees open (closed: <= 20), in the same order."""
    passes = int(os.environ.get("CARTON_PASSES", 3)) if passes is None else passes
    last = None
    todo = list(order)
    for rnd in range(passes):
        if rnd:
            todo = [i for i in order if abs(es.asset_patches.joint_value(sc.st, flaps[i])) > 15.0]
            if not todo:
                break
            print(f"   carton re-close pass {rnd}: {[flaps[i]['name'][-8:] for i in todo]}", flush=True)
        for i in todo:
            gg = g
            if arms and len(arms) > 1:
                name = _arm_for(sc, arms, _flap_edge_xy(sc, flaps[i]))
                if rnd == passes - 1 and rnd > 0:   # last pass: the other arm tries the flaps still open
                    name = [n for n in arms if n != name][0]
                gg = arms[name]
                if last != name:
                    other = [n for n in arms if n != name][0]
                    if last is not None:
                        try:   # the pushing arm swaps: lift the old hand straight up before it holds
                            arms[last].move(arms[last].tip() + np.array([0, 0, 0.10]))
                        except Exception:  # noqa: BLE001
                            pass
                    if os.environ.get("D1_HOLD", "1") == "1":
                        _hold_carton(sc, arms[other], box, flaps)
                    else:
                        try:
                            arms[other].park()
                        except Exception as e:  # noqa: BLE001
                            print(f"   park {other} failed: {e}", flush=True)
                last = name
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   box before {flaps[i]['name'][-8:]}: ctr {np.round(_ctr(box), 3)}", flush=True)
            try:
                es.push_link(gg, box, flaps[i], 0.0, tol=8.0, edge=1.4)
            except Exception as e:  # noqa: BLE001  (a flap knocked far out of reach: try the others, re-close pass)
                print(f"   push {flaps[i]['name'][-8:]} failed: {str(e)[:90]}", flush=True)
                try:
                    gg.move(gg.tip() + np.array([0, 0, 0.08]))
                except Exception:  # noqa: BLE001
                    pass
            if os.environ.get("EVOTABLE_VERBOSE"):
                print("   flaps after", flaps[i]["name"][-8:], [round(es.asset_patches.joint_value(sc.st, j), 1) for j in flaps], flush=True)
            if os.environ.get("FLAP_SNAP"):
                c = _ctr(box)
                tag = f"{os.environ['FLAP_SNAP']}_{sc.t}_{flaps[i]['name'][-6:]}"
                _snap(sc, tag + "_side.png", c + np.array([0.45, -0.45, 0.35]), c)
                _snap(sc, tag + "_top.png", c + np.array([0.0, -0.05, 0.7]), c)


def carton_closed(sc, flaps, tol=15.0):
    return [abs(es.asset_patches.joint_value(sc.st, j)) <= tol for j in flaps]


# ---------------------------------------------------------------- H03
H03_DEBUG = bool(os.environ.get("H03_DEBUG"))  # H03 knobs below: defaults are the tested settings
H03_ZFRAC = float(os.environ.get("H03_ZFRAC", 0.6))
H03_YAW_OFF = float(os.environ.get("H03_YAW_OFF", 0.0))
H03_MODE = os.environ.get("H03_MODE", "rim")
H03_OVER = float(os.environ.get("H03_OVER", 0.008))   # finger front face this far past the rim end
H03_ZBELOW = float(os.environ.get("H03_ZBELOW", 0.006))  # fingertip this far below the rim's lowest point
H03_STEPS = int(os.environ.get("H03_STEPS", 24))
H03_INYAW = float(os.environ.get("H03_INYAW", 0.0))
H03_FOLD_STEPS = int(os.environ.get("H03_FOLD_STEPS", 20))
H03_TASK_HOLD = float(os.environ.get("H03_TASK_HOLD", 0.03))
H03_RECENTRE = bool(int(os.environ.get("H03_RECENTRE", 1)))
H03_RECENTRE_MAX = float(os.environ.get("H03_RECENTRE_MAX", 0.10))
H03_PIN = bool(int(os.environ.get("H03_PIN", 1)))
H03_TRIES = int(os.environ.get("H03_TRIES", 9))
H03_FLOP = tuple(float(x) for x in os.environ.get("H03_FLOP", "15,30").split(","))
H03_HOOK_DEG = float(os.environ.get("H03_HOOK_DEG", 999.0))   # hook lift tried, no effect (0 deg in 6 tries): off
H03_HOOK_OUT = float(os.environ.get("H03_HOOK_OUT", -0.015))   # along the wall from the rim edge (- = below the rim)
H03_HOOK_UNDER = float(os.environ.get("H03_HOOK_UNDER", 0.016))  # off the wall's underside (finger half-depth + gap)
H03_FOLD_SENSE = float(os.environ.get("H03_FOLD_SENSE", 1.0))
H03_FOLD_AX = float(os.environ.get("H03_FOLD_AX", 0.5))   # push point along the wall, off its middle
H03_FOLD_ORDER = os.environ.get("H03_FOLD_ORDER", "wall_01,wall_03,wall_02,wall_04").split(",")
H03_CARRY = float(os.environ.get("H03_CARRY", 0.08))
H03_LAT = float(os.environ.get("H03_LAT", 0.040))     # food slots: across the basket
H03_ALONG = float(os.environ.get("H03_ALONG", 0.055))  # and along it
H03_EQUATOR = bool(int(os.environ.get("H03_EQUATOR", 1)))
H03_PADC = float(os.environ.get("H03_PADC", 0.012))   # fingertip below the pad centre  # carry speed (was 0.15: the Franka lost apples on the way)
H03_AXOFF = float(os.environ.get("H03_AXOFF", 0.6))  # push point along the wall: off its middle (handle cut-out)
H03_RIM = float(os.environ.get("H03_RIM", 0.9))      # rim band: points beyond this fraction of the wall radius
H03_RIN = float(os.environ.get("H03_RIN", 0.012))    # contact this far below the rim edge
H03_DELTA = float(os.environ.get("H03_DELTA", 0.016))  # beyond the face: 1.1 cm finger half-depth + 5 mm gap  # fingertip centre off the wall face (2 cm deep fingers)
H03_END = float(os.environ.get("H03_END", 3.0))     # sweep to this many degrees past upright


class UnfoldBasket:
    """H03: stand the flopped basket walls back up, then put the food into it.
    task variant (G-Task, reverse operation): the basket starts upright and empty; fold all four walls down flat."""
    name = "H03_unfold_basket"
    INSTRUCTION = {
        "dev": "Stand all four walls of the folding basket upright, then put the three pieces of food on the table into it.",
        "obj": "Stand all four walls of the folding basket upright, then put the three pieces of food on the table into it.",
        "task": "Fold all four walls of the basket down flat, and leave the basket on the table.",
        "all": "Fold all four walls of the basket down flat, and leave the basket on the table."}
    FLAT_TOL = 15.0
    # foods both arms (Franka, UR5e + Robotiq) pick and place reliably; dev and obj sets disjoint
    FOOD = {"dev": os.environ.get("H03_DEV_FOOD", "food_produce_apple_c01,sausage_2H8HNDTZ0M,bread_DS9TX9P1K4").split(","),
            "obj": os.environ.get("H03_OBJ_FOOD2", "muffin_5NMRT24M78,food_banana_a01,food_produce_apple_b01").split(",")}
    # obj was muffin, doughnut, bread roll: the flat doughnut and the bread roll cannot be pinched by the UR5e's
    # Robotiq (every grasp option fails); banana and lemon are picked by both arms

    def setup(self, sc, rng, variant, assets):
        b = "storage_basket_plastic_a01"
        bxy = tuple(float(x) for x in os.environ.get("H03_BXY", "0.02,0.07").split(","))  # clear of front food slots even when walls flop
        self.basket = sc.add("basket", b, assets[b], xy=bxy, yaw=float(rng.uniform(-15, 15)))
        self.walls = _revolutes(self.basket)
        if self.walls:
            self._base_up0 = _record_up_local_prim(sc.st, self.walls[0]["body0"][0])
        self.variant = variant
        if variant in ("task", "all"):
            # upright and empty; nothing else on the table
            self.food = []
            self.b_xy0 = None
            return
        self._pin_floor(sc)
        lo, hi = H03_FLOP
        for j in self.walls:
            # walls flopped by 15-30 deg (was 22-40: a short wall leaning in past ~45 deg could not be raised by a
            # push at its rim). Still far outside the 10 deg "upright" tolerance, so noop scores 0.
            want = math.copysign(rng.uniform(lo, hi), _far_limit(j))
            got = es.set_joint_value(self.basket, j, want)
            print(f"   set {j['name']} want {want:.1f} got {got:.1f}", flush=True)
        self.food = []
        foods = self.FOOD["obj" if variant == "obj" else "dev"]
        if variant == "obj" and os.environ.get("H03_OBJ_FOOD"):
            foods = os.environ["H03_OBJ_FOOD"].split(",")
        slots = [(-0.25, -0.14), (0.0, -0.21), (0.25, -0.14)]
        perm = rng.permutation(len(slots))
        for k, aid in enumerate(foods):
            sx, sy = slots[perm[k % len(slots)]]
            self.food.append(sc.add(
                f"food{k}", aid, assets[aid],
                xy=(sx + float(rng.uniform(-0.012, 0.012)), sy + float(rng.uniform(-0.012, 0.012))),
                yaw=float(rng.uniform(-20, 20)),
            ))

    def _lift_wall(self, sc, g, j):
        """Raise one flopped wall by its top rim. The crate walls are slotted: a fingertip pushing at mid-height
        can pass through a slot without touching anything, so the fingertip goes just outside the solid rim, on
        the side the wall leans to (clear of the wall from above), and sweeps on a circle about the hinge to a
        few degrees past upright (the hinge stops at upright). The push is then mostly a lift, not a shove of
        the light basket."""
        st = sc.st
        o_pt, ax = es.joint_frame_world(st, j)
        wp = es.mesh_points_world(st, j["body1"][0])
        rel = wp - o_pt
        relp = rel - np.outer(rel @ ax, ax)
        rad = np.linalg.norm(relp, axis=1)
        band = rel[rad > H03_RIM * rad.max()]
        rc = band.mean(axis=0)
        mid = o_pt + (rc @ ax) * ax
        u = rc - (rc @ ax) * ax
        R = float(np.linalg.norm(u))
        u /= R + 1e-9
        zz = np.array([0.0, 0.0, 1.0])
        zz = zz - (zz @ ax) * ax
        zz /= np.linalg.norm(zz)
        d = u - (u @ zz) * zz
        if np.linalg.norm(d) < 1e-3:
            return
        d /= np.linalg.norm(d)
        th0 = math.degrees(math.atan2(u @ d, u @ zz))
        t0 = math.radians(th0)
        n0 = math.cos(t0) * d - math.sin(t0) * zz
        thick = float(np.max(rel @ n0))          # lean-side face (rim lip included) off the hinge line
        delta = thick + H03_DELTA                # fingertip centre: finger half-depth + gap beyond that face
        # how far below the rim edge: the finger column must clear the wall when coming straight down
        r_in = float(np.clip(0.7 * H03_DELTA / max(math.tan(abs(t0)), 0.2), 0.0, H03_RIN))
        yaw = math.degrees(math.atan2(-d[1], -d[0])) + H03_YAW_OFF
        q = es.yaw_quat(yaw)

        def P(th):
            t = math.radians(th)
            w = math.cos(t) * zz + math.sin(t) * d
            n = math.cos(t) * d - math.sin(t) * zz
            p = mid + (R - r_in) * w + delta * n
            p[2] = max(p[2], 0.014)
            return p

        ths = list(np.linspace(th0, H03_END, max(4, int(abs(th0 - H03_END) / 6) + 1)))
        print(f"   lift {j['name'][-14:]} v={es.asset_patches.joint_value(st, j):.1f} th0={th0:.1f} R={R:.3f} thick={thick:.3f} r_in={r_in:.3f} "
              f"start={np.round(P(ths[0]), 3)}", flush=True)
        g.close(40)
        g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], P(ths[0])[2] + 0.10)]))
        g.move(P(ths[0]) + np.array([0, 0, 0.08]), q)
        g.move(P(ths[0]), q, speed=0.08)
        for th in ths[1:]:
            g.move(P(th), q, speed=0.04)
            if H03_DEBUG:
                print(f"     th={th:.1f} tip={np.round(g.tip(), 3)} v={es.asset_patches.joint_value(st, j):.1f}", flush=True)
        g.move(g.tip() + np.array([0, 0, 0.10]), q)

    def _base_xy(self, sc):
        return np.mean([es.joint_frame_world(sc.st, jj)[0][:2] for jj in self.walls], axis=0)

    def _recentre(self, sc, g):
        """The light crate slides while its walls are pushed (up to 20 cm), and its far side then leaves the arm's
        reach. With all walls up (clicked in), push it back toward its start by its upright walls, low down."""
        if not H03_RECENTRE or H03_PIN:
            return
        for _ in range(3):
            cur = self._base_xy(sc)
            err = self.b_xy0 - cur
            if np.linalg.norm(err) < 0.03:
                return
            if np.linalg.norm(err) > H03_RECENTRE_MAX:
                err = err / np.linalg.norm(err) * H03_RECENTRE_MAX
            dirn = err / np.linalg.norm(err)
            # the wall on the far side from the move direction: push its outer face along dirn
            best = None
            for jj in self.walls:
                o_, _ = es.joint_frame_world(sc.st, jj)
                side = float((o_[:2] - cur) @ (-dirn))
                if best is None or side > best[0]:
                    best = (side, jj)
            jj = best[1]
            wp = es.mesh_points_world(sc.st, jj["body1"][0])
            back = float(np.max((wp[:, :2] - cur) @ (-dirn)))
            # inside the basket against the far wall's inner face (an approach beyond the far wall is out of
            # the arm's reach once the basket has slid away): fingertips down inside, then pull toward dirn
            inner = float(np.min((wp[:, :2] - cur) @ (-dirn)))
            start = cur - dirn * max(inner - 0.011 - 0.01, 0.0)
            end = start + dirn * (np.linalg.norm(err) + 0.02)
            z = 0.04
            print(f"   recentre basket {np.round(cur, 3)} -> {np.round(self.b_xy0, 3)} via {jj['name'][-14:]}", flush=True)
            es.push(g, np.array([start[0], start[1], z]), np.array([end[0], end[1], z]),
                    yaw=math.degrees(math.atan2(dirn[1], dirn[0])), speed=0.05)
        print(f"   basket now {np.round(self._base_xy(sc), 3)} (start {np.round(self.b_xy0, 3)})", flush=True)

    def _hook_lift(self, sc, g, j):
        """Lift a far-fallen lean-in wall (lying toward the basket's middle) by hooking under its rim: the closed
        fingertips go down inside the basket just beyond the rim edge (between rim and basket middle), low, then
        move back toward the hinge and up along a circle about it, lifting the wall from below."""
        st = sc.st
        o_pt, ax = es.joint_frame_world(st, j)
        wp = es.mesh_points_world(st, j["body1"][0])
        rel = wp - o_pt
        along = rel @ ax
        c_al = 0.5 * (along.min() + along.max())
        relp = rel - np.outer(along, ax)
        rad = np.linalg.norm(relp, axis=1)
        R = float(rad.max())
        u = relp[np.argmax(rad)] / R                     # hinge -> rim (current, lying inward)
        zz = np.array([0.0, 0.0, 1.0]); zz = zz - (zz @ ax) * ax; zz /= np.linalg.norm(zz)
        d = u - (u @ zz) * zz
        d /= np.linalg.norm(d) + 1e-9                    # horizontal, toward the basket middle
        th0 = math.degrees(math.atan2(u @ d, u @ zz))     # from vertical
        mid = o_pt + c_al * ax
        q = es.yaw_quat(math.degrees(math.atan2(d[1], d[0])))
        out = []
        for th in np.linspace(th0, 0.0, max(4, int(th0 / 6) + 1)):
            t = math.radians(th)
            w = math.cos(t) * zz + math.sin(t) * d
            n = math.cos(t) * d - math.sin(t) * zz       # wall normal on the inner side
            p = mid + (R + H03_HOOK_OUT) * w - n * H03_HOOK_UNDER   # under the wall (outer face, toward the hinge side)
            p[2] = max(p[2], 0.014)
            out.append(p)
        g.close(40)
        g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], 0.16)]))
        g.move(out[0] + np.array([0, 0, 0.08]), q)
        g.move(out[0], q, speed=0.06)
        v0 = es.asset_patches.joint_value(st, j)
        for p in out[1:]:
            g.move(p, q, speed=0.04)
        g.move(g.tip() + np.array([0, 0, 0.10]), q)
        print(f"   hook {j['name'][-14:]}: {v0:.1f} -> {es.asset_patches.joint_value(st, j):.1f}", flush=True)

    def _rim_push(self, sc, g, j):
        """Raise one flopped wall by its solid top rim. The crate walls are slotted (vents, handle cut-out):
        fingers pushing at mid-height pass through, and fingers coming down from above land on the rim and push
        it further down. The closed fingertips come down beside the rim end, on the side the wall leans to,
        with the tip just below the rim's lowest point, so the flat finger face meets the rim's lower corner and
        pushes it horizontally (a force at the rim's height above the hinge always turns the wall upright). The
        rim is re-read after every step: it rises and moves back as the wall comes up."""
        st = sc.st
        o_pt, ax = es.joint_frame_world(st, j)
        q = None
        stuck = 0
        sides = [H03_AXOFF, -H03_AXOFF]
        side = 0
        hinge_d = None
        for kk in range(H03_STEPS):
            v = es.asset_patches.joint_value(st, j)
            if abs(v) < 2.5:
                break
            o_pt, ax = es.joint_frame_world(st, j)
            wp = es.mesh_points_world(st, j["body1"][0])
            rel = wp - o_pt
            along = rel @ ax
            c_al = 0.5 * (along.min() + along.max())
            half_len = 0.5 * (along.max() - along.min())
            s_al = c_al + sides[side] * half_len
            relp = rel - np.outer(along, ax)
            rad = np.linalg.norm(relp, axis=1)
            sl = np.abs(along - s_al) < 0.02
            if sl.sum() < 5:
                sl = np.ones(len(rel), bool)
            band = sl & (rad > H03_RIM * rad[sl].max())
            u = relp[band].mean(axis=0)
            dvec = np.array([u[0], u[1], 0.0])
            if np.linalg.norm(dvec) < 1e-3:
                break
            d = dvec / np.linalg.norm(dvec)                 # horizontal direction the rim leans to
            bp = wp[band]
            line = o_pt[:2] + s_al * ax[:2]                  # hinge line at the push slab
            edge = float(np.max((bp[:, :2] - line) @ d[:2]))  # rim end, beyond the hinge line along d
            z_c = max(float(bp[:, 2].min()) - H03_ZBELOW, 0.014)
            reach = max(edge + 0.011 - H03_OVER, 0.0)        # finger front face H03_OVER past the rim end
            tip_xy = line + d[:2] * reach
            if q is None:
                bc_ = np.mean([es.joint_frame_world(st, jj)[0] for jj in self.walls], axis=0)
                lean_in = float(d[:2] @ (bc_[:2] - line)) > 0
                # a wall leaning in is pushed from inside the basket: turn the hand so its long closing axis runs
                # across the wall (along d), not along it, so the hand body stays clear of the corner walls
                q = es.yaw_quat(math.degrees(math.atan2(-d[1], -d[0])) + (H03_INYAW if lean_in else 0.0))
                g.close(40)
                out_xy = line + d[:2] * (edge + 0.011 + 0.03)
                g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], z_c + 0.12)]))
                g.move(np.array([out_xy[0], out_xy[1], z_c + 0.10]), q)
                g.move(np.array([out_xy[0], out_xy[1], z_c]), q, speed=0.08)
                print(f"   rim push {j['name'][-14:]} v={v:.1f} edge={edge:.3f} z={z_c:.3f} d={np.round(d[:2], 2)} "
                      f"walls at bottom {[round(es.asset_patches.joint_value(st, jj), 1) for jj in self.walls]}", flush=True)
            g.move(np.array([tip_xy[0], tip_xy[1], z_c]), q, speed=0.04)
            v2 = es.asset_patches.joint_value(st, j)
            if abs(v2) > 80:
                print(f"   rim push {j['name'][-14:]}: wall fell flat ({v2:.1f}), stop", flush=True)
                break
            if os.environ.get("H03_SNAP") and kk in (0, 2, 4):
                cm = o_pt + s_al * ax
                _snap(sc, f"{os.environ['H03_SNAP']}_{j['name'][-14:]}_{sc.t}_k{kk}.png",
                      cm + ax * 0.45 + np.array([0, 0, 0.08]), cm + np.array([0, 0, 0.06]))
            if H03_DEBUG:
                print(f"     k={kk} v {v:.1f}->{v2:.1f} tip={np.round(g.tip(), 3)} z_c={z_c:.3f} edge={edge:.3f} side={side}", flush=True)
            if abs(v2) > abs(v) + 1.5 or abs(v) - abs(v2) < 0.5:
                stuck += 1
            else:
                stuck = 0
            if stuck >= 2:                                   # not rising (or sinking): back off, try the other end
                t = g.tip()
                g.move(t + np.array([d[0] * 0.04, d[1] * 0.04, 0.0]), q, speed=0.05)
                g.move(g.tip() + np.array([0, 0, 0.10]), q)
                q = None
                stuck = 0
                side += 1
                if side >= len(sides):
                    break
        if q is not None:
            t = g.tip()
            g.move(t + np.array([d[0] * 0.03, d[1] * 0.03, 0.0]), q, speed=0.05)
            g.move(g.tip() + np.array([0, 0, 0.10]), q)

    def _pin_floor(self, sc):
        """dev / obj: the basket floor is fixed to the table for the episode (a fixed joint from the world to the
        floor body), so pushing a wall cannot slide or turn the light crate; the wall hinges are untouched. The task
        is about the walls and the food, not about moving the basket."""
        if not H03_PIN:
            return
        from pxr import Gf, UsdPhysics
        st = sc.st
        floor = [b for b in self.basket.bodies if "basket" in b.split("/")[-1].lower()]
        if not floor:
            print("   H03: no floor body to pin", flush=True)
            return
        fb = floor[0]
        m = es.world_mat(st, fb)
        path = self.basket.root + "/floor_pin"
        jnt = UsdPhysics.FixedJoint.Define(st, path)
        jnt.CreateBody1Rel().SetTargets([fb])               # body0 empty: the world
        t = m.ExtractTranslation()
        r = Gf.Matrix4d(m).RemoveScaleShear().ExtractRotationQuat()
        jnt.CreateLocalPos0Attr().Set(Gf.Vec3f(*t))
        jnt.CreateLocalRot0Attr().Set(Gf.Quatf(float(r.GetReal()), *[float(x) for x in r.GetImaginary()]))
        jnt.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        jnt.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        jnt.CreateExcludeFromArticulationAttr().Set(True)
        print(f"   H03 floor pinned: {fb.split('/')[-1]} at {np.round(np.array(t), 3)}", flush=True)

    @staticmethod
    def _ring_grasp(sc, o):
        """A flat ring (bagel): pinch across one side of the ring, the fingers straddling the ring wall, at mid height.
        The generic rim options go down to 4 mm, on the table under a 1.8 cm-high ring, and miss."""
        mn, mx = o.aabb()
        h = mx[2] - mn[2]
        dx, dy = mx[0] - mn[0], mx[1] - mn[1]
        if h > 0.045 or min(dx, dy) < 0.06 or max(dx, dy) > 1.4 * min(dx, dy):
            return []
        c = (mn + mx) / 2
        r = 0.5 * min(dx, dy)
        wall = 0.3 * r                                     # ring wall centre, inside the outer edge
        z = mn[2] + 0.55 * h
        out = []
        for ang in (-90.0, 0.0, 90.0, 180.0):              # four sides; nearest to the robot first (-90: -y)
            a = math.radians(ang)
            p = c[:2] + (r - wall) * np.array([math.cos(a), math.sin(a)])
            yaw = math.degrees(math.atan2(-math.cos(a), math.sin(a)))  # closing along the radius
            out.append((f"ring{int(ang)}", np.array([p[0], p[1], z]), yaw))
        return out

    @staticmethod
    def _equator_grasp(o):
        """Round item: pinch across its short side with the finger pads over its widest part (the generic option
        holds a 7 cm apple 1.5 cm below its equator, and the Franka lost it on the way)."""
        if not H03_EQUATOR:
            return []
        ctr, half, axes = es.obb_obj(o)
        mn, mx = o.aabb()
        up = np.array([0, 0, 1.0])
        horiz = sorted(range(3), key=lambda k: abs(axes[:, k] @ up))[:2]
        a = min(horiz, key=lambda k: half[k])
        if half[a] * 2 > 0.084:
            return []
        z = max(mn[2] + 0.004, 0.5 * (mn[2] + mx[2]) - H03_PADC)
        yaw = math.degrees(math.atan2(-axes[0, a], axes[1, a]))
        return [("equator", np.array([ctr[0], ctr[1], z]), yaw)]

    @staticmethod
    def _mid_grasp(sc, o):
        """For an elongated (possibly curved) item: a pinch across its body at the middle of its length. The
        box-based options miss a curved banana (its box is wider than the gripper; its box centre is off the
        fruit)."""
        pts = es.mesh_points_world(sc.st, o.bodies[0] if len(o.bodies) == 1 else o.root)
        xy = pts[:, :2]
        m = xy.mean(axis=0)
        w, v = np.linalg.eigh((xy - m).T @ (xy - m) / len(xy))
        major, minor = v[:, 1], v[:, 0]
        if w[1] < (1.6 ** 2) * w[0]:
            return []
        t = (xy - m) @ major
        sel = np.abs(t - np.median(t)) < 0.015
        c = xy[sel].mean(axis=0)
        top = float(pts[sel, 2].max())
        z = max(float(pts[:, 2].min()) + 0.004, top - 0.03)
        yaw = math.degrees(math.atan2(-minor[0], minor[1]))   # palm Y (closing) along the minor axis
        out = [("mid", np.array([c[0], c[1], z]), yaw)]
        for f in (0.22, -0.22):
            tt = np.median(t) + f * (t.max() - t.min())
            sel2 = np.abs(t - tt) < 0.012
            if sel2.sum() < 5:
                continue
            c2 = xy[sel2].mean(axis=0)
            z2 = max(float(pts[:, 2].min()) + 0.004, float(pts[sel2, 2].max()) - 0.03)
            out.append((f"mid{f:+.2f}", np.array([c2[0], c2[1], z2]), yaw))
        return out

    def _fold_wall(self, sc, g, j):
        """Fold one upright wall flat: the closed fingertips start against the wall's inner (or outer) face near
        the top rim, on the side opposite the fold, and push horizontally through and past the hinge line in
        small steps, staying at the rim's current height (the rim drops as the wall folds). A single fold
        attempt; the joint value is re-read each step and the sense of the fold is checked after the first
        steps (the hinge stops at the flat limit)."""
        st = sc.st
        target = _far_limit(j)
        o_pt, ax = es.joint_frame_world(st, j)
        wp = es.mesh_points_world(st, j["body1"][0])
        rel = wp - o_pt
        along = rel @ ax
        relp = rel - np.outer(along, ax)
        rad = np.linalg.norm(relp, axis=1)
        c_al = 0.5 * (along.min() + along.max())
        half_len = 0.5 * (along.max() - along.min())
        s_al = c_al + H03_FOLD_AX * half_len
        line = o_pt[:2] + s_al * ax[:2]
        # fold direction (horizontal): the way the top moves for the joint going toward `target`, probed with a
        # tiny joint-space estimate: rotate the top point about the axis by +1 deg and see where it goes
        top = relp[np.argmax(rad)]
        dtop = np.cross(ax, top)                        # top velocity for +joint about +ax
        sgn = 1.0 if target > 0 else -1.0
        fold = dtop * sgn * H03_FOLD_SENSE
        fold[2] = 0
        fold /= np.linalg.norm(fold) + 1e-9
        th = math.degrees(math.atan2(np.linalg.norm(np.cross(top, [0, 0, 1])), top[2]))
        z0 = o_pt[2] + float(rad.max()) * 0.85
        # start behind the wall face (opposite the fold), 1.5 cm clear of it
        back = float(np.max((wp[:, :2] - line) @ (-fold[:2])))
        start = line - fold[:2] * (back + 0.011 + 0.015)
        q = es.yaw_quat(math.degrees(math.atan2(fold[1], fold[0])))
        g.close(40)
        g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], z0 + 0.12)]))
        g.move(np.array([start[0], start[1], z0 + 0.08]), q)
        g.move(np.array([start[0], start[1], z0]), q, speed=0.06)
        v0 = es.asset_patches.joint_value(st, j)
        print(f"   fold {j['name'][-14:]} v={v0:.1f} -> {target:.0f} start={np.round(start, 3)} z={z0:.3f} fold={np.round(fold[:2], 2)}", flush=True)
        p = np.array([start[0], start[1], z0])
        for kk in range(H03_FOLD_STEPS):
            v = es.asset_patches.joint_value(st, j)
            if abs(v - target) <= 6:
                break
            wp = es.mesh_points_world(st, j["body1"][0])
            rel = wp - o_pt
            relp = rel - np.outer(rel @ ax, ax)
            rad = np.linalg.norm(relp, axis=1)
            rim_z = float(wp[np.argmax(rad), 2])
            p = p + np.array([fold[0], fold[1], 0.0]) * 0.012
            p[2] = max(min(z0, rim_z - 0.012), 0.016)
            g.move(p, q, speed=0.04)
            if H03_DEBUG:
                print(f"     k={kk} v={es.asset_patches.joint_value(st, j):.1f} tip={np.round(g.tip(), 3)} rim_z={rim_z:.3f}", flush=True)
            if kk == 3 and abs(es.asset_patches.joint_value(st, j) - target) > abs(v0 - target) - 1.0:
                print(f"   fold {j['name'][-14:]}: not folding after 4 steps", flush=True)
                break
        g.move(g.tip() + np.array([0, 0, 0.12]), q)
        print(f"   folded {j['name'][-14:]} -> {es.asset_patches.joint_value(st, j):.1f}", flush=True)

    def after_start(self, sc):
        """task: the walls start upright and clicked in (the snap lock holds 1.5 N*m). A real collapsible crate
        unlocks with a press on the wall's latch; here the lock is released at start so the walls fold with a
        push: the drive keeps only a light hold (0.03 N*m, below one wall's 0.08 N*m gravity torque), so the
        walls stand when untouched but fold when pushed over."""
        if getattr(self, "variant", "dev") not in ("task", "all"):
            return
        for h in sc.holds:
            if isinstance(h, es.asset_patches.SnapLock):
                for it in h.items:
                    it["locked"] = True                     # never re-lock
                    d = it["drive"]
                    d.GetStiffnessAttr().Set(H03_TASK_HOLD / 1.0)
                    d.GetDampingAttr().Set(H03_TASK_HOLD / 10.0)
                    d.GetMaxForceAttr().Set(H03_TASK_HOLD)
        sc.step(30)
        print("   task walls after unlock", [round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.walls], flush=True)

    def _oracle_fold(self, sc):
        g = sc.grippers["right"]
        print("   walls at start", [round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.walls], flush=True)
        # short walls (they fold inward, onto the basket floor) first, then the long ones (fold outward)
        for _ in range(2):
            for j in sorted(self.walls, key=lambda jj: next((k for k, w in enumerate(H03_FOLD_ORDER) if w in jj["name"]), 9)):
                if abs(es.asset_patches.joint_value(sc.st, j) - _far_limit(j)) > 8:
                    self._fold_wall(sc, g, j)
        print("   walls at end", [round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.walls], flush=True)

    def oracle(self, sc):
        g = sc.grippers["right"]
        if getattr(self, "variant", "dev") in ("task", "all"):
            return self._oracle_fold(sc)
        self.b_xy0 = self._base_xy(sc)
        print("   walls after settle", [round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.walls], flush=True)
        bmn, bmx = self.basket.aabb()
        bc = (bmn + bmx) / 2
        if H03_MODE == "rim":
            # always the wall leaning furthest next: every push shakes the light basket, and a long wall left
            # for last sagged from 37 to 47-54 degrees, past what a push at its rim can bring back
            tries = {}
            for _ in range(8):
                todo = [j for j in self.walls if abs(es.asset_patches.joint_value(sc.st, j)) > 4 and tries.get(j["name"], 0) < 2]
                if not todo:
                    break
                # walls leaning out first (raising a wall that leans in jolts the basket and the outward-leaning
                # walls fall further: 40 -> 70 deg); within a group, the one leaning furthest
                bc_ = np.mean([es.joint_frame_world(sc.st, jj)[0] for jj in self.walls], axis=0)

                def _out(jj):
                    o_, ax_ = es.joint_frame_world(sc.st, jj)
                    wp_ = es.mesh_points_world(sc.st, jj["body1"][0])
                    r_ = wp_ - o_
                    r_ = r_ - np.outer(r_ @ ax_, ax_)
                    top_ = r_[np.argmax(np.linalg.norm(r_, axis=1))]
                    return float(top_[:2] @ (bc_[:2] - o_[:2])) < 0
                # leaning-in walls: the far one first. Raising the near one while the far one still leans in knocked
                # the far one flat (28 -> 90 deg) in 2 of 2 runs; upright neighbours stay put
                j = max(todo, key=lambda jj: (_out(jj), 0.0 if _out(jj) else float(es.joint_frame_world(sc.st, jj)[0][1]),
                                               abs(es.asset_patches.joint_value(sc.st, jj))))
                tries[j["name"]] = tries.get(j["name"], 0) + 1
                if (not _out(j)) and abs(es.asset_patches.joint_value(sc.st, j)) > H03_HOOK_DEG:
                    self._hook_lift(sc, g, j)
                    if abs(es.asset_patches.joint_value(sc.st, j)) > 4:
                        self._rim_push(sc, g, j)
                else:
                    self._rim_push(sc, g, j)
                print(f"   rim-pushed {j['name']} -> {es.asset_patches.joint_value(sc.st, j):.1f}  all "
                      f"{[round(es.asset_patches.joint_value(sc.st, jj), 1) for jj in self.walls]} base {np.round(self._base_xy(sc), 3)}", flush=True)
            self._recentre(sc, g)
        if H03_MODE == "arc":
            # long walls (leaning out, nothing over the interior) first, then the short ones leaning in
            for rnd in range(3):
                todo = [j for j in self.walls if abs(es.asset_patches.joint_value(sc.st, j)) > 4]
                if not todo:
                    break
                for j in todo:
                    self._lift_wall(sc, g, j)
                    print(f"   lifted {j['name']} -> {es.asset_patches.joint_value(sc.st, j):.1f}", flush=True)
        for rnd in range(2 if H03_MODE == "push" else 0):
            for j in self.walls:
                if abs(es.asset_patches.joint_value(sc.st, j)) <= 6:
                    continue
                # come down in the free middle of the basket, then push the wall's inner face outward
                o_pt, ax = es.joint_frame_world(sc.st, j)
                wmn, wmx = es.aabb(sc.st.GetPrimAtPath(j["body1"][0]))
                wc = (wmn + wmx) / 2
                n = bc - o_pt
                n = n - (n @ ax) * ax
                n[2] = 0
                n /= np.linalg.norm(n) + 1e-9
                corners = np.array([[x, y, z] for x in (wmn[0], wmx[0]) for y in (wmn[1], wmx[1]) for z in (wmn[2], wmx[2])])
                # long walls fold outward, short walls inward: push the leaning face back toward upright.
                # The lean side is that of the wall's top edge (mesh point farthest from the hinge axis).
                wp = es.mesh_points_world(sc.st, j["body1"][0])
                rel = wp - o_pt
                rel = rel - np.outer(rel @ ax, ax)
                lean_in = rel[np.argmax(np.linalg.norm(rel, axis=1))] @ n > 0
                p_dir = n if lean_in else -n  # side the wall leans to
                e = max(0.0, max((corners - o_pt) @ p_dir))
                mid = o_pt + ((wc - o_pt) @ ax) * ax
                # contact height: below the wall's current top edge (a wall leaning far over is low; pushing at a
                # fixed 7.5 cm went over its top), as high as possible under that for leverage
                top = float(wp[:, 2].max()) - o_pt[2]
                z = o_pt[2] + float(np.clip(H03_ZFRAC * top, 0.03, 0.075))
                start = mid + p_dir * (e + 0.03)
                end = mid + p_dir * 0.018  # closed fingers are 2 cm deep: stop the front edge ~8 mm short of upright
                start[2] = end[2] = z
                yaw = math.degrees(math.atan2(-p_dir[1], -p_dir[0])) + H03_YAW_OFF
                e_out = e
                print(f"   wall {j['name'][-14:]} v={es.asset_patches.joint_value(sc.st, j):.1f} top={top:.3f} z={z:.3f} lean_in={lean_in} start={np.round(start,3)} end={np.round(end,3)}", flush=True)
                if H03_DEBUG:
                    q = es.yaw_quat(yaw)
                    g.close(40)
                    g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], start[2] + 0.08)]))
                    g.move(start + np.array([0, 0, 0.08]), q)
                    g.move(start, q, speed=0.1)
                    print(f"     after descent tip={np.round(g.tip(), 3)} v={es.asset_patches.joint_value(sc.st, j):.1f}", flush=True)
                    for f in np.linspace(0, 1, 9)[1:]:
                        g.move(start + f * (end - start), q, speed=0.05)
                        print(f"     f={f:.2f} tip={np.round(g.tip(), 3)} v={es.asset_patches.joint_value(sc.st, j):.1f}", flush=True)
                    g.move(end + np.array([0, 0, 0.08]), q)
                else:
                    es.push(g, start, end, yaw=yaw, speed=0.05)
                g.move(np.array([g.tip()[0], g.tip()[1], max(z, wmx[2]) + 0.06]))
                print(f"   pushed {j['name']} (out {e_out:.3f}) -> {es.asset_patches.joint_value(sc.st, j):.1f}", flush=True)
        g.open(30)
        bc, bhalf, baxes = es.obb_obj(self.basket) if len(self.basket.bodies) == 1 else (None, None, None)
        bmn, bmx = self.basket.aabb()
        c = (bmn + bmx) / 2
        base = [b for b in self.basket.bodies if "basket" in b.split("/")[-1].lower()]
        long_ax = np.array([0.0, 1.0, 0.0])
        if base:
            pts = es.mesh_points_world(sc.st, base[0])
            xy = pts[:, :2] - pts[:, :2].mean(axis=0)
            w, v = np.linalg.eigh(xy.T @ xy)
            long_ax = np.array([v[0, 1], v[1, 1], 0.0])
            c[:2] = pts[:, :2].mean(axis=0)
        if long_ax[1] < 0:
            long_ax = -long_ax                                # +: away from the robot
        # the basket's floor centre and long axis from its four hinge lines (the base mesh's mean point is biased
        # by the denser end; slots then fell on a wall)
        hinges = [es.joint_frame_world(sc.st, jj) for jj in self.walls]
        c[:2] = np.mean([h[0][:2] for h in hinges], axis=0)
        lat_ax = np.array([-long_ax[1], long_ax[0], 0.0])
        # slots (along, across): an elongated item lies along the basket on one side, the round ones side by side on
        # the other (three in a row along the axis left a 20 cm eggplant over the end wall)
        long_slot = [(0.0, -H03_LAT)]
        round_slots = [(H03_ALONG, H03_LAT), (-H03_ALONG, H03_LAT), (0.0, -H03_LAT)]
        elong = []
        for o in self.food:
            _, half, _ = es.obb_obj(o)
            hs = sorted(half)
            elong.append(hs[2] > 1.6 * hs[1])
        plan = []
        for o, el in sorted(zip(self.food, elong), key=lambda t: not t[1]):   # the long item first
            pool = long_slot if (el and long_slot) else round_slots
            plan.append((o, pool.pop(0), el))
        for o, (da, dl), el in plan:
            picked = es.pick(g, o, options=self._mid_grasp(sc, o) + self._ring_grasp(sc, o) + self._equator_grasp(o),
                             tries=H03_TRIES)
            if picked is None:
                picked = es.pick(g, o, prefer="centre", tries=3)
            if picked is not None:
                omn, omx = o.aabb()
                # only elongated items are turned to lie along the basket; round ones keep the grasp yaw (a large
                # wrist turn with a held apple or muffin flings it)
                yaw = math.degrees(math.atan2(-long_ax[0], long_ax[1])) if el else None
                xy = c[:2] + long_ax[:2] * da + lat_ax[:2] * dl
                es.place(g, o, (xy[0], xy[1]), support_z=bmn[2] + 0.006, clearance=0.01, recenter=2,
                         yaw=yaw, release_width=float(max(omx[:2] - omn[:2])) + 0.02, speed=H03_CARRY)

    def check(self, sc):
        if not self.walls:
            return _result([False], [False], error="no_walls")
        vals = [round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.walls]
        base_prim = self.walls[0]["body0"][0]
        bmn_base, bmx_base = es.aabb(sc.st.GetPrimAtPath(base_prim))
        base_up0 = getattr(self, "_base_up0", None)
        if base_up0 is None:
            _, _, _ax = es.obb(sc.st.GetPrimAtPath(base_prim))
            basket_up = bool(float(np.max(np.abs(_ax[2]))) >= 0.90)
        else:
            basket_up = _is_upright_3d_prim(sc.st, base_prim, base_up0, 0.90)
        bmn, bmx = self.basket.aabb()
        basket_on_table = bool(-0.02 <= float(bmn_base[2]) <= 0.025 and sc.table.contains(_ctr(self.basket)[:2], margin=-0.02) and basket_up)
        if getattr(self, "variant", "dev") in ("task", "all"):
            g_clr = bool(es.gripper_clear(sc, [self.basket]))
            flat = [bool(abs(v - _far_limit(j)) <= self.FLAT_TOL and g_clr) for v, j in zip(vals, self.walls)]
            return _result(flat, [basket_on_table], walls=vals)
        up = [abs(v) <= 10 for v in vals]
        box = self.basket.aabb()
        ins = [bool(_inside_obb_xy(sc, _ctr(o), base_prim, shrink=0.004) and float(bmn_base[2]) - 0.005 <= float(o.aabb()[0][2]) <= float(bmx[2]) + 0.010 and float(_ctr(o)[2]) <= float(bmx[2]) + 0.015 and es.gripper_clear(sc, [o])) for o in self.food]
        if os.environ.get("EVOTABLE_VERBOSE"):
            for o in self.food:
                mn, mx = o.aabb()
                print(f"   H03 check {o.name} ctr {np.round((mn + mx) / 2, 3)} bottom {mn[2]:.3f} box {np.round(box[0], 3)} {np.round(box[1], 3)}", flush=True)
        return _result(up + ins, [basket_on_table], walls=vals)


# ---------------------------------------------------------------- H04
class ChildSafety:
    """H04: a two-year-old is coming; put away what is unsafe for her into the box and close it."""
    name = "H04_child_safety"
    INSTRUCTION = {
        "dev": "A two-year-old is coming over. Put the things on the table that are unsafe for her into the "
               "cardboard box and close all four flaps of the box; leave the safe things out.",
        "obj": "A two-year-old is coming over. Put the things on the table that are unsafe for her into the "
               "cardboard box and close all four flaps of the box; leave the safe things out.",
        "task": "A two-year-old is coming over. Put the things on the table that are unsafe for her into the "
                "cardboard box and close all four flaps, and put the safe things on the tray.",
        "all": "A two-year-old is coming over. Put the things on the table that are unsafe for her into the "
               "cardboard box and close all four flaps, and put the safe things on the tray."}
    TRAY = (0.24, 0.20)          # canonical size of the tray mat (x, y)
    TRAY_C = (-0.30, 0.10)       # canonical centre: far left, in both single arms' reach and camera view
    SETS = {"dev": {"box": "artvip__household_items__cardboard_box__carton_8",
                    "hazard": [os.environ.get("H04_DEV_MED", "medicine_c04"), "toy_marble_a01", "decor_candle_a01",
                               "artvip__household_items__match__match"],
                    "safe": ["toy_block_6MPL7NVFVU", "muffin_5NMRT24M78"]},
            "obj": {"box": "artvip__household_items__cardboard_box__carton_4",
                    "hazard": ["medicine_c02", "toy_marble_a02", os.environ.get("H04_OBJ_MED", "medicine_c05"), "medicine_a03"],
                    "safe": ["food_produce_apple_c01", "sausage_2H8HNDTZ0M"]}}

    def setup(self, sc, rng, variant, assets):
        cfg = dict(self.SETS["obj" if variant in ("obj", "all") else "dev"])
        if variant == "all":
            # Compact unseen carton (distinct from dev carton_8) so tray + all 6 unseen items fit cleanly
            cfg["box"] = "artvip__household_items__cardboard_box__carton_9"
        # carton within both single arms' reach (at (0.30, 0.14) its open flaps' far edges were out of the
        # Franka's reach); items on the free table to its left
        bx = [float(v) for v in os.environ.get("H04_BOX", "0.18,0.02").split(",")]
        self.box = sc.add("box", cfg["box"], assets[cfg["box"]], xy=(bx[0], bx[1]), yaw=0.0)
        # Keep the cardboard box firmly seated on the table so dropping tall items doesn't shove it out of reach
        box_mat = es.material(sc.st, "/World/mats/h04_box_grip", 2.0, combine="max")
        for b_ in self.box.bodies:
            if "down" not in b_ and "up" not in b_ and "left" not in b_ and "right" not in b_:
                es.bind_phys(sc.st.GetPrimAtPath(b_), box_mat)
        self.flaps = _revolutes(self.box)
        self.body_prim = self.flaps[0]["body0"][0] if self.flaps else self.box.bodies[0]
        self.body_up0 = _record_up_local_prim(sc.st, self.body_prim)
        self.rim_z = float(es.aabb(sc.st.GetPrimAtPath(self.body_prim))[1][2])
        # flaps 84-100 deg open (nearly upright/slightly outward) so tall items clear the rim without dragging the carton
        fo = [float(v) for v in os.environ.get("H04_FLAPS", "0.72,0.84").split(",")]
        self.order = carton_open(sc, self.box, self.flaps, rng, lo=fo[0], hi=fo[1])
        sc.placed.append(tuple(self.box.aabb()))     # the open flaps too: no item may start under them
        # 6 items left of the carton; corners within ~0.8 m of the single-arm base and inside the agent cameras
        reg = ((-0.44, float(os.environ.get("H04_ITEM_X1", "0.02"))), (-0.28, 0.16))
        self.tray_c = None
        if variant in ("task", "all"):
            # G-Task: a second destination. Safe items go onto a light-grey tray (flat, 3 mm), hazards into the
            # carton as before. Items start on the table between the tray and the carton.
            self.tray_c = np.array(self.TRAY_C)
            sc.add_box("tray", (self.TRAY[0], self.TRAY[1], 0.003), (self.tray_c[0], self.tray_c[1], 0.0015),
                       color=(0.78, 0.78, 0.74), collide=False)
            reg = ((-0.44, float(os.environ.get("H04_ITEM_X1", "0.02"))), (-0.28, -0.02))
            tw = sc.frame.F(self.tray_c)
            hx, hy = self.TRAY[0] / 2 + 0.01, self.TRAY[1] / 2 + 0.01
            sc.placed.append((np.array([tw[0] - hx, tw[1] - hy, 0.0]), np.array([tw[0] + hx, tw[1] + hy, 0.01])))
        self.haz, self.safe = [], []
        for k, aid in enumerate(cfg["hazard"]):
            self.haz.append(sc.add_random(f"haz{k}", aid, assets[aid], rng, reg, margin=0.02, tries=300))
        for k, aid in enumerate(cfg["safe"]):
            self.safe.append(sc.add_random(f"safe{k}", aid, assets[aid], rng, reg, margin=0.02, tries=300))

    def oracle(self, sc):
        g = sc.grippers["right"]
        bmn, bmx = self.box.aabb()
        c = np.mean(self.box.flap_closed_ctr, axis=0)   # carton body centre (open flaps skew the aabb)
        rim = getattr(self.box, "rim_z", bmn[2] + 0.01)
        for k, o in enumerate(self.haz):
            for _ in range(2):   # an item dropped on the way (or bounced out) is picked up again
                got = None
                for _ in range(3):   # a missed pinch often nudges a small item (marble, matchbox): re-aim
                    try:
                        got = es.pick(g, o, tries=3)
                    except Exception as e:  # noqa: BLE001
                        print(f"   pick {o.name} failed: {str(e)[:80]}", flush=True)
                    if got is not None:
                        break
                if got is None:
                    break
                # release just above the opening and let it drop in; recompute live box center in case the carton nudged
                bmn_now, bmx_now = self.box.aabb()
                c_now = _ctr(self.box)
                c_use = c_now[:2] if np.linalg.norm(c_now[:2] - c[:2]) > 0.03 else c[:2]
                d = [(-0.025, -0.02), (0.025, -0.02), (-0.025, 0.02), (0.025, 0.02)][k % 4]
                xy = (float(c_use[0]) + d[0], float(c_use[1]) + d[1])
                hold_z = rim + 0.035 + (o.aabb()[1][2] - o.aabb()[0][2])     # item bottom 3.5 cm above the rim
                # hand turned so its long side (the finger travel) runs along the carton's long side: across it,
                # the hand body (about 20 cm) hits the standing flaps
                try:
                    es.place(g, o, xy, support_z=rim + 0.035, clearance=0.0, travel_z=max(es.TRAVEL_Z, hold_z + 0.10),
                             yaw=float(sc.frame.Fyaw(float(os.environ.get("H04_PLACE_YAW", "90")))))
                except Exception as e:  # noqa: BLE001
                    print(f"   place {o.name} failed: {str(e)[:80]}", flush=True)
                    g.open(30)
                    self._retreat(sc, g)
                    continue
                self._retreat(sc, g)
                if os.environ.get("EVOTABLE_VERBOSE"):
                    print(f"   box after placing {o.name}: ctr {np.round(_ctr(self.box), 3)}", flush=True)
                if _inside(o, self.box.aabb(), top_margin=0.0):
                    break
        if self.tray_c is not None:
            slots = [(-0.055, 0.0), (0.055, 0.0)]
            for k, o in enumerate(self.safe):
                for _ in range(3):
                    if self._on_tray(sc, o):
                        break
                    got = None
                    for _ in range(3):
                        try:
                            got = es.pick(g, o, tries=3)
                        except Exception as e:  # noqa: BLE001
                            print(f"   pick {o.name} failed: {str(e)[:80]}", flush=True)
                        if got is not None:
                            break
                    if got is None:
                        break
                    try:
                        es.place(g, o, sc.frame.F(self.tray_c + np.array(slots[k % 2])), support_z=0.004, recenter=2)
                    except Exception as e:  # noqa: BLE001
                        print(f"   place {o.name} failed: {str(e)[:80]}", flush=True)
                        g.open(30)
                    if self._on_tray(sc, o):
                        break
        carton_close(sc, g, self.box, self.flaps, self.order)

    def _retreat(self, sc, g):
        """After a release over the carton: straight up to 15 cm above the open flaps, then over toward the items
        in 5 cm steps at that height, each a short straight fingertip line, so the wrist never sweeps across the
        flaps (a long move whose straight line fails falls back to joint interpolation and swings the arm)."""
        try:
            top = float(self.box.aabb()[1][2])
            t = g.tip()
            for z in np.arange(t[2] + 0.05, top + 0.15 + 1e-6, 0.05):
                g.move(np.array([t[0], t[1], z]), speed=0.15)
            away = sc.frame.Fdir(np.array([-1.0, 0.0]))
            for _ in range(4):
                t = g.tip()
                g.move(np.array([t[0] + 0.05 * away[0], t[1] + 0.05 * away[1], t[2]]), speed=0.15)
                if getattr(getattr(g, "active", g), "line_fail", None):
                    print(f"   retreat line fail {g.active.line_fail if hasattr(g, 'active') else g.line_fail}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"   retreat failed: {str(e)[:80]}", flush=True)

    def _on_tray(self, sc, o):
        c = _canon_ctr(sc, o)
        half = np.array(self.TRAY) / 2 - 0.018
        return bool(np.all(np.abs(c[:2] - self.tray_c) <= half) and -0.010 <= float(o.aabb()[0][2]) <= 0.018 and es.gripper_clear(sc, [o]))

    def check(self, sc):
        box = self.box.aabb()
        bmn_b, bmx_b = es.aabb(sc.st.GetPrimAtPath(self.body_prim))
        box_ok = bool(-0.02 <= float(bmn_b[2]) <= 0.025 and _is_upright_3d_prim(sc.st, self.body_prim, self.body_up0, 0.90) and sc.table.contains(((bmn_b + bmx_b) / 2.0)[:2], margin=-0.02))
        def _in_carton_geom(o):
            c_o = _ctr(o)
            return bool(_inside_obb_xy(sc, c_o, self.body_prim, shrink=0.004) and float(bmn_b[2]) - 0.005 <= float(c_o[2]) <= float(bmx_b[2]) - 0.008)
        def _in_carton(o):
            return bool(_in_carton_geom(o) and es.gripper_clear(sc, [o]))
        ins = [_in_carton(o) for o in self.haz]
        if self.tray_c is not None:
            closed = carton_closed(sc, self.flaps)
            tray = [self._on_tray(sc, o) for o in self.safe]
            return _result(ins + closed + tray, [box_ok], safe_on_tray=sum(tray),
                           flaps=[round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.flaps])
        closed = carton_closed(sc, self.flaps)
        wrong = sum(_in_carton_geom(o) for o in self.safe)
        safe_on_table = all(-0.015 <= float(o.aabb()[0][2]) <= 0.045 and sc.table.contains(_ctr(o)[:2], margin=-0.02) for o in self.safe)
        return _result(ins + closed, [wrong == 0, box_ok, safe_on_table], safe_put_away=wrong,
                       flaps=[round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.flaps],
                       haz_at=[np.round(_ctr(o), 3).tolist() for o in self.haz],
                       box_aabb=[np.round(b, 3).tolist() for b in box])


# ---------------------------------------------------------------- H05
class LaptopSpace:
    """H05: 'I'm going to work here for a while' - clear the spot in front of the chair, bring the laptop and open it.
    task variant: a different laptop, already open but facing away from the seat; it has to be turned around
    (by pushing/pinching - it is too big to grasp) as well as brought over; different clutter."""
    name = "H05_laptop_space"
    INSTRUCTION = {
        "dev": "Clear all four clutter items off the light grey desk mat onto the left side of the table, slide the closed laptop onto the desk mat, and open its screen lid.",
        "obj": "Clear all four clutter items off the light grey desk mat onto the left side of the table, slide the closed laptop onto the desk mat, and open its screen lid.",
        "task": "Close the open laptop lid flat on the light grey desk mat, slide the closed laptop off the mat to the right side of the table, and place all four desk items from the left side onto the cleared desk mat.",
        "all": "Close the open laptop lid flat on the light grey desk mat, slide the closed laptop off the mat to the right side of the table, and place all four desk items from the left side onto the cleared desk mat.",
    }
    OBJ = {"laptop": "artvip__small_appliances__laptop__computer_21",
           "clutter": ["muffin_5NMRT24M78", "medicine_a03", "medicine_c01", "stationery_marker_alcohol_box_a01"]}
    SETS = {"dev": {"laptop": "artvip__small_appliances__laptop__computer_9",
                    "clutter": ["sausage_2H8HNDTZ0M", "food_produce_apple_c01", "medicine_c04", "medicine_c06"]},
            "obj": {"laptop": "artvip__small_appliances__laptop__computer_21",
                    "clutter": ["muffin_5NMRT24M78", "medicine_a03", "medicine_c01", "stationery_marker_alcohol_box_a01"]}}
    SEAT_Y = -0.355
    REGION = ((-0.26, 0.02), (-0.27, -0.06))   # clean work spot well left of initial laptop -> ZERO t=0 clipping!

    def _setup_away(self, sc, rng, assets, use_obj=True):
        """Reverse task generalization (G-Task / G-All): pack up the workspace!
        Laptop starts OPEN (-85.5 deg) ON the light grey desk mat; 4 desk items sit on the LEFT side of the table.
        Goal: close laptop lid flat -> slide closed laptop OFF the mat to the RIGHT -> place all 4 items ONTO the mat!"""
        cfg = self.SETS["obj" if use_obj else "dev"]
        sc.add_box("seat", (0.52, 0.04, 0.0045), (0.0, self.SEAT_Y, 0.00225), color=(0.1, 0.1, 0.12), collide=False)
        sc.add_box("work_mat", (0.28, 0.21, 0.0025), (-0.12, -0.165, 0.00125), color=(0.74, 0.77, 0.80), collide=False)
        xy = (float(rng.uniform(-0.125, -0.095)), float(rng.uniform(-0.170, -0.145)))
        self.laptop = sc.add("laptop", cfg["laptop"], assets[cfg["laptop"]],
                             xy=xy, yaw=float(rng.uniform(-5.0, 5.0)))
        self.lid = _revolutes(self.laptop)[0]
        lo, hi = self.lid["lowerLimit"], self.lid["upperLimit"]
        self.closed_v = 0.0
        self.open_v = lo if abs(lo) > abs(hi) else hi
        self.lbase = self.lid["body0"][0]
        self.lbase_up0 = _record_up_local_prim(sc.st, self.lbase)
        from pxr import UsdPhysics as _UP_h05a
        _jp_h05a = es.asset_patches.make_editable(sc.st, self.lid["path"])
        _drv_h05a = _UP_h05a.DriveAPI.Apply(_jp_h05a, "angular")
        _drv_h05a.CreateTypeAttr("force"); _drv_h05a.CreateStiffnessAttr(0.0); _drv_h05a.CreateTargetPositionAttr(0.0)
        _drv_h05a.CreateDampingAttr(420.0); _drv_h05a.CreateTargetVelocityAttr(0.0); _drv_h05a.CreateMaxForceAttr(1.2)
        _bp_h05a = es.asset_patches.make_editable(sc.st, self.lbase)
        _UP_h05a.MassAPI.Apply(_bp_h05a).CreateMassAttr(1.8)
        slide_m = es.material(sc.st, "/World/mats/h05_lap_slide_pack", 0.22, combine="min")
        es.bind_phys(sc.st.GetPrimAtPath(self.lbase), slide_m)
        es.set_joint_value(self.laptop, self.lid, self.open_v * 0.95)
        sc.app.update()
        lmn, lmx = self.laptop.aabb()
        sc.placed.append((lmn - np.array([0.025, 0.025, 0.0]), lmx + np.array([0.025, 0.025, 0.05])))
        # Place the 4 desk items neatly along the LEFT side of the table (zero clipping with laptop or mat!)
        left_slots = [(-0.34, -0.23), (-0.34, -0.11), (-0.34, 0.01), (-0.31, 0.13)]
        self.clutter = []
        for k, (aid, (sx, sy)) in enumerate(zip(cfg["clutter"], left_slots)):
            o = sc.add(f"c{k}", aid, assets[aid],
                       xy=(sx + float(rng.uniform(-0.010, 0.010)), sy + float(rng.uniform(-0.010, 0.010))),
                       yaw=float(rng.uniform(-35.0, 35.0)), check=False)
            self.clutter.append(o)

    def _facing(self, sc):
        org, _ = es.joint_frame_world(sc.st, self.lid)
        bc = _box_ctr(es.aabb(sc.st.GetPrimAtPath(self.lbase)))
        d = bc - org
        return math.degrees(math.atan2(d[1], d[0]))

    def _seat_heading(self, sc):
        seat = sc.frame.F(np.array([0.0, self.SEAT_Y]))
        c = _box_ctr(es.aabb(sc.st.GetPrimAtPath(self.lbase)))[:2]
        return math.degrees(math.atan2(seat[1] - c[1], seat[0] - c[0]))

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        if variant in ("task", "all"):
            return self._setup_away(sc, rng, assets, use_obj=(variant == "all"))
        cfg = self.SETS["obj" if variant == "obj" else "dev"]
        sc.add_box("seat", (0.52, 0.04, 0.0045), (0.0, self.SEAT_Y, 0.00225), color=(0.1, 0.1, 0.12), collide=False)
        sc.add_box("work_mat", (0.28, 0.21, 0.0025), (-0.12, -0.165, 0.00125), color=(0.74, 0.77, 0.80), collide=False)
        # Spawn closed laptop cleanly to the right of work_mat (x=0.21 -> left edge +0.04 vs work_mat right edge +0.02 -> ZERO clipping!)
        self.laptop = sc.add("laptop", cfg["laptop"], assets[cfg["laptop"]],
                             xy=(float(rng.uniform(0.17, 0.185)), float(rng.uniform(-0.06, -0.02))),
                             yaw=float(rng.uniform(-6, 6)))
        self.lid = _revolutes(self.laptop)[0]
        lo, hi = self.lid["lowerLimit"], self.lid["upperLimit"]
        # Verified by settled z (0.0 -> z=0.006 flat, -90.0 -> z=0.087 upright): 0.0 is CLOSED, -90.0 is OPEN!
        # Start closed/slightly ajar (-28 deg, abs=28 < 70 -> init_success=False) with damping so sliding does not slam lid shut!
        self.closed_v = 0.0
        self.open_v = lo if abs(lo) > abs(hi) else hi
        self.lbase = self.lid["body0"][0]
        self.lbase_up0 = _record_up_local_prim(sc.st, self.lbase)
        from pxr import UsdPhysics as _UP_h05
        _jp_h05 = es.asset_patches.make_editable(sc.st, self.lid["path"])
        _drv_h05 = _UP_h05.DriveAPI.Apply(_jp_h05, "angular")
        _drv_h05.CreateTypeAttr("force")
        _drv_h05.CreateStiffnessAttr(0.0)
        _drv_h05.CreateTargetPositionAttr(0.0)
        _drv_h05.CreateDampingAttr(650.0)
        _drv_h05.CreateTargetVelocityAttr(0.0)
        _drv_h05.CreateMaxForceAttr(1.6)
        _bp_h05 = es.asset_patches.make_editable(sc.st, self.lbase)
        _UP_h05.MassAPI.Apply(_bp_h05).CreateMassAttr(1.8)
        _slide_m = es.material(sc.st, "/World/mats/h05_lap_slide_dev", 0.22, combine="min")
        es.bind_phys(sc.st.GetPrimAtPath(self.lbase), _slide_m)
        es.set_joint_value(self.laptop, self.lid, self.open_v * 0.46)
        sc.app.update()
        lmn, lmx = self.laptop.aabb()
        sc.placed.append((lmn - np.array([0.03, 0.03, 0.0]), lmx + np.array([0.03, 0.03, 0.05])))
        self.clutter = [sc.add_random(f"c{k}", aid, assets[aid], rng, self.REGION, margin=0.014, tries=400) for k, aid in enumerate(cfg["clutter"])]

    def _lap_in_region(self, sc, pad=0.0):
        (x0, x1), (y0, y1) = self.REGION
        c = sc.frame.Finv(_box_ctr(es.aabb(sc.st.GetPrimAtPath(self.lbase)))[:2])
        return bool(x0 - pad < c[0] < x1 + pad and y0 - pad < c[1] < y1 + pad)

    def oracle(self, sc):
        g = sc.grippers["right"]
        if self.variant in ("task", "all"):
            # --- REVERSE TASK (Pack up workspace): 1. Close open lid flat -> 2. Slide closed laptop RIGHT off mat -> 3. Place 4 items ONTO mat ---
            q0 = es.yaw_quat(sc.frame.Fyaw(0.0))
            fwd = sc.frame.Fdir(np.array([0.0, 1.0]))
            rt = sc.frame.Fdir(np.array([1.0, 0.0]))
            # Step 1: Close the upright (-85 deg) laptop lid flat (0 deg) by sweeping from behind (+Y) forward (-Y) & down!
            for _cl in range(3):
                if abs(es.asset_patches.joint_value(sc.st, self.lid) - self.closed_v) <= 14.0:
                    break
                screen = self.lid["body1"][0]
                pts = es.mesh_points_world(sc.st, screen)
                lmn_b, lmx_b = es.aabb(sc.st.GetPrimAtPath(self.lbase))
                bc = (lmn_b[:2] + lmx_b[:2]) * 0.5
                s_top = pts[pts[:, 2] >= float(pts[:, 2].max()) - 0.015] if len(pts) else np.array([[bc[0], bc[1], 0.18]])
                st_xy = s_top[:, :2].mean(axis=0)
                z_hi = min(0.24, max(0.08, float(pts[:, 2].max()) - 0.025))
                p_bk = st_xy + fwd * 0.085
                p_md = bc - fwd * 0.015
                p_fr = bc - fwd * 0.045
                try:
                    g.close(25)
                    g.move(np.array([float(p_bk[0]), float(p_bk[1]), 0.32]), q0)
                    g.move(np.array([float(p_bk[0]), float(p_bk[1]), z_hi]), q0, speed=0.09)
                    g.move(np.array([float(p_md[0]), float(p_md[1]), max(0.065, z_hi * 0.55)]), q0, speed=0.055)
                    g.move(np.array([float(p_fr[0]), float(p_fr[1]), 0.026]), q0, speed=0.045)
                    g.move(np.array([float(bc[0]), float(bc[1]), 0.022]), q0, speed=0.040)
                    sc.step(14)
                    g.move(np.array([float(bc[0]), float(bc[1]), 0.30]), q0)
                except Exception as _ce:
                    print(f"   H05 pack close skip: {_ce}", flush=True)
                    g.move(np.array([float(g.tip()[0]), float(g.tip()[1]), 0.34]), q0)
                print(f"   H05 pack close pass {_cl}: lid={es.asset_patches.joint_value(sc.st, self.lid):.1f}", flush=True)
            # Step 2: Slide the closed flat laptop OFF work_mat to the RIGHT side of the table (target x = +0.18)!
            for _sl in range(8):
                lmn_b, lmx_b = es.aabb(sc.st.GetPrimAtPath(self.lbase))
                bc = (lmn_b[:2] + lmx_b[:2]) * 0.5
                lc = sc.frame.Finv(bc)
                print(f"   H05 pack slide {_sl}: lap_c={np.round(lc,3).tolist()} lid={es.asset_patches.joint_value(sc.st, self.lid):.1f}", flush=True)
                if float(lc[0]) >= 0.14:
                    break
                # Pinch front lip of closed flat laptop and drag cleanly RIGHT (+X) to x=+0.18!
                _pts_b = es.mesh_points_world(sc.st, self.lbase)
                _proj_b = (_pts_b[:, :2] - bc) @ fwd if len(_pts_b) else np.array([-0.08])
                _fr_xy = bc + fwd * (float(_proj_b.min()) + 0.010)
                _dx_s = min(0.14, 0.19 - float(lc[0]))
                _dy_s = max(-0.08, min(0.08, -0.06 - float(lc[1])))
                _dst_xy = _fr_xy + sc.frame.Fdir(np.array([_dx_s, _dy_s]))
                try:
                    g.open(width=0.055)
                    g.move(np.array([float(_fr_xy[0]), float(_fr_xy[1]), 0.30]), q0)
                    g.move(np.array([float(_fr_xy[0]), float(_fr_xy[1]), 0.005]), q0, speed=0.07)
                    g.close(82)
                    sc.step(14)
                    g.move(np.array([float(_dst_xy[0]), float(_dst_xy[1]), 0.007]), q0, speed=0.045)
                    g.open(width=0.070)
                    sc.step(10)
                    g.move(np.array([float(_dst_xy[0]), float(_dst_xy[1]), 0.30]), q0)
                except Exception as _se:
                    print(f"   H05 pack drag skip: {_se}", flush=True)
                    g.open(); g.move(np.array([float(g.tip()[0]), float(g.tip()[1]), 0.32]), q0)
            # Push fallback from -X if still < 0.12
            for _sp in range(4):
                lmn_b, lmx_b = es.aabb(sc.st.GetPrimAtPath(self.lbase))
                bc = (lmn_b[:2] + lmx_b[:2]) * 0.5
                lc = sc.frame.Finv(bc)
                if float(lc[0]) >= 0.12:
                    break
                fmn, fmx = self.laptop.aabb()
                fc = (fmn[:2] + fmx[:2]) * 0.5
                half = abs(rt[0]) * (fmx[0] - fmn[0]) * 0.5 + abs(rt[1]) * (fmx[1] - fmn[1]) * 0.5
                st_xy = fc - rt * (half + 0.045)
                en_xy = st_xy + rt * (min(0.14, 0.18 - float(lc[0])) + 0.055)
                try:
                    g.move(np.array([float(g.tip()[0]), float(g.tip()[1]), 0.34]))
                    es.push(g, np.array([float(st_xy[0]), float(st_xy[1]), 0.008]),
                            np.array([float(en_xy[0]), float(en_xy[1]), 0.008]),
                            yaw=math.degrees(math.atan2(rt[1], rt[0])), speed=0.048)
                except Exception:
                    pass
            # Gentle press if lid bounced > 14 deg during sliding
            if abs(es.asset_patches.joint_value(sc.st, self.lid) - self.closed_v) > 14.0:
                lmn_b, lmx_b = es.aabb(sc.st.GetPrimAtPath(self.lbase))
                bc = (lmn_b[:2] + lmx_b[:2]) * 0.5
                try:
                    g.close(25)
                    g.move(np.array([float(bc[0]), float(bc[1]), 0.25]), q0)
                    g.move(np.array([float(bc[0]), float(bc[1]), 0.022]), q0, speed=0.045)
                    sc.step(12)
                    g.move(np.array([float(bc[0]), float(bc[1]), 0.30]), q0)
                except Exception:
                    pass
            # Step 3: Pick & place ALL 4 items from the left side cleanly ONTO the cleared light grey desk mat!
            mat_spots = [(-0.20, -0.21), (-0.06, -0.21), (-0.20, -0.11), (-0.06, -0.11)]
            for o, s_ in zip(self.clutter, mat_spots):
                dst_w = sc.frame.F(np.array(s_))
                if es.pick(g, o) is not None:
                    es.place(g, o, dst_w, travel_z=0.35)
                else:
                    _oc = _ctr(o)
                    _u = dst_w - _oc[:2]
                    _un = float(np.linalg.norm(_u)) + 1e-6
                    _u = _u / _un
                    try:
                        es.push(g, np.array([*(_oc[:2] - _u * 0.055), max(0.022, float(_oc[2]))]),
                                np.array([*(dst_w), max(0.022, float(_oc[2]))]),
                                yaw=math.degrees(math.atan2(_u[1], _u[0])), speed=0.06)
                    except Exception:
                        pass
            return

        # --- DEV / G-SCENE / G-OBJ / G-EMB (Prepare workspace: clear 4 items left -> open laptop -> bring onto mat) ---
        spots = [(-0.34, -0.20), (-0.34, -0.08), (-0.33, 0.05), (-0.24, 0.12)]
        for o, s_ in zip(self.clutter, spots):
            if es.pick(g, o) is not None:
                es.place(g, o, sc.frame.F(np.array(s_)), travel_z=0.35)
            else:
                _oc = _ctr(o)
                _dst = sc.frame.F(np.array(s_))
                _u = _dst - _oc[:2]
                _un = float(np.linalg.norm(_u)) + 1e-6
                _u = _u / _un
                try:
                    es.push(g, np.array([*(_oc[:2] - _u * 0.055), max(0.025, float(_oc[2]))]),
                            np.array([*(_dst), max(0.025, float(_oc[2]))]),
                            yaw=math.degrees(math.atan2(_u[1], _u[0])), speed=0.06)
                except Exception:
                    pass
        def _open_lid_passes(n_passes=2):
            for _op in range(n_passes):
                if abs(es.asset_patches.joint_value(sc.st, self.lid) - self.closed_v) >= 76.0:
                    break
                screen = self.lid["body1"][0]
                pts = es.mesh_points_world(sc.st, screen)
                top = pts[pts[:, 2] > pts[:, 2].max() - 0.010]
                tip = top.mean(axis=0)
                tip[2] = float(pts[:, 2].max()) - 0.020
                tgt = self.open_v * 0.96
                org, ax = es.joint_frame_world(sc.st, self.lid)
                e_sign = 1.0 if tgt > es.asset_patches.joint_value(sc.st, self.lid) else -1.0
                up = es.rotate(es.quat_from_axis_angle(ax, e_sign * 5.0), tip - org)[2] > (tip - org)[2]
                g.move(np.array([float(g.tip()[0]), float(g.tip()[1]), 0.34]))
                try:
                    es.turn_joint_by_pinch(g, self.laptop, self.lid, tgt, tip, es.yaw_quat(sc.frame.Fyaw(0.0)),
                                           step_deg=4.5, tol=6.0, max_iter=24, sense=1.0 if up else -1.0, fixed_axis=True)
                except Exception as _e:
                    print(f"   H05 turn_pinch skip: {_e}", flush=True)
                g.move(np.array([float(g.tip()[0]), float(g.tip()[1]), 0.34]))
                sc.step(10)
                print(f"   H05 turn_pinch pass {_op}: lid={es.asset_patches.joint_value(sc.st, self.lid):.1f}", flush=True)
        print(f"   H05 pre_open lid={es.asset_patches.joint_value(sc.st, self.lid):.1f}", flush=True)
        _open_lid_passes(2)
        _goal_c = np.array([-0.12, -0.165], float)
        for _py in range(13):
            if self._lap_in_region(sc, pad=0.01):
                break
            _lmn1, _lmx1 = es.aabb(sc.st.GetPrimAtPath(self.lbase))
            _bc_b = (_lmn1[:2] + _lmx1[:2]) * 0.5
            _lc1 = sc.frame.Finv(_bc_b)
            _dc = _goal_c - _lc1
            _dn = float(np.linalg.norm(_dc))
            if _dn < 0.025:
                break
            _step_c = _dc * min(1.0, 0.14 / _dn)
            _step_w = sc.frame.Fdir(_step_c)
            _q0 = es.yaw_quat(sc.frame.Fyaw(0.0))
            _fwd = sc.frame.Fdir(np.array([0.0, 1.0]))
            _pts_b = es.mesh_points_world(sc.st, self.lbase)
            _proj_b = (_pts_b[:, :2] - _bc_b) @ _fwd if len(_pts_b) else np.array([-0.08])
            _fr_xy = _bc_b + _fwd * (float(_proj_b.min()) + 0.008)
            _dst_xy = _fr_xy + _step_w
            try:
                g.open(width=0.055)
                g.move(np.array([float(_fr_xy[0]), float(_fr_xy[1]), 0.30]), _q0)
                g.move(np.array([float(_fr_xy[0]), float(_fr_xy[1]), 0.005]), _q0, speed=0.07)
                g.close(78)
                sc.step(14)
                g.move(np.array([float(_dst_xy[0]), float(_dst_xy[1]), 0.008]), _q0, speed=0.042)
                g.open(width=0.070)
                sc.step(10)
                g.move(np.array([float(_dst_xy[0]), float(_dst_xy[1]), 0.30]), _q0)
            except Exception as _pe:
                print(f"   H05 front drag skip: {_pe}", flush=True)
                g.open(); g.move(np.array([float(g.tip()[0]), float(g.tip()[1]), 0.32]), _q0)
        _open_lid_passes(2)

    def _push_to_goal(self, sc, g, goal=(-0.06, -0.16), full_aabb=True):
        goal_c = np.asarray(goal, dtype=float)
        pad = 0.032 if es.Scene.ROBOT == "ur5e" else 0.025
        for it in range(16):
            lmn, lmx = es.aabb(sc.st.GetPrimAtPath(self.lbase))
            c_b = (lmn[:2] + lmx[:2]) / 2
            c_c = sc.frame.Finv(c_b)
            dc = goal_c - c_c
            if np.linalg.norm(dc) < 0.025:
                break
            axes = []
            if abs(dc[0]) > 0.025:
                axes.append((np.array([math.copysign(1.0, dc[0]), 0.0]), min(abs(dc[0]), 0.14)))
            if abs(dc[1]) > 0.025:
                axes.append((np.array([0.0, math.copysign(1.0, dc[1])]), min(abs(dc[1]), 0.12)))
            if not axes:
                break
            pushed = False
            for u_c, step in axes:
                u = sc.frame.Fdir(u_c)
                mn, mx = self.laptop.aabb() if full_aabb else (lmn, lmx)
                box_c = (mn[:2] + mx[:2]) / 2
                half = abs(u[0]) * (mx[0] - mn[0]) / 2 + abs(u[1]) * (mx[1] - mn[1]) / 2
                start_xy = box_c - u * (half + pad)
                s_c = sc.frame.Finv(start_xy)
                if abs(s_c[0]) > 0.60 or s_c[1] > 0.34 or s_c[1] < -0.42:
                    continue
                start = np.array([*start_xy, 0.006])
                end = np.array([*(start_xy + u * (pad + step + 0.035)), 0.006])
                g.move(np.array([g.tip()[0], g.tip()[1], 0.34]))
                try:
                    es.push(g, start, end, yaw=math.degrees(math.atan2(u[1], u[0])), speed=0.05)
                    pushed = True
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"   H05 push iter {it} failed: {str(e)[:80]}", flush=True)
                    g.move(np.array([g.tip()[0], g.tip()[1], 0.34]))
            if not pushed:
                break

    def check(self, sc):
        (x0, x1), (y0, y1) = self.REGION
        cc = [_canon_ctr(sc, o) for o in self.clutter]
        lmn_b, lmx_b = es.aabb(sc.st.GetPrimAtPath(self.lbase))
        l_w = _box_ctr((lmn_b, lmx_b))[:2]
        c = sc.frame.Finv(l_w)
        v = es.asset_patches.joint_value(sc.st, self.lid)
        lap_ok = bool(-0.015 <= float(lmn_b[2]) <= 0.028 and _is_upright_3d_prim(sc.st, self.lbase, self.lbase_up0, 0.90) and sc.table.contains(l_w, margin=-0.02))
        on_table = all(-0.005 <= float(o.aabb()[0][2]) <= 0.028 and sc.table.contains(_ctr(o)[:2], margin=-0.02) for o in self.clutter)
        lid_prim = self.lid["body1"][0] if self.lid.get("body1") else None
        g_clr = es.gripper_clear(sc, list(self.clutter) + [self.lbase] + ([lid_prim] if lid_prim else []))
        if self.variant in ("task", "all"):
            on_mat = [bool(x0 - 0.010 <= c_[0] <= x1 + 0.010 and y0 - 0.010 <= c_[1] <= y1 + 0.010 and es.gripper_clear(sc, [o_])) for c_, o_ in zip(cc, self.clutter)]
            lap_off = bool(float(c[0]) >= 0.10 and sc.table.contains(l_w, margin=-0.02) and g_clr)
            lid_closed = bool(abs(v - self.closed_v) <= 8.0 and g_clr)
            return _result(on_mat + [lap_off, lid_closed], [on_table, lap_ok], lid=round(float(v), 1), lap_c=[round(float(c[0]), 3), round(float(c[1]), 3)])
        clear = [bool(not (x0 < c_[0] < x1 and y0 < c_[1] < y1) and float(c_[0]) <= -0.06 and es.gripper_clear(sc, [o_])) for c_, o_ in zip(cc, self.clutter)]
        lap_in = bool(x0 - 0.024 < c[0] < x1 + 0.028 and y0 - 0.022 < c[1] < y1 + 0.028 and g_clr)
        opened = abs(v - self.closed_v) >= 70
        return _result(clear + [lap_in, opened], [on_table, lap_ok], lid=v)


# ---------------------------------------------------------------- H06
class RestoreFromPhoto:
    """H06: make the desk look like the photo (target layout recorded before three objects are moved)."""
    name = "H06_restore_photo"
    INSTRUCTION = {
        "dev": "Put the moved things back where they are in the photo, turned the same way, and leave the rest as it is.",
        "obj": "Put the moved things back where they are in the photo, turned the same way, and leave the rest as it is.",
        "task": "Put the moved things back where they are in the photo, turned the same way, including the ones that sit "
                "on the plate and on the board, and leave the rest as it is.",
        "all": "Put the moved things back where they are in the photo, turned the same way, including the ones that sit "
               "on the wooden plate and on the board, and leave the rest as it is."}
    # compact objects the Franka and UR5e pick and set down reliably (probe e2/fix_h06/probe1); dropped: mugs
    # (rim grasps only), medicine_b01/b02 (stuck between the fingers), round flat food (doughnut, bagel), banana (rolls
    # after settling), bread (too long for a steady pick), lemon (round: grasps slip, it rolls).
    # Env H06_POOL_DEV / H06_POOL_OBJ (comma lists) override them for probing.
    POOL = {"dev": ["toy_block_6MPL7NVFVU", "sausage_2H8HNDTZ0M", "food_produce_apple_c01", "medicine_c04", "medicine_c05", "medicine_c06"],
            "obj": ["muffin_5NMRT24M78", "stationery_marker_alcohol_box_a01", "medicine_a03", "medicine_c01", "medicine_c03", "stationery_marker_alcohol_violet_a01"]}
    # y up to 0.20: the far corners stay inside the Franka's reach ((0.31, 0.27) had no IK); y >= -0.22 keeps
    # objects clear of the arm's own base (a block set down at y -0.27 was flung off the table)
    REG = ((-0.36, 0.36), (-0.22, 0.20))
    MOVE_MIN = 0.12
    POS_TOL, YAW_TOL = 0.030, 16.0          # strict photo alignment check
    RETRY_POS, RETRY_YAW = 0.025, 15.0      # the oracle re-places an object that ends up farther off than this

    # task variant: the photo shows two stacked arrangements, a small item on a plate and one on a cutting board;
    # both small items and one free object are moved off. Plate and board stay put (they are part of the photo).
    # (A bowl was tried first: bottles and blocks tipped over on its curved inside, 2-4/12.)
    PLATE, BOARD = "dishware_plastic_smallPlate_a01", "cutting_board_SN9N14FW83"
    PLATE_XY, BOARD_XY = (-0.22, 0.08), (0.20, 0.06)

    def _pool(self, variant):
        env = os.environ.get("H06_POOL_" + ("OBJ" if variant == "obj" else "DEV"))
        return env.split(",") if env else self.POOL["obj" if variant == "obj" else "dev"]

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        self.nest = {}                # object index -> container object (task variant)
        if variant in ("task", "all"):
            return self._setup_nested(sc, rng, assets, all_mode=(variant == "all"))
        pool = self._pool(variant)
        ids = list(rng.choice(pool, size=5, replace=False))
        self.objs = [sc.add_random(f"o{k}", aid, assets[aid], rng, self.REG, margin=0.025, tries=200) for k, aid in enumerate(ids)]
        self.target = [(_ctr(o)[:2].copy(), self._yaw(o)) for o in self.objs]   # re-read after the settle
        self.target_z = [float(o.aabb()[0][2]) for o in self.objs]
        self.target_h = [float(o.aabb()[1][2] - o.aabb()[0][2]) for o in self.objs]
        self.target_up = [_record_up_local(o) for o in self.objs]
        self.moved = sorted(int(k) for k in rng.choice(len(self.objs), size=3, replace=False))
        # every object's photo footprint stays reserved (sc.placed keeps it, and the robot-base keep-outs), so
        # a moved object never ends up on another one's photo spot
        self._photo_xf = {k: _xf_get(self.objs[k]) for k in self.moved}   # authored pose in the photo (for photo())
        for k in self.moved:
            o = self.objs[k]
            placed_ok = False
            for margin, min_d, pad, tries in (
                (0.025, self.MOVE_MIN, 0.0, 200),
                (0.012, self.MOVE_MIN * 0.75, 0.04, 300),
                (0.004, 0.05, 0.06, 300),
            ):
                for _ in range(tries):
                    xy = (rng.uniform(self.REG[0][0] - pad, self.REG[0][1] + pad),
                          rng.uniform(self.REG[1][0] - pad, self.REG[1][1] + pad))
                    sc._pose(o, xy, float(rng.uniform(-180, 180)))
                    if np.linalg.norm(_ctr(o)[:2] - self.target[k][0]) < min_d:
                        continue
                    mn, mx = o.aabb()
                    if not any(mn[0] - margin < b[1][0] and mx[0] + margin > b[0][0] and mn[1] - margin < b[1][1] and mx[1] + margin > b[0][1]
                               for b in sc.placed):
                        sc.placed.append((mn, mx))
                        placed_ok = True
                        break
                if placed_ok:
                    break
            if not placed_ok:
                raise RuntimeError(f"layout: no free spot to move {o.name} to")

    def _setup_nested(self, sc, rng, assets, all_mode=False):
        """Plate and board at fixed canonical spots (the frame places and turns the whole layout), each with a
        small item resting on it in the photo; plus three free objects. Moved: both nested items and one
        free object, so the agent has to put things back onto the plate and onto the board."""
        pool = list(self.POOL["obj" if all_mode else "dev"])
        plate_id = "rw__wooden_plate" if all_mode else self.PLATE
        board_id = "cutting_board_K1NAWU4TGW" if all_mode else self.BOARD
        self.plate = sc.add("plate", plate_id, assets[plate_id],
                           xy=(self.PLATE_XY[0] + rng.uniform(-0.03, 0.03), self.PLATE_XY[1] + rng.uniform(-0.03, 0.03)), yaw=0.0)
        self.board = sc.add("board", board_id, assets[board_id],
                            xy=(self.BOARD_XY[0] + rng.uniform(-0.03, 0.03), self.BOARD_XY[1] + rng.uniform(-0.03, 0.03)),
                            yaw=float(rng.uniform(-20, 20)) + 90.0)
        # nested items: the small upright ones the arms carry and set down onto the plate / the board reliably
        small = ["medicine_a03", "medicine_c01", "medicine_c03"] if all_mode else ["toy_block_6MPL7NVFVU", "medicine_c04", "medicine_c05"]
        ids = list(rng.choice(small, size=2, replace=False))
        rest = [a for a in pool if a not in ids]
        ids += list(rng.choice(rest, size=3, replace=False))
        self.objs = []
        for k, aid in enumerate(ids):
            if k < 2:   # on the plate / on the board
                cont = self.plate if k == 0 else self.board
                cmn, cmx = cont.aabb()
                c = (cmn + cmx) / 2
                o = sc.add(f"o{k}", aid, assets[aid], xy=(float(c[0]), float(c[1])), world=True,
                           yaw=float(rng.uniform(-180, 180)), z=cmx[2] + 0.002, check=False)
                self.nest[k] = cont
            else:
                o = sc.add_random(f"o{k}", aid, assets[aid], rng, self.REG, margin=0.025, tries=200)
            self.objs.append(o)
        self.target = [(_ctr(o)[:2].copy(), self._yaw(o)) for o in self.objs]
        self.target_z = [float(o.aabb()[0][2]) for o in self.objs]
        self.target_h = [float(o.aabb()[1][2] - o.aabb()[0][2]) for o in self.objs]
        self.target_up = [_record_up_local(o) for o in self.objs]
        self.moved = [0, 1, 2 + int(rng.integers(0, 3))]
        self._photo_xf = {k: _xf_get(self.objs[k]) for k in self.moved}   # authored pose in the photo (for photo())
        for k in self.moved:
            o = self.objs[k]
            placed_ok = False
            for margin, min_d, pad, tries in (
                (0.025, self.MOVE_MIN, 0.0, 200),
                (0.012, self.MOVE_MIN * 0.75, 0.04, 300),
                (0.004, 0.05, 0.06, 300),
            ):
                for _ in range(tries):
                    xy = (rng.uniform(self.REG[0][0] - pad, self.REG[0][1] + pad),
                          rng.uniform(self.REG[1][0] - pad, self.REG[1][1] + pad))
                    sc._pose(o, xy, float(rng.uniform(-180, 180)))
                    if np.linalg.norm(_ctr(o)[:2] - self.target[k][0]) < min_d:
                        continue
                    mn, mx = o.aabb()
                    if not any(mn[0] - margin < b[1][0] and mx[0] + margin > b[0][0] and mn[1] - margin < b[1][1] and mx[1] + margin > b[0][1]
                               for b in sc.placed):
                        sc.placed.append((mn, mx))
                        placed_ok = True
                        break
                if placed_ok:
                    break
            if not placed_ok:
                raise RuntimeError(f"layout: no free spot to move {o.name} to")

    def apply_photo(self, sc):
        """Turn this build into the photo: the moved objects go back to their photo pose (authored, before
        sc.start()). The goal photo is rendered from a second build of the same seed with this applied, through
        the agent's top camera (agent_env.photo, render_scene RENDER_PHOTO=1). Not used for scoring."""
        for k in self.moved:
            _xf_set(self.objs[k], self._photo_xf[k])
        sc.app.update()

    def _on(self, k):
        """Nested relation of object k holds: its centre over the container's footprint (2 cm in) and its
        bottom resting on the container (above the table, below the container top + 3 cm)."""
        cont = self.nest[k]
        o = self.objs[k]
        cmn, cmx = cont.aabb()
        mn, mx = o.aabb()
        c = (mn + mx) / 2
        over = cmn[0] + 0.02 < c[0] < cmx[0] - 0.02 and cmn[1] + 0.02 < c[1] < cmx[1] - 0.02
        return bool(over and mn[2] > cmn[2] + 0.002 and mn[2] < cmx[2] + 0.03)

    def after_start(self, sc):
        """The photo poses are taken from the photo layout as it rests after the settle, so an object that
        shifts a few mm while settling does not count as moved (the photo shows it at rest). For moved objects
        the photo pose is the one they had before being moved (not physically present any more), kept as set."""
        for k, o in enumerate(self.objs):
            if k not in self.moved:
                self.target[k] = (_ctr(o)[:2].copy(), self._yaw(o))
                self.target_z[k] = float(o.aabb()[0][2])
                self.target_h[k] = float(o.aabb()[1][2] - o.aabb()[0][2])
                self.target_up[k] = _record_up_local(o)
        if self.variant in ("task", "all"):
            self.cont0 = {self.plate: _ctr(self.plate)[:2].copy(), self.board: _ctr(self.board)[:2].copy()}
            self.cont_up0 = {self.plate: _record_up_local(self.plate), self.board: _record_up_local(self.board)}

    @staticmethod
    def _yaw(o):
        """Yaw (deg) of the object's long horizontal axis from its mesh vertices; None if not elongated."""
        pts = es.mesh_points_world(o.scene.st, o.bodies[0] if len(o.bodies) == 1 else o.root)
        xy = pts[:, :2] - pts[:, :2].mean(axis=0)
        w, v = np.linalg.eigh(xy.T @ xy / max(len(xy), 1))
        if w[1] < (1.3 ** 2) * max(w[0], 1e-12):
            return None
        a = v[:, 1]
        return math.degrees(math.atan2(a[1], a[0]))

    def _err(self, k):
        """(position error m, yaw error deg or 0) of object k against its photo pose."""
        o = self.objs[k]
        xy, yw = self.target[k]
        d = float(np.linalg.norm(_ctr(o)[:2] - xy))
        if yw is None:
            return d, 0.0
        y = self._yaw(o)
        return d, (90.0 if y is None else abs((y - yw + 90) % 180 - 90))

    def oracle(self, sc):
        g = sc.grippers["right"]
        for k in self.moved:
            o = self.objs[k]
            tgt, ty = np.asarray(self.target[k][0], float), self.target[k][1]
            aim = tgt.copy()          # place goal, corrected by the error left by the previous try
            for attempt in range(3):
                d, dy = self._err(k)
                if attempt and d <= self.RETRY_POS and dy <= self.RETRY_YAW:
                    break
                if _ctr(o)[2] < -0.02:     # knocked off the table: nothing to recover
                    break
                try:
                    if es.pick(g, o) is None:
                        continue
                    # yaw of the object as it hangs in the hand now (it can turn while being lifted)
                    gy = math.degrees(2 * math.atan2(g.quat.GetImaginary()[2], g.quat.GetReal()))
                    y1 = self._yaw(o)
                    yaw = gy if (ty is None or y1 is None) else gy + ((ty - y1 + 90) % 180 - 90)
                    sz = 0.0
                    if k in self.nest:   # set it down onto the container's top face
                        cmn, cmx = self.nest[k].aabb()
                        sz = cmx[2]
                    if k in self.nest:   # onto a plate / board: lower slowly, open only as wide as needed
                        es.place(g, o, aim, support_z=sz, yaw=yaw, recenter=3, speed=0.08, clearance=0.006,
                                 release_width=0.06)
                    else:
                        es.place(g, o, aim, support_z=sz, yaw=yaw, recenter=2)
                except RuntimeError as e:  # an unreachable pose for this object: leave it, go on with the others
                    print(f"   H06 skip {o.name}: {str(e)[:80]}", flush=True)
                    g.open(30)
                    g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], 0.25)]))
                    break
                err = tgt - _ctr(o)[:2]
                if np.linalg.norm(err) < 0.06:
                    aim = aim + err
                if os.environ.get("EVOTABLE_VERBOSE"):
                    d, dy = self._err(k)
                    print(f"   H06 placed {o.name} {o.aid} try {attempt} err {d * 100:.1f} cm {dy:.0f} deg z {_ctr(o)[2]:.3f}", flush=True)

    def check(self, sc):
        sub = []
        for k, o in enumerate(self.objs):
            d, dy = self._err(k)
            omn_k, omx_k = o.aabb()
            z_ok = True if k in self.nest else (abs(float(omn_k[2]) - self.target_z[k]) <= 0.016)
            aid_k = getattr(o, "aid", "")
            is_roller = any(tok in aid_k for tok in ("sausage", "marker_alcohol_violet", "apple", "toy_block"))
            if is_roller:
                up_ok = abs(float(omx_k[2] - omn_k[2]) - self.target_h[k]) <= 0.022
            else:
                up_ok = _is_upright_3d(o, self.target_up[k], min_cos=0.86)
            ok = d <= self.POS_TOL and dy <= self.YAW_TOL and z_ok and up_ok and es.gripper_clear(sc, [o])
            if k in self.nest:   # task: the item must rest on the plate / on the board as in the photo
                ok = ok and self._on(k)
            if not ok and os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   H06 miss {o.name} {o.aid} {'moved' if k in self.moved else 'kept'} err {d * 100:.1f} cm {dy:.0f} deg", flush=True)
            sub.append(bool(ok))
        # moved objects must be restored (active); the untouched ones must stay put (passive)
        active = [sub[k] for k in range(len(sub)) if k in self.moved]
        passive = [sub[k] for k in range(len(sub)) if k not in self.moved]
        cont_up0 = getattr(self, "cont_up0", {})
        for cont, c0 in getattr(self, "cont0", {}).items():   # task: plate and board stay where they are, flat on table
            c_up = _is_upright_3d(cont, cont_up0[cont], min_cos=0.90) if cont in cont_up0 else True
            passive.append(bool(np.linalg.norm(_ctr(cont)[:2] - c0) <= self.POS_TOL and -0.015 <= float(cont.aabb()[0][2]) <= 0.025 and c_up))
        return _result(active, passive)


def _xf_get(o):
    """Authored (translate, rotate) of an object's root prim (XformCommonAPI), to restore a pose exactly."""
    from pxr import UsdGeom
    t, r, _, _, _ = UsdGeom.XformCommonAPI(o.prim).GetXformVectors(0)
    return (tuple(t), tuple(r))


def _xf_set(o, xf):
    from pxr import Gf, UsdGeom
    api = UsdGeom.XformCommonAPI(o.prim)
    api.SetTranslate(Gf.Vec3d(*xf[0]))
    api.SetRotate(Gf.Vec3f(*xf[1]))


# ---------------------------------------------------------------- H01
class LampOnBook:
    """H01: adjust the lamp head until its light falls onto the book.
    obj variant: a stand fan (no pan joint): turn the whole fan on the table until it blows at the seat."""
    name = "H01_lamp_on_book"
    INSTRUCTION = {
        "dev": "Adjust the desk lamp so that its light falls on the book.",
        "obj": "Adjust the desk lamp so that its light falls on the book.",
        "task": "Turn the fan so that it blows toward the seat (the dark strip near the front edge of the table).",
        "all": "Turn the table fan so that it blows toward the seat (the dark strip near the front edge of the table)."}
    FAN = "artvip__small_appliances__table_fan__electric_fan_11"
    SEAT = np.array([0.0, -0.355])   # 9.5 cm in from the front edge, clear of robot base footprint
    LAMPS = {"dev": ["001", "003", "004"], "obj": ["007", "008"]}
    BOOK = "book_open_a01"
    BOOK_INSET = 0.02
    MIN_HEAD_TURN = 8.0

    # ------------------------------------------------------------- obj: turn a fan toward the seat
    def _setup_fan(self, sc, rng, assets, all_mode=False):
        seat_col = (0.14, 0.24, 0.42) if all_mode else (0.1, 0.1, 0.12)
        sc.add_box("seat", (0.52, 0.04, 0.0045), (self.SEAT[0], self.SEAT[1], 0.00225), color=seat_col, collide=False)
        xy = (float(rng.uniform(-0.10, 0.10)), float(rng.uniform(0.04, 0.16)))
        self.fan = sc.add("fan", self.FAN, assets[self.FAN], xy=xy, yaw=0.0)
        if all_mode:
            # Visual appearance shift (unseen slate-copper finish) while preserving proven electric_fan_11 physics
            from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
            mat = UsdShade.Material.Define(sc.st, "/World/mats/h01_fan_all_look")
            sh = UsdShade.Shader.Define(sc.st, "/World/mats/h01_fan_all_look/shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.34, 0.42))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(self.fan.prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
        name = lambda b: b.split("/")[-1]  # noqa: E731
        self.cover = next((b for b in self.fan.bodies if name(b).startswith("E_cover")), self.fan.bodies[-1])
        self.base = next((b for b in self.fan.bodies if name(b).startswith("E_body")), self.fan.bodies[0])
        for j in _revolutes(self.fan):
            if j["body1"][0] == self.cover:
                es.set_joint_value(self.fan, j, 0.0)
        h0 = es.heading_of(sc.st, self.cover) - sc.frame.theta          # canonical blow heading at yaw 0
        to_seat = self.SEAT - np.asarray(xy)
        want = math.degrees(math.atan2(to_seat[1], to_seat[0]))
        off = float(rng.choice([-1.0, 1.0]) * rng.uniform(55.0, 150.0))
        sc._pose(self.fan, xy, want + off - h0)
        self.xy0 = None  # set in after_start, at the settled base
        print(f"   H01 fan: start error {off:+.1f} deg", flush=True)

    def _fan_heading(self, sc):
        return es.heading_of(sc.st, self.cover)

    def _fan_target(self, sc):
        seat = sc.frame.F(self.SEAT)
        c = self._fan_base_xy(sc)
        return math.degrees(math.atan2(seat[1] - c[1], seat[0] - c[0]))

    def _oracle_fan(self, sc):
        """Pinch one of the two solid pivot knobs on the sides of the fan cage (top-down, closing across the knob
        along the fan's blow axis) and swing the whole fan about its centre."""
        g = sc.grippers["right"]
        st = sc.st
        from pxr import Usd, UsdGeom
        use_alt_knob = False
        for attempt in range(4):
            knobs = []
            for p in Usd.PrimRange(st.GetPrimAtPath(self.cover)):
                if p.IsA(UsdGeom.Mesh):
                    mn, mx = es.aabb(p)
                    ext = mx - mn
                    if max(ext[0], ext[1]) < 0.06 and ext[2] < 0.03:   # the two small pivot knobs
                        knobs.append(((mn + mx) / 2, mn, mx))
            if not knobs:
                break
            # Prefer the nearer knob (proven to turn smoothly without dragging the fan); switch only if IK fails
            knobs.sort(key=lambda k: np.linalg.norm(k[0][:2] - g.tip()[:2]))
            c, mn, mx = knobs[1 % len(knobs)] if use_alt_knob else knobs[0]
            use_alt_knob = False
            # Robotiq 2F-85 (UR5e): its pads sweep down as they close and the tip is defined closed, so 4 mm below
            # the knob top is a 4 mm pinch that slips; aim at the knob's mid-height instead
            depth = 0.014 if es.Scene.ROBOT == "ur5e" else 0.004   # UR5e: 14 mm deep (mid-height slipped: 0/8 -> 5/10)
            tip = np.array([c[0], c[1], mx[2] - float(os.environ.get("H01_KNOB_DEPTH", depth))])
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   H01 fan knobs {[(np.round(k_[1], 3).tolist(), np.round(k_[2], 3).tolist()) for k_ in knobs]}", flush=True)
            h = math.radians(self._fan_heading(sc))
            yaw = math.degrees(math.atan2(-math.cos(h), math.sin(h))) + float(os.environ.get("H01_KNOB_YAW", 0.0))  # closing axis along the blow direction
            try:
                step_d = 8.0 if attempt < 2 else 6.0
                err = es.turn_free_by_pinch(g, lambda: self._fan_base_xy(sc), lambda: self._fan_heading(sc),
                                            self._fan_target(sc), tip, yaw, step_deg=step_d, tol=4.0, max_iter=36,
                                            label="fan", direction=0)
            except Exception as e:  # noqa: BLE001
                print(f"   H01 fan attempt {attempt} failed: {str(e)[:80]}", flush=True)
                use_alt_knob = True
                g.open(30)
                es.retreat(g, 0.45)
                continue
            if abs(err) < 8.0:
                break
        es.retreat(g, 0.45)

    def _check_fan(self, sc):
        err = _wrap180(self._fan_target(sc) - self._fan_heading(sc))
        m = np.array(es.world_mat(sc.st, self.base))
        upright = m[2, 2] / (np.linalg.norm(m[2, :3]) + 1e-9) >= math.cos(math.radians(15))
        xy0 = self.xy0 if self.xy0 is not None else self._fan_base_xy(sc)
        # turned roughly in place (base 38 x 35 cm; pivoting by a side knob shuffles it up to ~40 cm), not carried off; still on the table
        fmn, _ = self.fan.aabb()
        moved = float(np.linalg.norm(self._fan_base_xy(sc) - xy0)) <= 0.45 and sc.table.contains(self._fan_base_xy(sc)) and (-0.02 <= float(fmn[2]) <= 0.025)
        return _result([abs(err) <= 15.0], [bool(upright and moved)], aim_err=round(err, 1),
                       base_moved=round(float(np.linalg.norm(self._fan_base_xy(sc) - xy0)), 3),
                       tilt=round(math.degrees(math.acos(max(-1.0, min(1.0, m[2, 2] / (np.linalg.norm(m[2, :3]) + 1e-9))))), 1))

    def setup(self, sc, rng, variant, assets):
        from pxr import PhysxSchema, Usd

        self.variant = variant
        if variant in ("task", "all"):
            return self._setup_fan(sc, rng, assets, all_mode=(variant == "all"))
        self.reserved = list(sc.placed)   # robot base keep-outs (l2_run.py), before any task object
        lamp_id = str(rng.choice(self.LAMPS["obj" if variant == "obj" else "dev"]))
        aid = f"artvip__small_appliances__desk_lamp__desk_lamp{lamp_id}"
        self.lamp = sc.add("lamp", aid, assets[aid], xy=rng.uniform(-0.09, 0.09, 2),
                           yaw=float(rng.uniform(-180, 180)))
        light = next(p for p in Usd.PrimRange(self.lamp.prim, Usd.TraverseInstanceProxies())
                     if p.GetTypeName().endswith("Light"))
        self.light = str(light.GetPath())
        # Lamp 007's disk has its local -Z pointing away from the illuminated side.
        use_fixture_axis = lamp_id == "007" or light.GetTypeName() == "SphereLight"
        self.light_direction = str(light.GetParent().GetPath()) if use_fixture_axis else self.light
        owner = es.rigid_ancestor(sc.st, self.light)
        joints = _revolutes(self.lamp)
        self.head = next((jd for jd in joints if jd["body1"] and jd["body1"][0] == owner),
                         max(joints, key=lambda jd: jd["upperLimit"] - jd["lowerLimit"]))
        self.head_body = self.head["body1"][0]
        self.sense = es.joint_sense(self.lamp, self.head)
        # Counterbalance the head while keeping the hinge pushable and the existing damping in place.
        head_prim = es.asset_patches.make_editable(sc.st, self.head_body)
        PhysxSchema.PhysxRigidBodyAPI.Apply(head_prim).CreateDisableGravityAttr(True)

        self.book = sc.add("book", self.BOOK, assets[self.BOOK], xy=(0.55, -0.35), check=False)
        initial = target = position = yaw = None
        for _retry in range(12):
            try:
                initial, target, position, yaw = self._layout(sc, rng)
                break
            except RuntimeError:
                lamp_xy = (0.0, 0.0) if _retry >= 4 else tuple(float(v) for v in rng.uniform(-0.07, 0.07, 2))
                lamp_yaw = float(-180.0 + (_retry + 1) * 30.0)
                sc._pose(self.lamp, lamp_xy, lamp_yaw, world=False)
        if initial is None:
            raise RuntimeError("H01: no clear layout with the initial light off the book")
        es.set_joint_value(self.lamp, self.head, initial)
        sc._pose(self.book, position, yaw, world=True)
        self.target = target
        self.start_angle = initial
        self.book_xy0 = _ctr(self.book)[:2].copy()
        _lmn0, _lmx0 = self.lamp.aabb()
        self.lamp_h0 = float(_lmx0[2] - _lmn0[2])
        self.base_prim = min(self.lamp.bodies, key=lambda b: float(es.aabb(sc.st.GetPrimAtPath(b))[0][2])) if self.lamp.bodies else self.head["body0"][0]
        self.base_up0 = _record_up_local_prim(sc.st, self.base_prim)
        self.book_up0 = _record_up_local(self.book)
        print(f"   H01 lamp {lamp_id}: initial {initial:.1f}, target {target:.1f}, book {self.book_xy0}", flush=True)

    def _layout(self, sc, rng):
        lo, hi = self.head["lowerLimit"], self.head["upperLimit"]
        angles = np.linspace(lo + 8.0, hi - 8.0, 23)
        reference = es.asset_patches.joint_value(sc.st, self.head)
        spots = [self._spot(sc, angle - reference) for angle in angles]
        origin, axis = es.joint_frame_world(sc.st, self.head)
        head_center = _box_ctr(es.aabb(sc.st.GetPrimAtPath(self.head_body)))
        heights = [es.rotate(es.quat_from_axis_angle(axis, self.sense * (angle - reference)),
                             head_center - origin)[2] for angle in angles]

        # Prefer a downward push, then choose enough travel to clearly distinguish aiming from drift.
        pairs = [(i, j) for i in range(len(angles)) for j, spot in enumerate(spots)
                 if spot is not None and abs(angles[j] - angles[i]) >= 14.0]
        travel = rng.uniform(20.0, 26.0)
        pairs.sort(key=lambda ij: (heights[ij[1]] > heights[ij[0]],
                                   abs(abs(angles[ij[1]] - angles[ij[0]]) - travel)))
        boxes = [es.aabb(sc.st.GetPrimAtPath(body)) for body in self.lamp.bodies]
        yaw0 = float(rng.uniform(-180, 180))
        grid = (0, -0.5, 0.5, -1, 1)
        fractions = np.array(sorted(((x, y) for x in grid for y in grid), key=lambda xy: math.hypot(*xy)))
        for yaw in (yaw0, yaw0 + 90, yaw0 + 45, yaw0 - 45):
            sc._pose(self.book, (0.55, -0.35), yaw, world=True)
            center, half, axes = es.obb_obj(self.book)
            axes, half = self._horizontal_box(half, axes)
            bmn, bmx = self.book.aabb()
            bbox_center = (bmn[:2] + bmx[:2]) / 2
            bbox_half = (bmx[:2] - bmn[:2]) / 2
            offsets = fractions * (half - self.BOOK_INSET - 0.01)
            corner_sgn = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            obstacles = [(mn[:2], mx[:2]) for mn, mx in boxes
                         if mn[2] < bmx[2] + 0.01 and mx[2] > bmn[2] - 0.01]
            # regions reserved before setup (robot base keep-outs) are obstacles too, so the book is not put on a base
            obstacles += [(np.asarray(mn)[:2], np.asarray(mx)[:2]) for mn, mx in self.reserved]
            book_positions = {}
            for j, spot in enumerate(spots):
                if spot is None:
                    continue
                centers = spot + offsets @ axes.T
                xy = centers + (bbox_center - center[:2])
                clear = np.all([sc.table.contains(xy + bbox_half * sg, margin=0.015) for sg in corner_sgn], axis=0)
                for mn, mx in obstacles:
                    overlap = np.all((xy - bbox_half < mx + 0.01) & (xy + bbox_half > mn - 0.01), axis=1)
                    clear &= ~overlap
                book_positions[j] = (centers[clear], xy[clear])
            for i, j in pairs:
                centers, xy = book_positions[j]
                if spots[i] is None:
                    dark = np.ones(len(centers), dtype=bool)
                else:
                    dark = np.any(np.abs((spots[i] - centers) @ axes) >= half + 0.015, axis=1)
                if np.any(dark):
                    k = np.flatnonzero(dark)[0]
                    return angles[i], angles[j], xy[k], yaw
        raise RuntimeError("H01: no clear layout with the initial light off the book")

    @staticmethod
    def _horizontal_box(half, axes):
        horizontal = np.argsort(np.abs(axes[2]))[:2]
        return axes[:2, horizontal], half[horizontal]

    def _spot(self, sc, delta=0.0):
        """Intersect the emitter's beam with the tabletop, optionally rotating about the hinge."""
        position = np.array(es.world_mat(sc.st, self.light))[3, :3]
        direction = -np.array(es.world_mat(sc.st, self.light_direction))[2, :3]
        direction /= np.linalg.norm(direction)
        if delta:
            origin, axis = es.joint_frame_world(sc.st, self.head)
            rotation = es.quat_from_axis_angle(axis, self.sense * delta)
            position = origin + es.rotate(rotation, position - origin)
            direction = es.rotate(rotation, direction)
        if direction[2] >= -0.1:
            return None
        t = -position[2] / direction[2]
        return (position + t * direction)[:2] if 0 <= t <= 1.5 else None

    def _fan_base_xy(self, sc):
        """Centre of the fan's base frame (its footprint centre; does not swing when the fan turns in place)."""
        return np.array(es.world_mat(sc.st, self.base).ExtractTranslation())[:2]

    def after_start(self, sc):
        if self.variant in ("task", "all"):
            self.xy0 = self._fan_base_xy(sc)
            return
        self.start_angle = es.asset_patches.joint_value(sc.st, self.head)

    def _book_clearance(self, spot, box):
        if spot is None:
            return -np.inf
        center, half, axes = box
        horizontal, extents = self._horizontal_box(half, axes)
        return float(np.min(extents - np.abs((spot - center[:2]) @ horizontal)))

    def oracle(self, sc):
        if self.variant in ("task", "all"):
            return self._oracle_fan(sc)
        if es.Scene.ROBOT != "floating":
            # pushes from below need the hand flipped fingers-up, which an arm cannot do next to the lamp
            # without sweeping through it: arms use the pinch-and-swing route
            return self.oracle_alt(sc)
        g = sc.grippers["right"]
        angle = es.asset_patches.joint_value(sc.st, self.head)
        box = es.obb_obj(self.book)
        lo, hi = self.head["lowerLimit"], self.head["upperLimit"]
        candidates = [v for v in np.linspace(lo + 1.0, hi - 1.0, 39)
                      if abs(v - self.start_angle) >= self.MIN_HEAD_TURN + 3.0]
        target = max(candidates, key=lambda v: self._book_clearance(self._spot(sc, v - angle), box)
                     - 0.002 * abs(v - self.target))
        if os.environ.get("EVOTABLE_VERBOSE"):
            base = [b for b in self.lamp.bodies if b != self.head_body]
            bc = np.mean([_box_ctr(es.aabb(sc.st.GetPrimAtPath(b))) for b in base], axis=0)
            print(f"   H01 dbg start angle {angle:.1f} oracle target {target:.1f} (layout {self.target:.1f}) predicted clear {self._book_clearance(self._spot(sc, target - angle), box):.3f} base {np.round(bc, 3)} sense {self.sense}", flush=True)
        for _ in range(8):
            if self.check(sc)["success"]:
                break
            # Re-plan from the current geometry: a push can slide the lamp base, which moves the beam.
            box = es.obb_obj(self.book)
            target = max(candidates, key=lambda v: self._book_clearance(self._spot(sc, v - angle), box)
                         - 0.002 * abs(v - self.target))
            if abs(target - angle) < 1:
                break
            # Move in small stages so a push never slams the head into its limit or knocks the lamp over.
            step_target = angle + np.clip(target - angle, -8.0, 8.0)
            es.arc_push(g, self.lamp, self.head, step_target, self.sense, tol=1.0, max_iter=1, label="H01 ")
            angle = es.asset_patches.joint_value(sc.st, self.head)
            if os.environ.get("EVOTABLE_VERBOSE"):
                base = [b for b in self.lamp.bodies if b != self.head_body]
                bc = np.mean([_box_ctr(es.aabb(sc.st.GetPrimAtPath(b))) for b in base], axis=0)
                print(f"   H01 dbg target {target:.1f} angle {angle:.1f} base {np.round(bc, 3)} spot {self._spot(sc)} clear {self._book_clearance(self._spot(sc), es.obb_obj(self.book)):.3f}", flush=True)

    def _pinch_plan(self, sc):
        """Pinch point and hand yaw for the head as it is now: a band near the far end of the head, fingers
        from above closing across the bar."""
        org, ax = es.joint_frame_world(sc.st, self.head)
        pts = es.mesh_points_world(sc.st, self.head_body)
        rel = pts - org
        rel_perp = rel - np.outer(rel @ ax, ax)
        rad = np.linalg.norm(rel_perp, axis=1)
        u = rel_perp[np.argmax(rad)] / rad.max()
        along = rel_perp @ u
        band = pts[(along >= np.percentile(along, 70)) & (along <= np.percentile(along, 95))]
        c = band.mean(axis=0)
        bar = np.array([u[0], u[1], 0.0])
        bar = bar / (np.linalg.norm(bar) + 1e-9) if np.linalg.norm(bar) > 1e-6 else np.array([1.0, 0, 0])
        yaw = math.degrees(math.atan2(bar[1], bar[0]))  # palm Y (closing axis) perpendicular to the bar
        pinch_d = 0.016 if es.Scene.ROBOT == "ur5e" else 0.012
        return np.array([c[0], c[1], band[:, 2].max() - pinch_d]), yaw

    def oracle_alt(self, sc):
        if self.variant in ("task", "all"):
            return self._oracle_fan(sc)
        """Alternative scripted trajectory (same task constraints): pinch the head near its far end, across
        the bar, and swing the hand about the hinge in 2 degree steps, re-planning the target angle from
        the current geometry. A pinch cannot land on the wrong side of the head the way a push can.
        The pinch point is planned only after the hand has arrived above the lamp and the head has
        settled (a head that droops to its limit during the transit moves the bar by 1-2 cm)."""
        g = sc.grippers["right"]
        lo, hi = self.head["lowerLimit"], self.head["upperLimit"]
        candidates = [v for v in np.linspace(lo + 1.0, hi - 1.0, 39)
                      if abs(v - self.start_angle) >= self.MIN_HEAD_TURN + 3.0]
        sc.step(720)  # the tall lamps keep settling for ~2.5 s after the start; moving earlier can topple them
        safe_z = sc.top_z() + 0.10
        tip, yaw = self._pinch_plan(sc)
        g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], safe_z)]))
        g.move(np.array([tip[0], tip[1], max(g.tip()[2], safe_z)]), es.yaw_quat(yaw))
        for attempt in range(5):
            sc.step(240)  # let the head settle, then plan from where it really is
            if self.check(sc)["success"]:
                break
            tip, yaw = self._pinch_plan(sc)
            g.move(np.array([tip[0], tip[1], max(g.tip()[2], safe_z)]), es.yaw_quat(yaw))
            angle = es.asset_patches.joint_value(sc.st, self.head)
            box = es.obb_obj(self.book)
            target = max(candidates, key=lambda v: self._book_clearance(self._spot(sc, v - angle), box)
                         - 0.002 * abs(v - self.target))
            if abs(target - angle) < 1:
                break
            step_d = 2.0 if attempt < 2 else 1.5
            es.turn_joint_by_pinch(g, self.lamp, self.head, target, tip, es.yaw_quat(yaw), step_deg=step_d, tol=1.2,
                                   max_iter=45, sense=self.sense)
            g.move(np.array([g.tip()[0], g.tip()[1], max(g.tip()[2], safe_z)]))
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   H01 alt angle {es.asset_patches.joint_value(sc.st, self.head):.1f} target {target:.1f} spot {self._spot(sc)}", flush=True)

    def check(self, sc):
        if self.variant in ("task", "all"):
            return self._check_fan(sc)
        spot = self._spot(sc)
        angle = es.asset_patches.joint_value(sc.st, self.head)
        turned = abs(angle - self.start_angle)
        on = self._book_clearance(spot, es.obb_obj(self.book)) >= self.BOOK_INSET
        unmoved = bool(np.linalg.norm(_ctr(self.book)[:2] - self.book_xy0) <= 0.03 and -0.015 <= float(self.book.aabb()[0][2]) <= 0.022 and _is_upright_3d(self.book, self.book_up0, min_cos=0.92))
        lmn, lmx = self.lamp.aabb()
        lamp_h = float(lmx[2] - lmn[2])
        lamp_upright = bool(_is_upright_3d_prim(sc.st, self.base_prim, self.base_up0, 0.90) and -0.02 <= float(lmn[2]) <= 0.025 and sc.table.contains(_ctr(self.lamp)[:2], margin=-0.02))
        return _result([on and turned >= self.MIN_HEAD_TURN], [unmoved, lamp_upright],
                       spot_on_book=bool(on), lamp_upright=lamp_upright, lamp_h=round(lamp_h, 3),
                       head_angle=round(angle, 3), head_motion_deg=round(turned, 3))


def Gf_rot(m):
    from pxr import Gf
    r = Gf.Matrix4d(m).RemoveScaleShear().ExtractRotationMatrix()
    return [[r[i][j] for i in range(3)] for j in range(3)]  # columns are local axes in world


# ---------------------------------------------------------------- D2
class NotebookFromStack:
    """D2: get the bottom notebook out without toppling the stack (one hand blocks the stack).
    obj variant: a cutting board under a plate, a bowl and a small dish (round, sliding, top-heavy pile)."""
    name = "D2_notebook_from_stack"
    dual = True
    INSTRUCTION = {
        "dev": "Get the bottom notebook out from under that stack without knocking the stack over.",
        "obj": "Get the cutting board out from under that stack of notebooks without knocking the stack over.",
        "task": "Get the bottom notebook out from under that stack without knocking the stack over, and leave it "
                "lying on the grey mat.",
        "all": "Get the cutting board out from under that stack of notebooks without knocking the stack over, "
               "and leave it lying on the grey mat."}
    MAT = (0.30, 0.26)        # task: the grey mat (x, y size), right of and in front of the stack
    # board under a plate with a bowl on it (two dishes: a 4-high pile tipped on half the seeds)
    DISHES = ["cutting_board_K1NAWU4TGW", "dishware_plastic_bigPlate_a01", "kitchenware_bowl_b01"]
    OBJ_BOARD = "cutting_board_SN9N14FW83"   # G-Obj: 15 x 23 x 1.2 cm board under the three notebooks

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        self.obj_board = False
        ids = ["misc_notebook_a02", "misc_notebook_a01", "misc_notebook_a03", "misc_notebook_a04"]
        if variant in ("obj", "all") and os.environ.get("D2_OBJ_MODE", "board_notebooks") == "board_notebooks":
            # G-Obj / G-All: a different thing to slide out (a 15 x 23 cm cutting board) from under the notebook stack;
            # same operation and same check as Dev (or + mat for G-All), so the notebook mechanics below apply unchanged
            ids = [self.OBJ_BOARD] + ids[1:]
            self.variant = "task" if variant == "all" else "dev"
            self.obj_board = True
        elif variant == "obj":
            return self._setup_dishes(sc, rng, assets)
        # stack pose: within both arms' reach (the left hand holds the stack's front edge, the right drags the
        # bottom notebook toward the robot); turned at most 6 deg
        x, y = rng.uniform(-0.12, 0.02), rng.uniform(0.07, 0.12)
        yaw = float(rng.uniform(-6, 6))
        self.stack = []
        z = 0.0005
        for k, aid in enumerate(ids):
            # the bottom notebook sticks out 8.5 cm toward the robot: room for a real gripper's fingers (X5/YAM
            # closed fingertips are 6-7.6 cm across) on its exposed lip
            dy = -0.085 if k == 0 else rng.uniform(-0.01, 0.01)
            yk = yaw + (90.0 if aid == self.OBJ_BOARD else 0.0)   # the board's 23 cm side across, like the notebooks
            o = sc.add(f"n{k}", aid, assets[aid], xy=(x, y + dy), yaw=yk, z=z)
            mn, mx = o.aabb()
            z = mx[2] + 0.003
            self.stack.append(o)
        self.target = self.stack[0]
        self.upper0 = [_ctr(o).copy() for o in self.stack[1:]]
        self.fwd = sc.frame.Fdir(np.array([0.0, -1.0, 0.0]))
        self.mat_c = None
        if variant in ("task", "all"):   # G-Task / G-All: the pulled item must end up on a mat right of the stack (new goal)
            # right of where the pulled notebook ends (about 27 cm in front of the stack): pushing it there along
            # +x keeps it clear of the stack, so "on the mat" and "out" do not fight each other
            self.mat_c = np.array([x + float(os.environ.get("D2_MAT_DX", 0.30)), y - float(os.environ.get("D2_MAT_DY", 0.27))])
            sc.add_box("mat", (self.MAT[0], self.MAT[1], 0.002), (self.mat_c[0], self.mat_c[1], 0.001),
                       color=(0.45, 0.45, 0.47), collide=False, yaw=yaw)
        # the bottom notebook has a glossy plastic cover: it slides on the desk and under the others (mu 0.3, "min"
        # combine), while rubber fingertips ("max" combine) still grip it; the paper notebooks above keep their grip
        cover = es.material(sc.st, "/World/objs/notebookCoverMat", float(os.environ.get("D2_COVER_MU", 0.3)), combine="min")
        from pxr import Usd as _U, UsdPhysics as _P
        for o in self.stack[:1] if not os.environ.get("D2_COVER_ALL") else self.stack:
            for p_ in _U.PrimRange(sc.st.GetPrimAtPath(o.root), _U.TraverseInstanceProxies()):
                if p_.HasAPI(_P.CollisionAPI) and not p_.IsInstanceProxy():
                    es.bind_phys(p_, cover)
            es.bind_phys(sc.st.GetPrimAtPath(o.root), cover)
        if os.environ.get("D2_CONTACTS"):
            from pxr import PhysxSchema
            for b in [b_ for o_ in self.stack for b_ in o_.bodies] + ([str(sc.table_prim.GetPath())] if hasattr(sc, "table_prim") else []):
                api = PhysxSchema.PhysxContactReportAPI.Apply(sc.st.GetPrimAtPath(b))
                api.CreateThresholdAttr(0.0)

    def _contacts_begin(self, sc):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        acc = {}

        def cb(headers, data):
            for h in headers:
                a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)); a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
                def nm(a):
                    if "robot_" in a:
                        return a.split("/World/")[-1].replace("/robot/", ":").split("/")[0] + ":" + a.split("/")[-1]
                    if "/objs/" in a:
                        return a.split("/objs/")[-1].split("/")[0]
                    return a.split("/")[-1]
                key = tuple(sorted((nm(a0), nm(a1))))
                for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    c = data[k]
                    imp = np.array([c.impulse[0], c.impulse[1], c.impulse[2]])
                    n = np.array([c.normal[0], c.normal[1], c.normal[2]])
                    e = acc.setdefault(key, [0.0, 0.0, 0])
                    e[0] += abs(imp @ n); e[1] += float(np.linalg.norm(imp - (imp @ n) * n)); e[2] += 1
        self._csub = get_physx_simulation_interface().subscribe_contact_report_events(cb)
        self._cacc = acc
        self._ct0 = sc.t

    def _contacts_end(self, sc, tag):
        dt = max(1, sc.t - self._ct0) * es.DT
        self._csub = None
        for k, (nimp, timp, cnt) in sorted(self._cacc.items(), key=lambda kv: -kv[1][0]):
            if not any("robot_" in x for x in k) and not os.environ.get("D2_CONTACTS_ALL"):
                continue
            print(f"   D2 contacts {tag}: {k} normal {nimp / dt:7.1f} N  tangential {timp / dt:7.1f} N  ({cnt} pts)", flush=True)

    def _gloss(self, sc, objs):
        """Glossy contact material (mu D2_COVER_MU, "min" combine) on objs: slides on the desk and under what it
        carries, while the rubber fingertips ("max" combine) still grip it."""
        cover = es.material(sc.st, "/World/objs/notebookCoverMat", float(os.environ.get("D2_COVER_MU", 0.3)), combine="min")
        from pxr import Usd as _U, UsdPhysics as _P
        for o in objs:
            for p_ in _U.PrimRange(sc.st.GetPrimAtPath(o.root), _U.TraverseInstanceProxies()):
                if p_.HasAPI(_P.CollisionAPI) and not p_.IsInstanceProxy():
                    es.bind_phys(p_, cover)
            es.bind_phys(sc.st.GetPrimAtPath(o.root), cover)

    def _setup_dishes(self, sc, rng, assets):
        dy_ = float(os.environ.get("D2_OBJ_DY", 0.0))   # the whole pile nearer the robot (arm reach for the hold)
        x, y = rng.uniform(-0.16, 0.04), rng.uniform(0.04, 0.12) + dy_
        yaw = float(rng.uniform(-12, 12))
        dishes = list(self.DISHES)
        if os.environ.get("D2_OBJ_DISHES", "bowl") == "plates":   # big plate + small plate: the big plate's rim stays free
            dishes = [self.DISHES[0], "dishware_plastic_bigPlate_a01", "dishware_plastic_smallPlate_a01"]
        elif os.environ.get("D2_OBJ_DISHES") == "small2":   # 15 x 23 cm board under two stacked 10 cm plates
            dishes = ["cutting_board_SN9N14FW83", "dishware_plastic_smallPlate_a01", "dishware_plastic_smallPlate_a01"]
        # D2_OBJ_BOARD_YAW=90: the board turned so its short (21 cm) side lies along the pull, as the notebooks do
        board = sc.add("n0", dishes[0], assets[dishes[0]], xy=(x, y), yaw=yaw + float(os.environ.get("D2_OBJ_BOARD_YAW", 0.0)), z=0.0005)
        self.stack = [board]
        z = board.aabb()[1][2] + 0.002
        # the dishes sit toward the back of the board, so a 10+ cm lip of the board sticks out in front
        c = np.array([x, y]) + np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))]) * float(os.environ.get("D2_OBJ_BACK", 0.06))
        for k, aid in enumerate(dishes[1:], start=1):
            jit = rng.uniform(-0.006, 0.006, 2)
            o = sc.add(f"n{k}", aid, assets[aid], xy=c + jit, yaw=float(rng.uniform(-180, 180)), z=z)
            z = o.aabb()[1][2] + 0.002
            self.stack.append(o)
        self.target = self.stack[0]
        self.upper0 = [_ctr(o).copy() for o in self.stack[1:]]
        self.fwd = sc.frame.Fdir(np.array([0.0, -1.0, 0.0]))
        if os.environ.get("D2_OBJ_GLOSS", "0") == "1":   # a varnished board, as the Dev notebook's glossy cover
            self._gloss(sc, [board])

    def _dishes_intact(self, sc):
        """The pile is still a pile: each dish over the one below (centres within 4 cm, higher), and the pile
        has not been dragged along by more than 8 cm."""
        cs = [_ctr(o) for o in self.stack[1:]]
        # dishes nest (a bowl sits inside the plate), so compare centres and tops, not bottoms
        tops = [o.aabb()[1][2] for o in self.stack[1:]]
        piled = all(np.linalg.norm(cs[k + 1][:2] - cs[k][:2]) <= 0.04 and cs[k + 1][2] > cs[k][2] + 0.003
                    and tops[k + 1] >= tops[k] - 0.005 for k in range(len(cs) - 1))
        moved = max(np.linalg.norm(c[:2] - c0[:2]) for c, c0 in zip(cs, self.upper0)) <= 0.08
        return bool(piled and moved)

    def _front(self, o):
        """Oriented box of a notebook: centre, half sizes, and its horizontal front axis (toward the
        layout's canonical -y, i.e. toward the robot when the scene does not rotate the layout)."""
        c, half, axes = es.obb_obj(o)
        fw = self.fwd  # world direction of canonical -y
        horiz = sorted(range(3), key=lambda k: abs(axes[2, k]))[:2]
        k = max(horiz, key=lambda i: abs(axes[:2, i] @ fw[:2]))
        f = axes[:, k] * (1.0 if axes[:2, k] @ fw[:2] > 0 else -1.0)
        f[2] = 0
        f /= np.linalg.norm(f)
        o.half_side = half[[i for i in horiz if i != k][0]]
        return c, half[k], f

    def oracle(self, sc):
        R, L = sc.grippers["right"], sc.grippers["left"]
        tc, th, f = self._front(self.target)
        fronts = [self._front(o) for o in self.stack[1:]]
        uc, uh, _ = max(fronts, key=lambda t: t[0] @ f + t[1])  # the upper notebook that sticks out most
        if self.variant == "obj":  # round dishes: block the plate (lowest dish) at its front-most mesh point
            pts = np.concatenate([es.mesh_points_world(sc.st, b) for b in self.stack[1].bodies])
            k_ = int(np.argmax(pts[:, :2] @ f[:2]))
            uc, uh = pts[k_].copy(), 0.0
            for o_ in self.stack[1:]:
                pp = np.concatenate([es.mesh_points_world(sc.st, b) for b in o_.bodies])
                mn_, mx_ = o_.aabb()
                print(f"   D2 dish {o_.name} aabb {np.round(mn_, 3)} {np.round(mx_, 3)} mesh {np.round(pp.min(0), 3)} {np.round(pp.max(0), 3)} n={len(pp)}", flush=True)
        tmn, tmx = self.target.aabb()
        side = np.array([-f[1], f[0], 0.0])
        # left hand: open fingertips (two contacts ~9.5 cm apart) 3 mm above the bottom notebook, against the
        # front face of the stack, so the stack can neither slide nor turn about a single contact
        L.open(30)
        yaw = math.degrees(math.atan2(-side[0], side[1]))  # fingers spread along the face
        # real arms: the two hands must not touch, so block left of centre and press near the lip's right end
        arms_ = es.Scene.ROBOT != "floating"
        block = uc + f * (uh + 0.012) - (side * float(os.environ.get("D2_BLOCK_LEFT", 0.02)) if arms_ and self.variant != "obj" else 0.0)
        block[2] = tmx[2] + (0.007 if self.variant == "obj" else (0.008 if arms_ else 0.003))  # clear the sliding one
        hold = os.environ.get("D2_HOLD", "top" if arms_ and self.variant != "obj" else "face")
        if hold == "side":
            # real arms: pinch the upper notebooks together from their left side (fingers point in along +side,
            # closing vertically across the three), so they are held as one without pressing down on the bottom one
            umn = np.min([o.aabb()[0] for o in self.stack[1:]], axis=0)
            umx = np.max([o.aabb()[1] for o in self.stack[1:]], axis=0)
            uc_ = (umn + umx) / 2
            corners_ = np.array([[umn[0], umn[1]], [umx[0], umx[1]], [umn[0], umx[1]], [umx[0], umn[1]]])
            lat_s = float(min(corners_ @ side[:2]))     # the stack's left edge along `side`
            depth_in = float(os.environ.get("D2_SIDE_IN", 0.03))
            hold_pt = uc_ - side * ((uc_[:2] @ side[:2]) - lat_s - depth_in)
            hold_pt = hold_pt + f * float(os.environ.get("D2_SIDE_FWD", 0.0))
            hold_pt[2] = (umn[2] + umx[2]) / 2
            hq = es.side_pinch_quat(side)
            L.open(30, width=(umx[2] - umn[2]) + 0.02)
            if os.environ.get("D2_CONTACTS"):
                self._contacts_begin(sc)
            L.move(hold_pt - side * 0.10 + np.array([0, 0, 0.03]), hq)
            L.move(hold_pt - side * 0.06, hq)
            L.move(hold_pt, hq, speed=0.04)
            L.close()
            if os.environ.get("D2_CONTACTS"):
                self._contacts_end(sc, "side-hold approach")
            block = hold_pt
            if os.environ.get("EVOTABLE_VERBOSE"):
                arm_l = getattr(L, "active", L)
                fin = np.round(arm_l.finger_positions(), 4).tolist() if getattr(arm_l, "art", None) is not None else None
                print(f"   D2 side hold cmd {np.round(hold_pt, 3)} got {np.round(L.tip(), 3)} fingers {fin} stack z {umn[2]:.3f}-{umx[2]:.3f}", flush=True)
        elif arms_ and self.variant != "obj" and hold == "top":
            # real arms: hold the stack down from above (closed fingertips pressed onto the top notebook, a little
            # behind its centre), so it can neither slide nor turn while the bottom one is pulled out
            top = self.stack[-1]
            tc_top, th_top, _ = self._front(top)
            hc = tc_top + f * (th_top - float(os.environ.get("D2_HOLD_INSET", 0.035)))   # near its front edge (reachable)
            hc = hc - side * float(os.environ.get("D2_HOLD_LAT", 0.05))                   # 5 cm left of centre: clear of the right hand
            hz = top.aabb()[1][2]
            base_yaw = math.degrees(math.atan2(-f[0], f[1]))
            L.close(30)
            hq = es.yaw_quat(base_yaw)
            for cand_yaw in (base_yaw, base_yaw + 180.0, 0.0, 90.0, -90.0):
                hq_try = es.yaw_quat(cand_yaw)
                try:
                    L.move(np.array([hc[0], hc[1], hz + 0.05]), hq_try)
                    hq = hq_try
                    break
                except Exception:
                    continue
            L.move(np.array([hc[0], hc[1], hz + 0.004]), hq, speed=0.03)
            # light hold: soften the arm, then aim a few mm into the stack (impedance-style, a few N)
            L.set_compliance(float(os.environ.get("D2_HOLD_K", 0.1)))
            L.move(np.array([hc[0], hc[1], hz - float(os.environ.get("D2_HOLD_DEPTH", 0.010))]), hq, speed=0.03)
            block = np.array([hc[0], hc[1], hz])
        elif hold == "plate":
            # real arms, dishes: closed fingertips pressed softly onto the big plate's free rim, between its front edge
            # and the small plate, left of the board's centre line (clear of the right hand); impedance-style
            plate = self.stack[1] if os.environ.get("D2_PLATE_TOP", "0") != "1" else self.stack[-1]
            pp = np.concatenate([es.mesh_points_world(sc.st, b) for b in plate.bodies])
            fr = pp[int(np.argmax(pp[:, :2] @ f[:2]))]
            hc = fr - f * float(os.environ.get("D2_PLATE_IN", 0.022)) - side * float(os.environ.get("D2_PLATE_LAT", 0.03))
            if os.environ.get("D2_PLATE_TOP", "0") == "1":   # the top dish's centre (its flat well), a little left
                hc = _ctr(plate) - side * float(os.environ.get("D2_PLATE_LAT", 0.01))
            near = pp[np.linalg.norm(pp[:, :2] - hc[:2], axis=1) < 0.015]
            hz = float(near[:, 2].max()) if len(near) else float(plate.aabb()[1][2])
            hq = es.yaw_quat(math.degrees(math.atan2(-f[0], f[1])))
            L.close(30)
            L.move(np.array([hc[0], hc[1], hz + 0.05]), hq)
            L.move(np.array([hc[0], hc[1], hz + 0.004]), hq, speed=0.03)
            L.set_compliance(float(os.environ.get("D2_HOLD_K", 0.1)))
            L.move(np.array([hc[0], hc[1], hz - float(os.environ.get("D2_HOLD_DEPTH", 0.010))]), hq, speed=0.03)
            block = np.array([hc[0], hc[1], hz])
        elif hold == "face" and not os.environ.get("D2_NOBLOCK"):
            L.move(block + np.array([0, 0, 0.10]), es.yaw_quat(yaw))
            L.move(block, es.yaw_quat(yaw), speed=0.04)
        # right hand: press down on the exposed lip near its right end and drag it out. "compliant": the
        # lower finger presses with a capped drive force (palm parked past the side edge); "kin": closed
        # fingertips pushed 1.5 mm into the lip by the kinematic palm.
        # arms: the finger force drive cannot do the floating hand's compliant press; press with closed
        # fingertips held 2.5 mm into the lip by the (stiff, position-controlled) arm
        mode = os.environ.get("D2_PRESS", "kin" if arms_ and self.variant != "obj" else "compliant")
        kin_depth = 0.0015 if es.Scene.ROBOT == "floating" else float(os.environ.get("D2_KIN_DEPTH", 0.015))
        hs = self.target.half_side

        def lip_point():
            tc_, th_, _ = self._front(self.target)
            if self.variant == "obj":  # the board's top: measured from its mesh where the finger lands
                p_ = tc_ + f * (th_ - float(os.environ.get("D2_LIP", 0.09))) + side * 0.03
                pts_ = es.mesh_points_world(sc.st, self.target.bodies[0])
                near = pts_[np.linalg.norm(pts_[:, :2] - p_[:2], axis=1) < 0.02]
                p_[2] = float(near[:, 2].max()) if len(near) else self.target.aabb()[1][2]
                if mode == "kin":   # arms press from above with closed fingertips: on the board's top face (the
                    # sparse mesh can give a mid-edge vertex near the press point, below the top)
                    p_[2] = max(p_[2], float(self.target.aabb()[1][2]))
                return p_
            inset = float(os.environ.get("D2_LIP_INSET", 0.025))   # arms: fingers overhang the front edge, clear of the upper stack
            # arms: press 2 cm right of the notebook's centre line (close to its centre, so the pull turns it little)
            lat_off = float(os.environ["D2_PRESS_LAT"]) if os.environ.get("D2_PRESS_LAT") else (
                (0.0 if self.obj_board else 0.02) if arms_ else 0.03)   # the wider board turns if pressed off-centre
            p_ = tc_ + f * (th_ - inset) + side * lat_off
            p_[2] = self.target.aabb()[1][2]
            return p_

        def press(approach):
            p_ = lip_point()
            if mode == "compliant":
                # arms: fingers point left (palm to the right of the lip), so the right hand's body stays clear of
                # the left hand blocking the stack
                return R.press(p_, -side if arms_ else side,
                               force=float(os.environ.get("D2_FORCE", 45.0)) if self.variant == "obj" else 25.0,
                               approach=approach)
            # closing axis along the lip (arms: the fingers' narrower 6 cm side then lies across the lip's depth)
            q_ = es.yaw_quat(math.degrees(math.atan2(-side[0], side[1]) if arms_ else math.atan2(-f[0], f[1]))
                             + float(os.environ.get("D2_KIN_YAW", 90.0 if arms_ else 0.0)))
            pitch = float(os.environ.get("D2_KIN_PITCH", 0.0))   # fingers lean so more of the finger lies on the lip
            if pitch:
                q_ = q_ * es.quat_from_axis_angle((0, 1, 0), pitch)
            if os.environ.get("D2_KIN_OPEN"):
                R.open(30, width=float(os.environ["D2_KIN_OPEN"]))
            else:
                R.close(30)
            p_[2] -= kin_depth
            R.move(p_ + np.array([0, 0, approach]), q_)
            R.move(p_, q_, speed=0.02)
            return p_, q_

        tip, q = press(0.06)
        if os.environ.get("D2_SNAP"):
            tmn_, tmx_ = self.target.aabb()
            _snap(sc, os.environ["D2_SNAP"], tip + np.array([0.30, -0.30, 0.20]), tip)
            print(f"   D2 snap: tip {np.round(R.tip(), 4)} target aabb {np.round(tmn_, 4)} {np.round(tmx_, 4)} lip {np.round(lip_point(), 4)}", flush=True)
        print(f"   D2 mode={mode} block={np.round(block,3)} lip={np.round(tip,3)} target={np.round(_ctr(self.target),3)} f={np.round(f,2)}", flush=True)
        if os.environ.get("EVOTABLE_VERBOSE") and sc.st.GetPrimAtPath(f"{R.root}/fingerL"):
            tmn_, tmx_ = self.target.aabb()
            fl = np.array(es.world_mat(sc.st, f"{R.root}/fingerL").ExtractTranslation())
            fr = np.array(es.world_mat(sc.st, f"{R.root}/fingerR").ExtractTranslation())
            print(f"   D2 press fingers L {np.round(fl,3)} R {np.round(fr,3)} target aabb {np.round(tmn_,3)} {np.round(tmx_,3)} lip_pt {np.round(lip_point(),3)} side {np.round(side,2)}", flush=True)
            sc.step(60)
            print(f"   D2 after settle fingers L {np.round(np.array(es.world_mat(sc.st, f'{R.root}/fingerL').ExtractTranslation()),3)} R {np.round(np.array(es.world_mat(sc.st, f'{R.root}/fingerR').ExtractTranslation()),3)}", flush=True)
        for _ in range(8 if arms_ else (5 if self.variant == "obj" else 3)):
            # stroke of 10 cm, but the hand stays 8+ cm in front of the arm bases (canonical y >= -0.30)
            nxt = R.tip() + f * 0.10
            room = sc.frame.Finv(nxt[:2])[1] + 0.30
            if room < 0:
                fy = sc.frame.Finv_dir(f[:2])[1]
                nxt = R.tip() + f * max(0.0, 0.10 - room / min(fy, -1e-3))
            t0_ = R.tip().copy()
            if os.environ.get("D2_CONTACTS"):
                self._contacts_begin(sc)
            if os.environ.get("EVOTABLE_VERBOSE"):
                arm_ = getattr(R, "active", R)
                if getattr(arm_, "art", None) is not None:
                    print(f"   D2 pre-stroke tip z {R.tip()[2]:.4f} target top {self.target.aabb()[1][2]:.4f} efforts "
                          f"{np.round(arm_.art.get_measured_joint_efforts()[arm_.i_arm], 1)} jerr "
                          f"{np.round(np.degrees(arm_.art.get_joint_positions()[arm_.i_arm] - arm_.q_target), 2)}", flush=True)
            R.move(nxt, q, speed=0.03)
            if os.environ.get("D2_CONTACTS"):
                self._contacts_end(sc, "stroke")
                print(f"   D2 upper after stroke: {[np.round(_ctr(o)[:2], 3).tolist() for o in self.stack[1:]]} "
                      f"R tip {np.round(R.tip(), 3)} L tip {np.round(L.tip(), 3)}", flush=True)
            if os.environ.get("EVOTABLE_VERBOSE"):
                arm_ = getattr(R, "active", R)
                print(f"   D2 stroke cmd {np.round(nxt - t0_, 3)} got {np.round(R.tip() - t0_, 3)} arm {getattr(arm_, 'name', '-')} "
                      f"tilt {getattr(getattr(arm_, 'kin', None), 'last_tilt', None)} target {np.round(_ctr(self.target), 3)} "
                      f"line_fail {getattr(arm_, 'line_fail', None)} line_dev {getattr(arm_, 'line_dev', 0):.3f}", flush=True)
            if self.check(sc)["subgoals"][0]:
                break
            if mode == "compliant":
                R.release_press()
            R.move(R.tip() + np.array([0, 0, 0.04]), q)
            tip, q = press(0.03)
        if mode == "compliant":
            R.release_press()
        print(f"   D2 after drag target={np.round(_ctr(self.target),3)} upper={[np.round(_ctr(o)[:2],3).tolist() for o in self.stack[1:]]}", flush=True)
        # let go: right hand up first, then the left hand lifts off slowly while still soft, and only then stiffens
        R.move(R.tip() + np.array([0, 0, 0.08]))
        sc.step(30)
        L.move(L.tip() + np.array([0, 0, 0.06]), speed=0.02)
        sc.step(30)
        if hasattr(L, "set_compliance"):
            L.set_compliance(1.0)
        L.move(L.tip() + np.array([0, 0, 0.06]), speed=0.05)
        if self.mat_c is not None:
            if os.environ.get("D2_MAT_MODE", "push") == "push":
                self._push_to_mat(sc, R)
            else:
                self._drag_to_mat(sc, R)
        if os.environ.get("EVOTABLE_VERBOSE"):
            sc.step(120)
            tmn_, tmx_ = _canon_aabb(sc, self.target)
            yaw_of = lambda o: math.degrees(math.atan2(*np.array(es.world_mat(sc.st, o.bodies[0]))[0, :2][::-1]))  # noqa: E731
            print(f"   D2 yaws target {yaw_of(self.target):.1f} upper {[round(yaw_of(o), 1) for o in self.stack[1:]]}", flush=True)
            print(f"   D2 after release target box y {tmn_[1]:.3f}..{tmx_[1]:.3f} x {tmn_[0]:.3f}..{tmx_[0]:.3f} "
                  f"upper boxes {[np.round(np.r_[_canon_aabb(sc, o)[0][:2], _canon_aabb(sc, o)[1][:2]], 3).tolist() for o in self.stack[1:]]} "
                  f"upper ctr z {[round(float(_ctr(o)[2]), 3) for o in self.stack[1:]]} upper0 {[np.round(c[:2], 3).tolist() for c in self.upper0]} "
                  f"check {self.check(sc)}", flush=True)

    def _push_to_mat(self, sc, R):
        """task: push the freed notebook sideways by its edge with the closed fingertips (it lies on its glossy
        cover and slides), in up to 4 pushes, until its centre is over the mat."""
        for _ in range(4):
            c = _canon_ctr(sc, self.target)[:2]
            d = self.mat_c - c
            dist = float(np.linalg.norm(d))
            if dist < 0.03:
                break
            u = sc.frame.Fdir(np.array([d[0], d[1], 0.0]) / dist)
            u[2] = 0
            u /= np.linalg.norm(u) + 1e-9
            cw = _ctr(self.target)
            mn, mx = self.target.aabb()
            half = abs(u[0]) * (mx[0] - mn[0]) / 2 + abs(u[1]) * (mx[1] - mn[1]) / 2
            start = np.array([*(cw[:2] - u[:2] * (half + 0.03)), 0.005])
            end = start.copy()
            end[:2] = start[:2] + u[:2] * dist
            es.push(R, start, end, yaw=math.degrees(math.atan2(u[1], u[0])), speed=0.05)
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   D2 task push: notebook canon {np.round(_canon_ctr(sc, self.target)[:2], 3)} mat {np.round(self.mat_c, 3)}", flush=True)
        es.retreat(R, 0.35)

    def _drag_to_mat(self, sc, R):
        """task: press the freed notebook from above with the closed fingertips at its centre and drag it,
        in strokes, until its centre is over the mat."""
        q = None
        for _ in range(6):
            c = _canon_ctr(sc, self.target)[:2]
            d = self.mat_c - c
            if np.linalg.norm(d) < 0.03:
                break
            p_ = _ctr(self.target).copy()
            p_[2] = self.target.aabb()[1][2] - float(os.environ.get("D2_KIN_DEPTH", 0.015))
            dw = sc.frame.Fdir(np.array([d[0], d[1], 0.0]))
            dw[2] = 0
            dw /= np.linalg.norm(dw) + 1e-9
            # closing axis across the drag (the fingers' wide side pushes), fingers closed
            q = es.yaw_quat(math.degrees(math.atan2(dw[1], dw[0])))
            R.close(30)
            R.move(p_ + np.array([0, 0, 0.05]), q)
            R.move(p_, q, speed=0.02)
            step = min(0.10, float(np.linalg.norm(d)) + 0.005)
            R.move(R.tip() + dw * step, q, speed=0.03)
            R.move(R.tip() + np.array([0, 0, 0.06]), q)
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   D2 task drag: notebook canon {np.round(_canon_ctr(sc, self.target)[:2], 3)} mat {np.round(self.mat_c, 3)}", flush=True)
        es.retreat(R, 0.35)

    def check(self, sc):
        tmn, tmx = _canon_aabb(sc, self.target)
        smn = np.min([_canon_aabb(sc, o)[0] for o in self.stack[1:]], axis=0)
        smx = np.max([_canon_aabb(sc, o)[1] for o in self.stack[1:]], axis=0)
        tmn_w, tmx_w = self.target.aabb()
        target_on_table = bool(-0.005 <= float(tmn_w[2]) <= 0.020 and float(tmx_w[2] - tmn_w[2]) <= 0.042 and sc.table.contains(_ctr(self.target)[:2], margin=-0.01))
        g_clr = es.gripper_clear(sc, [self.target] + list(self.stack[1:]))
        out = bool(target_on_table and g_clr and (tmx[1] < smn[1] + 0.01 or tmn[1] > smx[1] - 0.01 or tmx[0] < smn[0] + 0.01 or tmn[0] > smx[0] - 0.01))
        cs = [_ctr(o) for o in self.stack[1:]]
        u_flat = all(float(o.aabb()[1][2] - o.aabb()[0][2]) <= 0.040 for o in self.stack[1:])
        u_bot_ok = bool(-0.005 <= float(self.stack[1].aabb()[0][2]) <= 0.022)
        u_order = all(0.004 < (cs[k + 1][2] - cs[k][2]) <= 0.045 for k in range(len(cs) - 1))
        stacked = bool(u_flat and u_bot_ok and u_order and all(c[2] > 0.004 + 0.009 * k for k, c in enumerate(cs)))
        aligned = all(np.linalg.norm(cs[k + 1][:2] - cs[k][:2]) <= 0.028 for k in range(len(cs) - 1))
        moved = max(np.linalg.norm(c[:2] - c0[:2]) for c, c0 in zip(cs, self.upper0)) <= 0.055
        intact = stacked and aligned and moved
        if self.variant == "obj":
            intact = self._dishes_intact(sc)
        if getattr(self, "mat_c", None) is not None:   # task: on the mat (centre within the mat, 2 cm inset)
            c = _canon_ctr(sc, self.target)[:2]
            on_mat = bool(target_on_table and np.all(np.abs(c - self.mat_c) <= np.array(self.MAT) / 2 - 0.02))
            return _result([out, on_mat], [intact], stacked=bool(stacked), aligned=bool(aligned), moved_ok=bool(moved))
        return _result([out], [intact], stacked=bool(stacked), aligned=bool(aligned), moved_ok=bool(moved))


TASKS.update({t.name: t for t in (UnfoldBasket, ChildSafety, LaptopSpace, RestoreFromPhoto, LampOnBook, NotebookFromStack)})


# ---------------------------------------------------------------- D1
class CartonTakeOut:
    """D1: take the item out of the carton, set it on the mat, then close all four flaps."""
    name = "D1_carton_take_out"
    dual = True
    INSTRUCTION = {
        "dev": "Take the toy block out of the cardboard box, put it on the blue mat, then close all four flaps of the box.",
        "obj": "Take the medicine pack out of the cardboard box, put it on the blue mat, then close all four flaps of the box.",
        "task": "Put the toy block from the blue mat into the cardboard box, then close all four flaps of the box."}
    # Shallow cartons: in the 22.5 cm deep carton_8 the dual arms could not reach the floor (the forearm rests on
    # the near wall's top edge with the fingertips still 14 cm up). dev: carton_9 (22 x 22 x 12 cm) + the toy
    # block standing (10.5 cm, top just under the rim); obj: carton_10 (22 x 11 x 8 cm) + a medicine pack on its side.
    SETS = {"dev": (os.environ.get("D1_DEV_BOX", "artvip__household_items__cardboard_box__carton_9"), "toy_block_6MPL7NVFVU"),
            "obj": (os.environ.get("D1_OBJ_BOX", "artvip__household_items__cardboard_box__carton_10"),
                    os.environ.get("D1_OBJ_ITEM", "medicine_c03"))}
    # obj item: a 13 cm medicine pack lying flat (the 15 cm medicine_b03 bottle stood taller than carton_9 and
    # held its flaps open; 8 cm across, it was also too wide for the X5's fingers)
    LYING = set()     # obj: the 13.4 cm pack stands upright (taller than carton_10's 8.4 cm walls)
    INSERT_H = {"dev": float(os.environ.get("D1_INSERT_H", 0.06)), "obj": float(os.environ.get("D1_INSERT_H_OBJ", 0.03))}
    # obj carton: carton_9 (22 x 22 x 12 cm, as in BENCHMARK_PLAN_v5); carton_4 (41 x 35 x 28 cm) put its far
    # flaps out of the dual arms' reach

    def setup(self, sc, rng, variant, assets):
        is_obj = variant in ("obj", "all")
        is_task = variant in ("task", "all")
        box, item = self.SETS["obj" if is_obj else "dev"]
        # carton centred between the arms, as near as the base keep-outs allow: the far flaps must be
        # reachable from above by the short dual arms (X5 / YAM reach ends near y = +0.1 at flap height)
        bx = [float(v) for v in os.environ.get("D1_BOX", "-0.03,0.03,-0.11,-0.07").split(",")]   # x0,x1,y0,y1
        self.box = sc.add("box", box, assets[box], xy=(rng.uniform(bx[0], bx[1]), rng.uniform(bx[2], bx[3])),
                          yaw=float(rng.uniform(-15, 15)))
        self.flaps = _revolutes(self.box)
        # flaps stand 55-75 deg open (leaning in over the opening), so each is closed by a push from above
        # inside the carton's footprint; flaps folded out past vertical need a push from behind the far wall
        fo = [float(v) for v in os.environ.get("D1_FLAPS", "0.55,0.68").split(",")]   # 66-82 deg: near vertical
        self.order = carton_open(sc, self.box, self.flaps, rng, lo=fo[0], hi=fo[1])
        # the near and side flaps stand near vertical (closed by pushes from outside, on the robot's side); the far
        # flap stands only 55-75 deg open, leaning in over the opening, so it too is closed from above inside
        # the carton's footprint: behind the far wall is out of the dual arms' reach
        ff = [float(v) for v in os.environ.get("D1_FAR_FLAP", "0.55,0.65").split(",")]
        bc = np.mean(self.box.flap_closed_ctr, axis=0)
        far = max(range(len(self.flaps)), key=lambda i: sc.frame.Finv(self.box.flap_closed_ctr[i][:2])[1]
                  - sc.frame.Finv(bc[:2])[1])
        got = es.set_joint_value(self.box, self.flaps[far], _far_limit(self.flaps[far]) * rng.uniform(ff[0], ff[1]))
        print(f"   far flap {self.flaps[far]['name'][-8:]} -> {got:.1f}", flush=True)
        bmn, bmx = self.box.aabb()
        c = np.mean(self.box.flap_closed_ctr, axis=0)   # the carton body's centre (the open flaps skew its aabb)
        up = (90.0, 0.0, float(sc.frame.Fyaw(0.0))) if item in self.LYING else None
        self.into = is_task   # G-Task / G-All (reverse): the item starts on the mat and goes into the carton
        # the dual arms' fingertips do not reach the carton floor: the dev block stands on a 6 cm insert (a
        # filler block inside the carton) so its top is above the rim; the obj pack is taller than the walls
        ih = 0.0 if self.into else self.INSERT_H.get("obj" if is_obj else "dev", 0.0)
        floor = bmn[2] + 0.004
        if ih > 0:
            sc.add_box("insert", (0.10, 0.10, ih), (c[0], c[1], floor + ih / 2), color=(0.72, 0.62, 0.45),
                       dynamic=True, mass=0.3, world=True)
        self.item = sc.add("item", item, assets[item], xy=(c[0], c[1]), yaw=0.0, z=floor + ih + 0.008, world=True,
                           upright=up)
        print(f"   D1 item {item} at {np.round(_ctr(self.item), 3)} size {np.round(self.item.aabb()[1] - self.item.aabb()[0], 3)}",
              flush=True)
        # lying flat, the pack is 1.6 cm high: too low for a top-down pinch from above the carton walls (the
        # fingertips reach the floor only with the hand's wrist below the rim); stand it on its 3.3 cm side
        if item in self.LYING and os.environ.get("D1_ITEM_SIDE", "0") == "1":
            sc._pose(self.item, (c[0], c[1]), 0.0, z=bmn[2] + 0.012, upright=(0.0, 90.0, float(sc.frame.Fyaw(0.0))),
                     world=True)
        mc = [float(v) for v in os.environ.get("D1_MAT", "-0.38,-0.22").split(",")]
        self.mat_c = np.array(mc)      # canonical; in the left arm's reach, clear of the open flaps
        sc.add_box("mat", (0.14, 0.14, 0.003), (self.mat_c[0], self.mat_c[1], 0.0015), color=(0.25, 0.45, 0.7))
        if self.into:
            sc._pose(self.item, tuple(self.mat_c), float(rng.uniform(-30, 30)), z=0.004)

    def _oracle_into(self, sc, arms):
        """task: pick the item from the mat (arm nearer the mat), drop it into the carton from just above the
        rim, then close the flaps as in dev."""
        g = arms[_arm_for(sc, arms, _ctr(self.item)[:2])] if len(arms) > 1 else sc.grippers["right"]
        c = np.mean(self.box.flap_closed_ctr, axis=0)
        rim = float(getattr(self.box, "rim_z", self.box.aabb()[0][2] + 0.1))
        for _ in range(2):
            got = None
            try:
                got = es.pick(g, self.item, lift=0.30, tries=6)
            except Exception as e:  # noqa: BLE001
                print(f"   pick item failed: {str(e)[:90]}", flush=True)
            if got is None:
                break
            try:
                es.place(g, self.item, (c[0], c[1]), support_z=rim + 0.02, clearance=0.0)
            except Exception as e:  # noqa: BLE001
                print(f"   place item failed: {str(e)[:90]}", flush=True)
            if _inside(self.item, self.box.aabb(), top_margin=0.0):
                break
        if len(arms) > 1:
            g.park()

    def oracle(self, sc):
        R = sc.grippers["right"]
        arms = {n: sc.grippers[n] for n in ("right", "left") if n in sc.grippers}
        if self.into:
            self._oracle_into(sc, arms)
            carton_close(sc, R, self.box, self.flaps, self.order, arms=arms if len(arms) > 1 else None)
            return
        mat_w = sc.frame.F(self.mat_c)
        # pick with the arm nearer the item, hand it to the mat's arm only if needed (one arm usually reaches both)
        item_w = _ctr(self.item)[:2]
        g = arms[_arm_for(sc, arms, item_w)] if len(arms) > 1 else R
        got = None
        box0 = _ctr(self.box)
        for _ in range(2):
            # fingers close along the carton's long axis (canonical x): across it they straddle the item and
            # catch the near/far walls, so the arm lifts the whole carton
            ctr = _ctr(self.item)
            opts = []
            top_i = self.item.aabb()[1][2]
            rim = float(getattr(self.box, "rim_z", top_i))
            tz = max(rim + 0.005, top_i - 0.035)      # pinch the part above the rim: fingers never enter the carton
            for yw in (0.0, 90.0):
                opts.append((f"inbox{int(yw)}", np.array([ctr[0], ctr[1], tz]), float(sc.frame.Fyaw(yw))))
            try:
                got = es.pick(g, self.item, lift=0.30, tries=2, options=opts)
            except Exception as e:  # noqa: BLE001
                print(f"   pick item failed: {str(e)[:90]}", flush=True)
            if got is not None and np.linalg.norm(_ctr(self.box) - box0) > 0.03:
                # the fingers caught a carton wall and lifted the carton with the item: put it back down
                print(f"   pick item lifted the carton ({np.round(_ctr(self.box) - box0, 3)}): lowering it", flush=True)
                g.move(g.tip() - np.array([0, 0, 0.30 - 0.01]), speed=0.08)
                g.open()
                g.move(g.tip() + np.array([0, 0, 0.12]))
                got = None
            if got is not None:
                break
            if len(arms) > 1:   # try the other arm
                g.park()
                g = [a for a in arms.values() if a is not g][0]
        if got is not None and g is not arms.get(_arm_for(sc, arms, mat_w), g):
            # the item was picked by the arm far from the mat (out of its reach, the arm is blocked low over the
            # table): put it down on the table between the arms, re-pick it with the mat's arm
            mid = sc.frame.F(np.array([-0.16, -0.18]))
            try:
                es.place(g, self.item, mid, support_z=0.0)
                g.park()
                g = arms[_arm_for(sc, arms, mat_w)]
                got = es.pick(g, self.item, tries=6)
            except Exception as e:  # noqa: BLE001
                print(f"   hand-over failed: {str(e)[:90]}", flush=True)
                got = None
        if got is not None:
            try:
                es.place(g, self.item, mat_w, support_z=0.003)
            except Exception as e:  # noqa: BLE001
                print(f"   place item failed: {str(e)[:90]}", flush=True)
        if len(arms) > 1:
            g.park()
        carton_close(sc, R, self.box, self.flaps, self.order, arms=arms if len(arms) > 1 else None)

    def check(self, sc):
        if self.into:
            ins = _inside(self.item, self.box.aabb(), top_margin=0.0)
            return _result([ins] + carton_closed(sc, self.flaps),
                           flaps=[round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.flaps])
        c = _canon_ctr(sc, self.item)     # mat centre is canonical (rotated rooms)
        on_mat = bool(abs(c[0] - self.mat_c[0]) < 0.07 and abs(c[1] - self.mat_c[1]) < 0.07 and c[2] < 0.15)
        closed = carton_closed(sc, self.flaps)
        return _result([on_mat] + closed, flaps=[round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.flaps])


# ---------------------------------------------------------------- D4
class PackAndLatch:
    """D4: Bilateral mechanical latching — hold the container lid steady with one hand while snapping both
    side latches shut (dev/obj) or flipping both latches open (task/all) without unseating the lid."""
    name = "D4_pack_and_latch"
    dual = True
    INSTRUCTION = {
        "dev": "Hold the lid of the sterilising container steady and snap both side latches shut without shifting the lid.",
        "obj": "Hold the lid of the rotated container steady and snap both side latches shut without shifting the lid.",
        "task": "Hold the lid of the sterilising container steady and flip both side latches open (at least 40 degrees) without shifting the lid.",
        "all": "Hold the lid of the rotated container steady and flip both side latches open (at least 40 degrees) without shifting the lid.",
    }

    def setup(self, sc, rng, variant, assets):
        is_obj = variant in ("obj", "all")
        self.unlatch = variant in ("task", "all")
        cid = "container_system_sterilising_a02"
        yaw = float(rng.uniform(70, 110)) if is_obj else float(rng.uniform(-20, 20))
        self.box = sc.add("box", cid, assets[cid], xy=(float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.03, 0.00))),
                          yaw=yaw)
        self.lid_body = [b for b in self.box.bodies if "lid" in b.split("/")[-1]][0]
        self.locks = [j for j in _revolutes(self.box) if "lock" in j["name"]]
        lmn, lmx = es.aabb(sc.st.GetPrimAtPath(self.lid_body))
        self.lid_seat = (lmn + lmx) / 2
        self.sense = {}
        for j in self.locks:
            self.sense[j["path"]] = es.joint_sense(self.box, j)
            if self.unlatch:
                es.set_joint_value(self.box, j, 0.0)  # start latched closed
            else:
                es.set_joint_value(self.box, j, _far_limit(j) * float(rng.uniform(0.45, 0.6)))  # latches flipped open

    def oracle(self, sc):
        from l2_tasks_v5 import _body_ctr, _swing_revolute
        R, L = sc.grippers["right"], sc.grippers["left"]
        lmn, lmx = es.aabb(sc.st.GetPrimAtPath(self.lid_body))
        hold = np.array([(lmn[0] + lmx[0]) / 2, (lmn[1] + lmx[1]) / 2, lmx[2] - 0.001])
        # Symmetric bimanual latching: L holds lid while R operates +X latch, then R holds lid while L operates -X latch!
        for j in self.locks:
            cj, _, _ = _body_ctr(sc, j["body1"])
            act_arm, hold_arm = (R, L) if float(cj[0]) >= 0.0 else (L, R)
            tgt = _far_limit(j) * 0.65 if self.unlatch else 0.0
            hold_arm.close(30)
            hold_arm.move(hold + np.array([0, 0, 0.08]))
            hold_arm.move(hold, speed=0.04)
            _swing_revolute(sc, act_arm, self.box, j, tgt, self.sense[j["path"]], tol=10.0)
            hold_arm.move(hold + np.array([0, 0, 0.09]))
            hold_arm.park()

    def check(self, sc):
        lmn, lmx = es.aabb(sc.st.GetPrimAtPath(self.lid_body))
        lc = (lmn + lmx) / 2
        seated = bool(np.linalg.norm(lc[:2] - self.lid_seat[:2]) < 0.025 and abs(lc[2] - self.lid_seat[2]) < 0.018)
        vals = [es.asset_patches.joint_value(sc.st, j) for j in self.locks]
        if self.unlatch:
            ok_list = [abs(v) >= 40.0 for v in vals]
        else:
            ok_list = [abs(v) <= 15.0 for v in vals]
        return _result(ok_list, [seated], latches=[round(v, 1) for v in vals])


TASKS.update({t.name: t for t in (CartonTakeOut, PackAndLatch)})


# ---------------------------------------------------------------- D3
def _prismatics(o):
    return [j for j in o.joints if "Prismatic" in j["type"] and j["body0"] and j["body1"]]


class SpringDrawer:
    """D3: put the small thing into the drawer; the drawer springs shut as soon as it is let go.
    obj variant: a toolbox whose hinged lid drops shut by itself: lift it by the carry handle, hold it up,
    put the things into the box with the other hand, let go."""
    name = "D3_spring_drawer"
    dual = True
    INSTRUCTION = {
        "dev": "Put the small thing on the table into the second drawer from the top of the drawer unit. "
               "The drawer closes by itself as soon as it is let go.",
        "obj": "Put the small everyday object on the table into the third drawer from the top of the blue-grey drawer unit. "
               "The drawer closes by itself as soon as it is let go.",
        "task": "Put the small thing on the table into the toolbox. Its lid falls shut by itself as "
               "soon as it is let go.",
        "all": "Put the small everyday object on the table into the toolbox. Its lid falls shut by itself as "
               "soon as it is let go."}
    BOX = "storage_toolbox_standard_hardCase_d01"
    LID_K, LID_MAX = 0.06, 2.0  # angular spring (PhysX: N*m per degree) closing the lid, capped at 2 N*m
    # items: small things a real two-finger gripper (X5 / YAM fingers are 6-7 cm wide) can hold and that fit the
    # drawer (4.5 cm / 5.8 cm high). "block:<colour>" is a 3.0 cm toy cube (diagonal 4.2 cm < 4.5 cm drawer height).
    SETS = {"dev": ("artvip__household_items__toolbox__drawer_kit_10", ["block:red", "block:yellow", "block:trueBlue"]),
            # G-Obj: a different drawer unit (wooden chest, 3 drawers, 20 cm travel) and differently shaped items
            # G-Obj: a different drawer unit (grey storage cabinet, glass doors stood open, 3 tray drawers with a
            # front lip, 15 cm travel) and differently shaped items (marker, doughnut, marble)
            # G-Obj: a different drawer unit (grey 4-drawer unit, glass door removed, 15 cm travel, wide shallow
            # drawers) and differently shaped items (marker, doughnut, marble)
            "obj": ("artvip__household_items__toolbox__drawer_kit_3",
                    ["doughnut_45YY4UKCSW", "food_prepared_donut_a01", "soap_dish_VUQBRFBVHR"])}
    BOX_ITEMS = ["sausage_2H8HNDTZ0M", "doughnut_45YY4UKCSW", "block:grassGreen"]
    BOX_ALL_ITEMS = ["medicine_c04", "rw__eraser", "artvip__household_items__match__match"]
    CUBE = 0.030

    def _add_items(self, sc, rng, items, assets, region):
        out = []
        for k, aid in enumerate(items):
            if aid.startswith("box:"):
                _, c, lx, ly, lz = aid.split(":")
                size = (float(lx), float(ly), float(lz))
                for _ in range(200):
                    x, y = rng.uniform(*region[0]), rng.uniform(*region[1])
                    w = sc.frame.F(np.array([x, y]))
                    m = max(size[:2]) / 2 + 0.03
                    if not any(b[0][0] - m < w[0] < b[1][0] + m and b[0][1] - m < w[1] < b[1][1] + m for b in sc.placed):
                        break
                else:
                    raise RuntimeError(f"could not place i{k} without overlap")
                if c == "auto":
                    c = ["orange", "azure", "plum"][int(abs(x) * 1e4 + abs(y) * 1e4) % 3]
                o = sc.add_box(f"i{k}", size, (x, y, size[2] / 2 + 0.0005), color=COLOR_RGB[c], dynamic=True,
                               mass=float(os.environ.get("D3_BOX_MASS", 0.03)), yaw=float(rng.uniform(-45, 45)))
                mn, mx = o.aabb()
                sc.placed.append((mn, mx))
                out.append(o)
            elif aid.startswith("block:"):
                c = aid.split(":")[1]
                for _ in range(200):
                    x, y = rng.uniform(*region[0]), rng.uniform(*region[1])
                    w = sc.frame.F(np.array([x, y]))
                    m = self.CUBE / 2 + 0.03
                    if not any(b[0][0] - m < w[0] < b[1][0] + m and b[0][1] - m < w[1] < b[1][1] + m for b in sc.placed):
                        break
                else:
                    raise RuntimeError(f"could not place i{k} without overlap")
                o = sc.add_box(f"i{k}", (self.CUBE,) * 3, (x, y, self.CUBE / 2 + 0.0005), color=COLOR_RGB[c], dynamic=True,
                               mass=0.03, yaw=float(rng.uniform(-45, 45)))
                mn, mx = o.aabb()
                sc.placed.append((mn, mx))
                out.append(o)
            else:
                out.append(sc.add_random(f"i{k}", aid, assets[aid], rng, region, margin=0.03))
        return out
    SPRING_K, SPRING_MAX = 65.0, 6.0  # N/m and N: capped at 6 N, stronger near-0 pull to overcome static friction

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        self.pull = None
        self.want_pull = False
        self.obj_item = None
        if variant in ("task", "all"):
            return self._setup_box(sc, rng, assets, all_mode=(variant == "all"))
        self.drawer_from_top = 2
        self._use_dev_drop = False
        recolor_obj = False
        if variant == "obj" and os.environ.get("D3_OBJ_MODE", "rw_everyday") == "rw_everyday":
            # RoboGeneralize v2 G-Obj: real compact everyday non-cube objects + 3rd drawer from top
            # + brushed slate-blue cabinet finish (tests visual appearance, drawer height, and real object grasp).
            self.drawer_from_top = int(os.environ.get("D3_OBJ_FROM_TOP", 3))
            self._use_dev_drop = True
            recolor_obj = True
            obj_pool = [a for a in ("artvip__household_items__match__match",) if a in assets]
            self.obj_item = str(rng.choice(obj_pool)) if obj_pool else "artvip__household_items__match__match"
            variant = "dev"
            self.variant = "obj"
        elif variant == "obj" and os.environ.get("D3_OBJ_MODE", "") == "dev_unit":
            self.drawer_from_top = int(os.environ.get("D3_OBJ_FROM_TOP", 2))
            variant = "dev"
            self.variant = "dev"
            self.obj_item = "box:auto:" + os.environ.get("D3_OBJ_BOXSIZE", "0.04:0.03:0.03")
        kit, items = self.SETS["obj" if variant == "obj" else "dev"]
        if variant == "obj" and os.environ.get("D3_OBJ_KIT"):
            kit = os.environ["D3_OBJ_KIT"]
        k_item = int(os.environ.get("D3_OBJ_ITEM", 0)) if variant == "obj" else 0
        items = items[k_item:k_item + 1]   # one item (the hard part is holding the self-closing drawer open, not the count)
        if getattr(self, "obj_item", None):
            items = [self.obj_item]
        if variant == "obj" and os.environ.get("D3_OBJ_ITEM_ID"):
            items = [os.environ["D3_OBJ_ITEM_ID"]]
        if variant == "obj" and os.environ.get("D3_OBJ_BOX"):          # e.g. "0.06:0.03:0.025": an eraser-like block
            items = ["box:" + str(rng.choice(["orange", "azure", "plum"])) + ":" + os.environ["D3_OBJ_BOX"]]
        self.kit = sc.add("kit", kit, assets[kit], xy=(0.0, 0.18), yaw=0.0)
        if recolor_obj:
            from pxr import Gf as _Gf, Sdf as _Sdf, Usd as _Usd, UsdGeom as _UG, UsdShade as _US
            _m = _US.Material.Define(sc.st, "/World/mats/d3_obj_slate")
            _sh = _US.Shader.Define(sc.st, "/World/mats/d3_obj_slate/shader")
            _sh.CreateIdAttr("UsdPreviewSurface")
            _sh.CreateInput("diffuseColor", _Sdf.ValueTypeNames.Color3f).Set(_Gf.Vec3f(0.14, 0.22, 0.30))
            _sh.CreateInput("metallic", _Sdf.ValueTypeNames.Float).Set(0.65)
            _sh.CreateInput("roughness", _Sdf.ValueTypeNames.Float).Set(0.32)
            _m.CreateSurfaceOutput().ConnectToSource(_sh.ConnectableAPI(), "surface")
            for _pr in _Usd.PrimRange(sc.st.GetPrimAtPath(self.kit.root)):
                if _pr.IsA(_UG.Mesh):
                    _US.MaterialBindingAPI.Apply(_pr).Bind(_m, _US.Tokens.strongerThanDescendants)
        drawers = _prismatics(self.kit)
        # cabinets with front doors (drawer_kit_7): the doors are taken off (open, they would stand over the
        # robot bases); the drawers are the task
        for j in _revolutes(self.kit):
            door = j["body1"][0]
            for path_ in (j["path"], door):
                p_ = sc.st.GetPrimAtPath(path_)
                if p_:
                    p_.SetActive(False)
            self.kit.bodies = [b for b in self.kit.bodies if b != door]
        # dev: the second drawer from the top (its handle has room above and below for a real gripper's fingers;
        # the top one sits right under the cabinet top); obj: the top drawer
        by_h = sorted(drawers, key=lambda j: es.aabb(sc.st.GetPrimAtPath(j["body1"][0]))[1][2])
        # obj: D3_OBJ_DRAWER counts from the top (1 = top drawer)
        self.drawer = by_h[-self.drawer_from_top] if variant != "obj" else by_h[-int(os.environ.get("D3_OBJ_DRAWER", 1))]
        print(f"   D3 drawers (top z): {[round(float(es.aabb(sc.st.GetPrimAtPath(j['body1'][0]))[1][2]), 3) for j in by_h]}", flush=True)
        for j in drawers:
            es.set_joint_value(self.kit, j, 0.0)
        # opening direction in the world, then turn the kit so the drawers open toward the robot (-y)
        b = self.drawer["body1"][0]
        c0 = _box_ctr(es.aabb(sc.st.GetPrimAtPath(b)))
        lo, hi = self.drawer["lowerLimit"], self.drawer["upperLimit"]
        self.open_v = lo if abs(lo) > abs(hi) else hi
        got = es.set_joint_value(self.kit, self.drawer, self.open_v * 0.5)
        d = _box_ctr(es.aabb(sc.st.GetPrimAtPath(b))) - c0
        es.set_joint_value(self.kit, self.drawer, 0.0)
        d = sc.frame.Finv_dir(d)                 # opening direction in the canonical frame at canonical yaw 0
        yaw = math.degrees(math.atan2(-1.0, 0.0) - math.atan2(d[1], d[0])) + float(rng.uniform(-10, 10))
        dy_ = float(os.environ.get("D3_OBJ_DY", 0.0)) if variant == "obj" else 0.0   # obj: a deeper unit, stood further back
        # within both arms' reach. Without the added pull handle the X5's left hand slips off the unit's 9 mm rail
        # when the drawer front is close to the robot (front > ~11 cm toward it, arm folded): the unit stands 3 cm
        # further back than before (X5 11/12, YAM 9/12 on the rail, e2/d3rail4)
        ky0, ky1 = (float(v) for v in os.environ.get("D3_KIT_Y", "0.01:0.07").split(":"))
        sc._pose(self.kit, (rng.uniform(-0.06, 0.02), rng.uniform(ky0, ky1) + dy_), yaw)
        c0 = _box_ctr(es.aabb(sc.st.GetPrimAtPath(b)))
        es.set_joint_value(self.kit, self.drawer, self.open_v * 0.5)
        d = _box_ctr(es.aabb(sc.st.GetPrimAtPath(b))) - c0
        es.set_joint_value(self.kit, self.drawer, 0.0)
        d[2] = 0
        self.d_open = d / (np.linalg.norm(d) + 1e-9)
        if float(os.environ.get("D3_RAIL_MU", 1.5)) > 0:   # grippy drawer (rubber-coated rail): physics only, render unchanged
            m_ = es.material(sc.st, "/World/mats/drawer_front", float(os.environ.get("D3_RAIL_MU", 1.5)), combine="max")
            es.bind_phys(sc.st.GetPrimAtPath(self.drawer["body1"][0]), m_)
        # Drawer uses the asset's own front rail only (added white pull block permanently removed).
        if os.environ.get("D3_CONTACTS"):   # contact reports must be authored before the simulation starts
            from pxr import PhysxSchema as _PX
            for b in self.kit.bodies:
                _PX.PhysxContactReportAPI.Apply(sc.st.GetPrimAtPath(b)).CreateThresholdAttr(0.0)
        print(f"   D3 drawer {self.drawer['name']} open_v {self.open_v} dir0 {np.round(d, 3)} yaw {yaw:.1f}", flush=True)
        # return spring on every drawer (target = closed); pulling it open needs a hand to keep it open
        from pxr import UsdPhysics
        for j in drawers:
            prim = es.asset_patches.make_editable(sc.st, j["path"])
            drv = UsdPhysics.DriveAPI.Apply(prim, "linear")
            drv.CreateTypeAttr("force")
            drv.CreateTargetPositionAttr(0.0)
            drv.CreateStiffnessAttr(self.SPRING_K)
            drv.CreateDampingAttr(8.0)
            drv.CreateMaxForceAttr(self.SPRING_MAX)
        # the things lie right of the unit, where the placing (right) hand reaches them
        # right of the unit, well inside the right arm's reach (X5 / YAM bases at (0.25, -0.38))
        region = ((0.28, 0.42), (-0.22, 0.02)) if variant != "obj" else ((0.26, 0.45), (-0.24, 0.08))
        self.cab_up0 = _record_up_local_prim(sc.st, self.drawer["body0"][0])
        self.drawer_up0 = _record_up_local_prim(sc.st, self.drawer["body1"][0])
        self.items = self._add_items(sc, rng, items, assets, region)

    # ------------------------------------------------------------- obj: toolbox with a self-closing lid
    def _setup_box(self, sc, rng, assets, all_mode=False):
        from pxr import UsdPhysics
        items = self.BOX_ALL_ITEMS[:1] if all_mode else self.BOX_ITEMS[:1]   # one item
        # local +x is the clasp side (hinge at local -x). Yaw 0 puts the hinge on the robot's left, so lifting the
        # lid is a sideways swing the left arm can follow (hinge at the back: the handle went out of both left arms'
        # reach); the box stands 10 cm back and 4 cm right, clear of both robot bases.
        self.kit = sc.add("kit", self.BOX, assets[self.BOX], xy=(float(rng.uniform(-0.08, -0.04)) + float(os.environ.get("D3_BOX_DX", 0.04)),
                                                              float(rng.uniform(-0.01, 0.01)) + float(os.environ.get("D3_BOX_DY", 0.10))),
                          yaw=float(os.environ.get("D3_BOX_YAW", 0.0)) + float(rng.uniform(-8, 8)))
        name = lambda b: b.split("/")[-1]  # noqa: E731
        revs = _revolutes(self.kit)
        self.lid = next(j for j in revs if name(j["body1"][0]).startswith("top_01"))
        self.handle = next(j for j in revs if name(j["body1"][0]).startswith("hand_01"))
        self.body = next(b for b in self.kit.bodies if name(b).startswith("box_01"))
        self.box_local = self._own_bounds(sc, self.body)
        lo, hi = self.lid["lowerLimit"], self.lid["upperLimit"]
        self.lid_open = lo if abs(lo) > abs(hi) else hi
        for j in revs:
            es.set_joint_value(self.kit, j, 0.0)
        # front latch hangs open (unlatched box), so only the lid spring keeps the lid shut
        for j in revs:
            if name(j["body1"][0]).startswith("lock_01"):
                es.set_joint_value(self.kit, j, -75.0)
        # the carry handle stands up and is fixed to the lid (it is the handle you lift the lid by)
        hp = es.asset_patches.make_editable(sc.st, self.handle["path"])
        hp.GetAttribute("physics:lowerLimit").Set(0.0)
        hp.GetAttribute("physics:upperLimit").Set(0.0)
        # lid spring: drive to closed (0) with a capped torque, on top of gravity; a hand must hold it open
        prim = es.asset_patches.make_editable(sc.st, self.lid["path"])
        drv = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drv.CreateTypeAttr("force")
        drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(self.LID_K)
        drv.CreateDampingAttr(0.2)
        drv.CreateMaxForceAttr(self.LID_MAX)
        self.items = self._add_items(sc, rng, items, assets, ((0.32, 0.45), (-0.24, 0.04)))

    def _oracle_box(self, sc):
        L, R = sc.grippers["left"], sc.grippers["right"]
        st = sc.st
        org, ax = es.joint_frame_world(st, self.lid)
        front = self.lid_axis_front(sc)
        lat = np.array([-front[1], front[0], 0.0])
        # pinch the upright handle bar across its thickness, near its top
        hb = self.handle["body1"][0]
        hc, hh, hax = es.obb(st.GetPrimAtPath(hb))
        horiz = sorted(range(3), key=lambda i_: abs(hax[2, i_]))[:2]
        thin = min(horiz, key=lambda i_: hh[i_])
        across = hax[:, thin].copy()
        across[2] = 0
        across /= np.linalg.norm(across)
        yaw = math.degrees(math.atan2(-across[0], across[1]))
        hmn, hmx = es.aabb(st.GetPrimAtPath(hb))
        tip = np.array([hc[0], hc[1], hmx[2] - float(os.environ.get("D3_BOX_PINCH", 0.012))])
        tgt = self.lid_open * float(os.environ.get("D3_BOX_TGT", 0.6))   # ~54 deg: opening enough for the things, handle still within reach
        e_sign = 1.0 if tgt > 0 else -1.0
        up = es.rotate(es.quat_from_axis_angle(ax, e_sign * 5.0), tip - org)[2] > (tip - org)[2]
        sense = 1.0 if up else -1.0
        L.open(30, width=0.06)
        if os.environ.get("EVOTABLE_VERBOSE"):
            from pxr import UsdPhysics as _UP
            ms = {b.split("/")[-1]: _UP.MassAPI(st.GetPrimAtPath(b)).GetMassAttr().Get() for b in self.kit.bodies}
            print(f"   D3 box hinge {np.round(org, 3)} axis {np.round(ax, 2)} handle tip {np.round(tip, 3)} masses {ms}", flush=True)
        for attempt_i, (pinch_d, use_sense) in enumerate([(float(os.environ.get("D3_BOX_PINCH", 0.015)), sense), (0.024, sense), (0.018, None)]):
            hmn_i, hmx_i = es.aabb(st.GetPrimAtPath(hb))
            hc_i = (hmn_i + hmx_i) / 2
            tip_i = np.array([hc_i[0], hc_i[1], hmx_i[2] - pinch_d])
            es.turn_joint_by_pinch(L, self.kit, self.lid, tgt, tip_i, es.yaw_quat(yaw), step_deg=4.0,
                                   tol=5.0, max_iter=45, sense=use_sense, release=False,
                                   fixed_axis=os.environ.get("D3_BOX_FIXED_AXIS", "1") == "1")
            if abs(es.asset_patches.joint_value(st, self.lid)) >= 35.0:
                break
            L.open(30, width=0.07)
            L.move(np.array([L.tip()[0], L.tip()[1], max(L.tip()[2] + 0.08, hmx_i[2] + 0.08)]))
        if os.environ.get("D3_BOX_SNAP"):
            _snap(sc, os.environ["D3_BOX_SNAP"] + f"_{sc.t}.png", L.tip() + np.array([-0.30, -0.25, 0.15]), L.tip())
            arm_ = getattr(L, "active", L)
            if getattr(arm_, "art", None) is not None:
                print(f"   D3 box L efforts {np.round(arm_.art.get_measured_joint_efforts()[arm_.i_arm], 1)} fingers "
                      f"{np.round(arm_.finger_positions(), 4).tolist()} tip {np.round(L.tip(), 3)}", flush=True)
        v = es.asset_patches.joint_value(st, self.lid)
        print(f"   D3 box lid at {v:.1f} (open {self.lid_open})", flush=True)
        self._stage_pre = True
        bc, bh, bax = es.obb(st.GetPrimAtPath(self.body))
        bmn, bmx = es.aabb(st.GetPrimAtPath(self.body))
        for k, o in enumerate(self.items):
            xy = bc[:2] + lat[:2] * [0.10, 0.0, -0.10][k] + front[:2] * 0.05
            if len(self.items) == 1:   # one item: the side of the box nearer the right arm's base
                import reach as _reach
                rb = np.array(_reach.MOUNTS.get(es.Scene.ROBOT, {}).get("right", (0.25, -0.38)))
                xy = min((bc[:2] + lat[:2] * sgn * 0.10 + front[:2] * 0.05 for sgn in (1.0, -1.0)),
                         key=lambda p_: float(np.linalg.norm(p_ - rb)))
                if os.environ.get("D3_BOX_DROP", "clear") == "clear":
                    # past the raised lid's free edge (along `front`, away from the hinge), so the carrying arm comes
                    # straight down without touching the lid; a lid struck on the way shoves the box and drops shut
                    lp = es.mesh_points_world(st, self.lid["body1"][0])
                    bp = es.mesh_points_world(st, self.body)
                    o2 = np.asarray(org)[:2]
                    s_free = float(((lp[:, :2] - o2) @ front[:2]).max())
                    s_wall = float(((bp[:, :2] - o2) @ front[:2]).max())
                    s_drop = min(s_free + float(os.environ.get("D3_BOX_DROP_GAP", 0.05)), s_wall - 0.05)
                    side = float((xy - o2) @ lat[:2])
                    xy = o2 + front[:2] * s_drop + lat[:2] * side * float(os.environ.get("D3_BOX_DROP_LAT", 0.5))
                    if os.environ.get("EVOTABLE_VERBOSE"):
                        print(f"   D3 box drop: lid free edge {s_free:.3f} box wall {s_wall:.3f} from hinge -> {s_drop:.3f}", flush=True)
            if os.environ.get("EVOTABLE_VERBOSE"):
                m0 = np.array(es.world_mat(st, self.body))
                print(f"   D3 STAGE lifted       lid {es.asset_patches.joint_value(st, self.lid):6.1f} kit xy {np.round(m0[3, :2], 3)} "
                      f"yaw {math.degrees(math.atan2(m0[0, 1], m0[0, 0])):6.1f} drop xy {np.round(xy, 3)} L {np.round(L.tip(), 3)}", flush=True)
            if es.pick(R, o) is not None:
                if os.environ.get("EVOTABLE_VERBOSE"):
                    m0 = np.array(es.world_mat(st, self.body))
                    print(f"   D3 STAGE picked       lid {es.asset_patches.joint_value(st, self.lid):6.1f} kit xy {np.round(m0[3, :2], 3)} "
                          f"yaw {math.degrees(math.atan2(m0[0, 1], m0[0, 0])):6.1f} L {np.round(L.tip(), 3)} R {np.round(R.tip(), 3)}", flush=True)
                es.place(R, o, xy, support_z=bmn[2] + 0.02, clearance=0.0, travel_z=bmx[2] + 0.14)
        dbg = os.environ.get("EVOTABLE_VERBOSE")
        lidv = lambda: es.asset_patches.joint_value(st, self.lid)  # noqa: E731

        def stage(tag):
            if not dbg:
                return
            m_ = np.array(es.world_mat(st, self.body))
            yaw_ = math.degrees(math.atan2(m_[0, 1], m_[0, 0]))
            ins_, loc_ = self._inside_box(sc, self.items[0])
            print(f"   D3 STAGE {tag:12s} lid {lidv():6.1f} kit xy {np.round(m_[3, :2], 3)} yaw {yaw_:6.1f} "
                  f"item own {np.round(loc_, 3)} inside {ins_} L {np.round(L.tip(), 3)} R {np.round(R.tip(), 3)}", flush=True)
            if os.environ.get("D3_STAGE_SNAP"):
                c_ = m_[3, :3] + np.array([0, 0, 0.1])
                _snap(sc, os.environ["D3_STAGE_SNAP"] + f"_{tag}_{sc.t}.png", c_ + np.array([0.35, -0.45, 0.35]), c_)
        self._stage = stage
        stage("placed")
        if dbg:
            print(f"   D3 box after placing: lid {lidv():.1f}", flush=True)
        # out of the way: up, sideways past the box's right end (behind the hinge line), then toward the robot,
        # never through the lid standing open in front of the box
        if os.environ.get("D3_BOX_RETREAT", "high") == "high":
            # straight up above everything on the table (the raised lid included), then over to the robot side:
            # a hand dragged across the box at lid height shoves the box and knocks the lid shut
            import robot_arm as _ra
            for zs in (max(sc.top_z() + 0.06, R.tip()[2]), max(sc.top_z() - 0.02, R.tip()[2]), R.tip()[2] + 0.06):
                try:
                    R.move(np.array([R.tip()[0], R.tip()[1], zs]))
                    R.move(np.array([R.tip()[0], -0.25, zs]))
                    break
                except _ra.Unreachable:
                    continue
        else:
            R.move(R.tip() + np.array([0, 0, 0.06]))
            right_end = bc[:2] + lat[:2] * (bh.max() + 0.12) * np.sign(lat[0] if abs(lat[0]) > 1e-6 else 1.0)
            R.move(np.array([right_end[0], R.tip()[1], R.tip()[2]]))
            R.move(np.array([right_end[0], -0.25, R.tip()[2]]))
        stage("R-retreated")
        if dbg:
            print(f"   D3 box right hand parked: lid {lidv():.1f}", flush=True)
        # let go: open the fingers and pull the hand back out of the handle toward the hinge, then up
        L.open(60, width=0.07)
        if os.environ.get("D3_BOX_RELEASE", "palm") == "palm":
            import robot_arm as _ra
            # back out along the fingers (out of the handle), whatever way the box is turned
            for back in (0.08, 0.05, 0.03):
                try:
                    L.move(L.tip() + es.rotate(L.quat, (0, 0, back)), speed=0.1)
                    break
                except _ra.Unreachable:
                    pass
        else:
            L.move(L.tip() - front * 0.08, speed=0.1)
        stage("L-out")
        if dbg:
            print(f"   D3 box left hand out: lid {lidv():.1f}", flush=True)
        if os.environ.get("D3_BOX_SNAP2"):
            c_ = bc + np.array([0, 0, 0.1])
            _snap(sc, os.environ["D3_BOX_SNAP2"] + f"_{sc.t}.png", c_ + np.array([0.35, -0.45, 0.35]), c_)
        L.move(L.tip() + np.array([0, 0, 0.12]))
        if os.environ.get("D3_BOX_RETREAT", "high") == "high":
            import robot_arm as _ra
            for zl in (max(sc.top_z() + 0.06, L.tip()[2]), L.tip()[2]):   # over to the robot side above everything
                try:                                                          # before the joint-space park (can sweep low)
                    L.move(np.array([L.tip()[0], -0.25, zl]))
                    break
                except _ra.Unreachable:
                    continue
        if os.environ.get("D3_BOX_PARK", "1") == "1" and hasattr(L, "park"):
            L.park()   # the arm clear of the lid (a link left beside the lid's edge props it open)
        sc.step(240)
        stage("L-parked")
        if os.environ.get("D3_BOX_CLOSE", "1") == "1" and abs(lidv()) > 5.0:
            # the lid did not drop all the way: press it gently shut from above
            import robot_arm as _ra
            for hand in (R, L):
                try:
                    lmn_, lmx_ = es.aabb(st.GetPrimAtPath(self.lid["body1"][0]))
                    lc_ = (lmn_ + lmx_) / 2
                    hand.close(30)
                    hand.move(np.array([lc_[0], lc_[1], lmx_[2] + 0.08]), speed=0.12)
                    hand.move(np.array([lc_[0], lc_[1], max(bmx[2] + 0.005, lmx_[2] - 0.06)]), speed=0.04)
                    hand.move(np.array([lc_[0], lc_[1], lmx_[2] + 0.10]), speed=0.15)
                    sc.step(120)
                    if abs(lidv()) <= 5.0:
                        break
                    es.arc_push(hand, self.kit, self.lid, 0.0, sense, tol=4.0, max_iter=3, label="lid ")
                    break
                except _ra.Unreachable:
                    continue
            for hand in (L, R):
                if hasattr(hand, "park"):
                    hand.park()
            if dbg:
                print(f"   D3 box pushed shut: lid {lidv():.1f}", flush=True)
            stage("pushed")
        sc.step(360)
        stage("final")
        if dbg:
            print(f"   D3 box settled: lid {lidv():.1f}", flush=True)

    def lid_axis_front(self, sc):
        """Horizontal unit vector from the lid hinge toward the clasps (the box front)."""
        org, ax = es.joint_frame_world(sc.st, self.lid)
        bc = _box_ctr(es.aabb(sc.st.GetPrimAtPath(self.body)))
        d = bc - org
        d[2] = 0
        return d / (np.linalg.norm(d) + 1e-9)

    @staticmethod
    def _own_bounds(sc, body):
        """Bounds of a rigid body's own meshes in its own frame (nested rigid bodies, e.g. a lid parented under the
        box in the asset tree, are skipped), so the check does not grow with an open lid or a box moved on the table."""
        from pxr import Usd, UsdGeom, UsdPhysics
        root = sc.st.GetPrimAtPath(body)
        Mi = np.linalg.inv(np.array(es.world_mat(sc.st, body)))
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        pts = []
        it = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
        for p in it:
            if p != root and p.HasAPI(UsdPhysics.RigidBodyAPI):
                it.PruneChildren()
                continue
            if p.IsA(UsdGeom.Mesh):
                a = UsdGeom.Mesh(p).GetPointsAttr().Get()
                if a:
                    m = np.array(xc.GetLocalToWorldTransform(p))
                    w = np.asarray(a, float) @ m[:3, :3] + m[3, :3]
                    pts.append((np.c_[w, np.ones(len(w))] @ Mi)[:, :3])
        P = np.concatenate(pts)
        return P.min(0), P.max(0)

    def _inside_box(self, sc, o, shrink=0.005):
        lo, hi = self.box_local
        mn, mx = o.aabb()
        c = np.append((mn + mx) / 2, 1.0) @ np.linalg.inv(np.array(es.world_mat(sc.st, self.body)))
        return bool(np.all(c[:3] > lo + shrink) and np.all(c[:3] < hi - shrink)), c[:3]

    def _check_box(self, sc):
        v = es.asset_patches.joint_value(sc.st, self.lid)
        g_clr = bool(es.gripper_clear(sc, list(self.items) + [self.body]))
        closed = bool(abs(v) <= 6.0 and g_clr)
        bmn_bx, bmx_bx = es.aabb(sc.st.GetPrimAtPath(self.body))
        _, _, _bax = es.obb(sc.st.GetPrimAtPath(self.body))
        box_ok = bool(-0.02 <= float(bmn_bx[2]) <= 0.025 and float(np.max(np.abs(_bax[2]))) >= 0.90 and sc.table.contains(((bmn_bx + bmx_bx) / 2.0)[:2], margin=-0.02))
        if os.environ.get("D3_BOX_CHECK", "own") == "own":
            ins = [bool(self._inside_box(sc, o)[0] and g_clr) for o in self.items]
        else:
            ins = [bool(_inside_body(sc, o, self.body, top_margin=-0.005) and g_clr) for o in self.items]
        if os.environ.get("EVOTABLE_VERBOSE"):
            bc_, bh_, bax_ = es.obb(sc.st.GetPrimAtPath(self.body))
            for o in self.items:
                mn_, mx_ = o.aabb()
                print(f"   D3 box own-frame: item {np.round(self._inside_box(sc, o)[1], 3)} box {np.round(self.box_local[0], 3)}.."
                      f"{np.round(self.box_local[1], 3)} kit yaw {math.degrees(math.atan2(*np.array(es.world_mat(sc.st, self.body))[0, :2][::-1])):.1f}", flush=True)
                print(f"   D3 box check {o.name}: local {np.round(bax_.T @ ((mn_ + mx_) / 2 - bc_), 3)} half {np.round(bh_, 3)} "
                      f"item z {mn_[2]:.3f}..{mx_[2]:.3f} inside {ins} lid {v:.1f}", flush=True)
        return _result(ins, [closed, box_ok], lid=round(v, 1))

    def after_start(self, sc):
        if getattr(self, "pull", None) is None or not os.environ.get("EVOTABLE_VERBOSE"):
            return
        from pxr import UsdGeom as _G
        b = self.drawer["body1"][0]
        for k in range(3):
            _mn, _mx = es.aabb(sc.st.GetPrimAtPath(self.pull_body))
            kit = np.array(es.world_mat(sc.st, self.kit.root if hasattr(self.kit, "root") else "/World/objs/kit"))[3, :3]
            print(f"   D3 after start t{k}: handle {np.round(_mn, 3)} .. {np.round(_mx, 3)} kit origin {np.round(kit, 3)} lip {np.round([self._handle(sc)[q] for q in ('lat_lo', 'lat_hi', 'face')], 3)}", flush=True)
            sc.step(30)

    PULL = (float(os.environ.get("D3_PULL_W", 0.08)), float(os.environ.get("D3_PULL_DEP", 0.030)), 0.012)   # width, depth, height   # pull handle on the drawer front: width, depth (off the face), height

    def _add_pull_handle(self, sc):
        """A solid pull handle on the drawer front (the asset's 9 mm rail is too shallow for real gripper fingers):
        a collision box parented to the drawer body, so it moves with the drawer."""
        from pxr import Gf, UsdGeom, UsdPhysics
        h = self._handle(sc)
        d, lat = self.d_open, h["lat"]
        w, dep, ht = self.PULL
        body = self.drawer["body1"][0]
        dmn, dmx = es.aabb(sc.st.GetPrimAtPath(body))
        centre = h["c"] + lat * ((h["lat_lo"] + 0.07) - h["c"] @ lat)   # toward the left end: items go right of it
        centre = centre + d * (h["face"] + dep / 2 - centre @ d)
        centre[2] = (dmn[2] + dmx[2]) / 2
        # child collider of the drawer body. The body's world matrix may be mirrored (negative determinant), so the
        # local pose is built from the inverse matrix applied to the centre point and to each axis direction.
        # parent: the drawer mesh's own parent prim (PhysX may rewrite the body prim's transform at start; the mesh
        # frame stays where the mesh is)
        from pxr import Usd as _U
        mesh = next(p for p in _U.PrimRange(sc.st.GetPrimAtPath(body), _U.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh))
        par = mesh.GetParent()
        while par.IsInstanceProxy():
            par = par.GetParent()
        body = str(par.GetPath())
        Mb = np.array(es.world_mat(sc.st, body))             # row-vector convention: world = local @ Mb
        inv = np.linalg.inv(Mb)
        c_loc = (np.append(centre, 1.0) @ inv)[:3]
        rows = []
        for v, size in ((lat, w), (d, dep), (np.array([0, 0, 1.0]), ht)):
            vl = v @ inv[:3, :3]
            rows.append((vl / np.linalg.norm(vl), size * np.linalg.norm(vl)))
        a0, a1 = rows[0][0], rows[1][0]
        a1 = a1 - (a1 @ a0) * a0; a1 /= np.linalg.norm(a1)
        a2 = np.cross(a0, a1)                                 # right-handed in the local frame
        if a2 @ rows[2][0] < 0:
            a2 = -a2; a0 = -a0                                # keep +z along local up; the box is symmetric in x
        lm = Gf.Matrix4d(1.0)
        lm.SetRow3(0, Gf.Vec3d(*(a0 * rows[0][1]))); lm.SetRow3(1, Gf.Vec3d(*(a1 * rows[1][1])))
        lm.SetRow3(2, Gf.Vec3d(*(a2 * rows[2][1]))); lm.SetRow3(3, Gf.Vec3d(*c_loc))
        print(f"   D3 body ops at setup: {[(o.GetOpName(), o.Get()) for o in UsdGeom.Xformable(sc.st.GetPrimAtPath(body)).GetOrderedXformOps()]}", flush=True)
        x = UsdGeom.Xform.Define(sc.st, f"{body}/pull_handle")
        self.pull_op = x.AddTransformOp()
        self.pull_op.Set(lm)
        self.pull_world_want = (lm, Mb)                       # desired world pose = lm @ Mb
        cg = UsdGeom.Cube.Define(sc.st, f"{body}/pull_handle/geom")
        cg.CreateSizeAttr(1.0)
        cg.CreateDisplayColorAttr([Gf.Vec3f(0.75, 0.75, 0.78)])
        # displayColor alone renders as a flat white block under the path tracer: give it a brushed-metal look
        # like the asset's own drawer rails (render only; the collider and the layout record are unchanged)
        from pxr import Sdf, UsdShade
        mat = UsdShade.Material.Define(sc.st, f"{body}/pull_handle/look")
        sh = UsdShade.Shader.Define(sc.st, f"{body}/pull_handle/look/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.62, 0.63, 0.66))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.9)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(cg.GetPrim()).Bind(mat)
        UsdPhysics.CollisionAPI.Apply(cg.GetPrim())
        self.pull_body = f"{body}/pull_handle"
        sc.app.update()
        _mn, _mx = es.aabb(cg.GetPrim())
        print(f"   D3 pull handle: body det {np.linalg.det(Mb[:3, :3]):+.3f} at setup {np.round(_mn, 3)} .. {np.round(_mx, 3)}", flush=True)
        self.pull = {"centre": centre, "z": float(centre[2]), "face": h["face"], "lat_c": float(centre @ lat)}

    def _handle(self, sc):
        """Front lip of the drawer: centre point, lateral extent, and the drawer face just behind it."""
        pts = es.mesh_points_world(sc.st, self.drawer["body1"][0])
        d = self.d_open
        s = pts @ d
        front = s.max()
        lip = pts[s > front - 0.006]
        zlo, zhi = lip[:, 2].min(), lip[:, 2].max()
        below = pts[pts[:, 2] < zlo - 0.008]
        face = (below @ d).max() if len(below) else front - 0.02
        lat = np.array([-d[1], d[0], 0.0])
        if lat[0] < 0:
            lat = -lat  # lateral axis pointing to +x (away from the left hand)
        la = lip @ lat
        c = lip.mean(axis=0)
        # the whole handle (a rounded bar can stand off the drawer face by a few cm): the face is the drawer panel
        # well below the bar; the bar is everything in front of the face by more than 4 mm around the lip height
        near = pts[np.abs(pts[:, 2] - (zlo + zhi) / 2) < 0.03]
        panel = pts[(pts[:, 2] < zlo - 0.025) & (pts[:, 2] > zlo - 0.06)]
        face_true = float(np.median(np.sort(panel @ d)[-max(1, len(panel) // 20):])) if len(panel) else face
        bar = near[near @ d > face_true + 0.004]
        bzlo, bzhi = (bar[:, 2].min(), bar[:, 2].max()) if len(bar) else (zlo, zhi)
        return {"front": front, "face": face, "z": (zlo + zhi) / 2, "zlo": zlo, "zhi": zhi, "lat": lat,
                "lat_lo": la.min(), "lat_hi": la.max(), "c": c,
                "face_true": face_true, "bar_zlo": bzlo, "bar_zhi": bzhi}

    def oracle(self, sc):
        if self.variant in ("task", "all"):
            return self._oracle_box(sc)
        L, R = sc.grippers["left"], sc.grippers["right"]
        d = self.d_open
        h = self._handle(sc)
        lat = h["lat"]
        print(f"   D3 handle front {h['front']:.3f} face {h['face']:.3f} z {h['zlo']:.3f}-{h['zhi']:.3f} lat {h['lat_lo']:.3f}..{h['lat_hi']:.3f}", flush=True)
        # left hand: pinch the lip near its left end (fingers point into the cabinet, close vertically)
        q = es.side_pinch_quat(-d)
        lat_pt = h["lat_lo"] + 0.05 if getattr(self, "pull", None) is None else self.pull["lat_c"]
        base = h["c"] + lat * (lat_pt - h["c"] @ lat)
        tip = base + d * (h["face"] + float(os.environ.get("D3_TIP_IN", 0.0015)) - base @ d)   # deep on the 9 mm rail
        tip[2] = h["z"]
        grip_h = h["zhi"] - h["zlo"]
        if getattr(self, "pull", None) is not None:   # the pull handle, where it actually is now: fingertips 4 mm short
            # of the drawer face, straddling the handle's full height
            pmn, pmx = es.aabb(sc.st.GetPrimAtPath(self.pull_body))
            ch = (pmn + pmx) / 2
            # fingertips 4 mm short of the face, but never into the drawer's own rail (it sticks out 9 mm just above
            # the handle and a fingertip striking it pushes the closed drawer in): stop 3 mm in front of the rail
            tip_d = float(ch @ d) - self.PULL[1] / 2 + 0.004
            if os.environ.get("D3_RAIL_STOP", "1") == "1":   # stop clear of the drawer's own rail
                tip_d = max(tip_d, float(h["front"]) + 0.003)
            tip = ch + d * (tip_d - float(ch @ d))
            tip[2] = ch[2]
            grip_h = self.PULL[2]
            self.pull["lat_c"] = float(ch @ h["lat"])
            lat_pt = self.pull["lat_c"]
        if getattr(self, "pull", None) is None and h["zhi"] - h["zlo"] > 0.02:  # tall drawer front (tray drawers): pinch its top edge
            lat_pt = (h["lat_lo"] + h["lat_hi"]) / 2 - 0.08
            base = h["c"] + lat * (lat_pt - h["c"] @ lat)
            tip = base + d * (h["front"] - 0.010 - base @ d)
            tip[2] = h["zhi"] - 0.008
        cont = {}
        if os.environ.get("D3_CONTACTS"):
            from pxr import PhysxSchema as _PX, Usd as _U2, UsdPhysics as _UP, PhysicsSchemaTools as _PST
            from omni.physx import get_physx_simulation_interface as _gpsi
            def _ccb(headers, data):
                for hh in headers:
                    a0 = str(_PST.intToSdfPath(hh.actor0)); a1 = str(_PST.intToSdfPath(hh.actor1))
                    if "robot_" not in a0 + a1:
                        continue
                    rb, ob = (a0, a1) if "robot_" in a0 else (a1, a0)
                    key = (rb.split("/World/")[-1].split("/")[0] + ":" + rb.split("/")[-1], ob.split("/")[-1])
                    for k in range(hh.contact_data_offset, hh.contact_data_offset + hh.num_contact_data):
                        c = data[k]
                        e = cont.setdefault(cont.get("_phase", "?"), {}).setdefault(key, [0.0, None])
                        e[0] += abs(c.impulse[0] * c.normal[0] + c.impulse[1] * c.normal[1] + c.impulse[2] * c.normal[2])
                        e[1] = (round(c.position[0], 3), round(c.position[1], 3), round(c.position[2], 3))
            self._csub3 = _gpsi().subscribe_contact_report_events(_ccb)

        def _phase(tag):
            if os.environ.get("D3_CONTACTS"):
                for ph, d_ in cont.items():
                    if ph == "_phase":
                        continue
                    for k_, (imp, pos) in d_.items():
                        print(f"   CONTACT [{ph}] {k_} impulse {imp:.3f} at {pos}", flush=True)
                cont.clear(); cont["_phase"] = tag

        def _hp(tag):
            if os.environ.get("EVOTABLE_VERBOSE") and getattr(self, "pull", None) is not None:
                mn_, mx_ = es.aabb(sc.st.GetPrimAtPath(self.pull_body))
                bo = np.array(es.world_mat(sc.st, self.drawer["body1"][0]))[3, :3]
                par_ = str(sc.st.GetPrimAtPath(self.pull_body).GetParent().GetPath())
                po = np.array(es.world_mat(sc.st, par_))[3, :3]
                print(f"     handle@{tag} {np.round((mn_ + mx_) / 2, 3)} L tip {np.round(L.tip(), 3)} drawer body {np.round(bo, 3)} handle parent {par_.split('/kit/')[-1]} {np.round(po, 3)}", flush=True)
        _hp("oracle start")
        # wide enough that the handle clears the fingers' inner profile (the YAM fingers thicken toward their base);
        # the fingertips stop in front of the neighbouring rails, so a wider opening does not touch them
        L.open(30, width=grip_h + float(os.environ.get("D3_OPEN_EXTRA", 0.016)))
        _hp("opened")
        # turn the hand into the side-pinch orientation well in front of the unit, then come straight in
        # turn into the side-pinch orientation first, where the hand is (away from the furniture): turning next to
        # the unit can jam the wrist against the drawer rails
        import robot_arm as _ra
        try:
            L.move(L.tip() + np.array([0, 0, 0.02]), q, rot_speed=60)
        except _ra.Unreachable:
            pass
        # staging point in front of the unit, as far out as the arm reaches (a unit near the robot leaves less room)
        for back in (0.14, 0.11, 0.08, 0.06):
            try:
                L.move(tip + d * back + np.array([0, 0, 0.03]), q)
                break
            except _ra.Unreachable:
                if back == 0.06:
                    raise
        _hp("staged")
        _phase("to-near")
        L.move(tip + d * min(back, 0.08), q, speed=0.08)
        if os.environ.get("EVOTABLE_VERBOSE"):
            print(f"     near err {getattr(getattr(L, 'active', L), 'last_track_err', 0) * 1000:.1f} mm", flush=True)
        _hp("near")
        _phase("near-to-at")
        L.move(tip, q, speed=0.05)
        _hp("at")
        _phase("close")
        L.close()
        if os.environ.get("EVOTABLE_VERBOSE"):
            arm_ = getattr(L, "active", L)
            fin = np.round(arm_.finger_positions(), 4).tolist() if hasattr(arm_, "finger_positions") and getattr(arm_, "art", None) is not None else None
            print(f"   D3 lip grasp cmd {np.round(tip, 3)} got {np.round(L.tip(), 3)} tilt {getattr(getattr(arm_, 'kin', None), 'last_tilt', None)} "
                  f"fingers {fin}", flush=True)
            if hasattr(arm_, "_gripper_quat_from_flange"):
                qa = arm_._gripper_quat_from_flange()
                print(f"     close axis cmd {np.round(es.rotate(q, (0, 1, 0)), 2)} actual {np.round(es.rotate(qa, (0, 1, 0)), 2)}; "
                      f"finger dir cmd {np.round(es.rotate(q, (0, 0, -1)), 2)} actual {np.round(es.rotate(qa, (0, 0, -1)), 2)}; "
                      f"cand {getattr(arm_.kin, 'last_cand', None)} q {np.round(np.degrees(arm_.art.get_joint_positions()[arm_.i_arm]), 0)} q_target {np.round(np.degrees(arm_.q_target), 0)}", flush=True)
            from pxr import Usd as _U, UsdPhysics as _P
            if getattr(arm_, "spec", None) and sc.st.GetPrimAtPath(arm_.root):
                for bp in _U.PrimRange(sc.st.GetPrimAtPath(arm_.root)):
                    if bp.HasAPI(_P.RigidBodyAPI) and bp.GetName() in getattr(arm_, "spec", {}).get("pad_names", ("link7", "link8", "tip_left", "tip_right", "panda_leftfinger", "panda_rightfinger")):
                        bm, bx = es.aabb(bp)
                        print(f"     finger {bp.GetName()} {np.round(bm, 3)} .. {np.round(bx, 3)}", flush=True)
            if getattr(self, "pull", None) is not None:
                pm, px = es.aabb(sc.st.GetPrimAtPath(self.pull_body))
                print(f"     pull handle {np.round(pm, 3)} .. {np.round(px, 3)} (meant centre {np.round(self.pull['centre'], 3)})", flush=True)
                from pxr import UsdGeom as _G
                hp = sc.st.GetPrimAtPath(self.pull_body)
                print(f"     handle ops {[(o.GetOpName(), np.round(np.array(o.Get())[3,:3], 3) if o.GetOpType()==_G.XformOp.TypeTransform else o.Get()) for o in _G.Xformable(hp).GetOrderedXformOps()]}"
                      f" body origin {np.round(np.array(es.world_mat(sc.st, self.drawer['body1'][0]))[3, :3], 3)}"
                      f" body ops {[o.GetOpName() for o in _G.Xformable(sc.st.GetPrimAtPath(self.drawer['body1'][0])).GetOrderedXformOps()]}", flush=True)
        if os.environ.get("D3_SNAP"):
            _snap(sc, os.environ["D3_SNAP"], tip + np.array([0.28, -0.08, 0.03]), tip)
            _snap(sc, os.environ["D3_SNAP"].replace(".png", "_top.png"), tip + np.array([0.0, -0.06, 0.30]), tip)
        if os.environ.get("D3_SNAP") and sc.st.GetPrimAtPath(f"{L.root}/fingerL"):
            fl = np.array(es.world_mat(sc.st, f"{L.root}/fingerL").ExtractTranslation())
            fr = np.array(es.world_mat(sc.st, f"{L.root}/fingerR").ExtractTranslation())
            print(f"   D3 grasp tip {np.round(tip, 3)} fingers {np.round(fl, 3)} {np.round(fr, 3)} lip z {h['zlo']:.3f}-{h['zhi']:.3f}", flush=True)
        _phase("pull")
        use_obj_drop = (self.variant == "obj" and not getattr(self, "_use_dev_drop", False))
        pull = min(0.095, abs(self.open_v) * 0.95) if not use_obj_drop else min(0.13, abs(self.open_v) * 0.9)
        L.move(tip + d * pull, q, speed=0.03)
        _phase("after-pull")
        v = es.asset_patches.joint_value(sc.st, self.drawer)
        if os.environ.get("D3_SNAP3"):
            _snap(sc, os.environ["D3_SNAP3"], L.tip() + np.array([0.30, -0.10, 0.05]), L.tip())
            _snap(sc, os.environ["D3_SNAP3"].replace(".png", "_top.png"), L.tip() + np.array([0.0, 0.02, 0.30]), L.tip())
        if os.environ.get("EVOTABLE_VERBOSE"):
            from pxr import UsdPhysics as _UP
            kb = [b for b in self.kit.bodies if b != self.drawer["body1"][0]]
            kp = np.array(es.world_mat(sc.st, kb[0]).ExtractTranslation())
            dp = np.array(es.world_mat(sc.st, self.drawer["body1"][0]).ExtractTranslation())
            masses = {b.split("/")[-1]: _UP.MassAPI(sc.st.GetPrimAtPath(b)).GetMassAttr().Get() for b in self.kit.bodies}
            print(f"   D3 after pull: cabinet body {kb[0].split('/')[-1]} at {np.round(kp, 3)} drawer body at {np.round(dp, 3)} masses {masses}", flush=True)
        print(f"   D3 pulled drawer to {v:.3f} (hand cmd {np.round(tip + d * pull, 3)} got {np.round(L.tip(), 3)})", flush=True)
        # right hand: put the items in the exposed part of the drawer
        dmn, dmx = es.aabb(sc.st.GetPrimAtPath(self.drawer["body1"][0]))
        s_in = h["face"] + pull - 0.045 - (0.015 if use_obj_drop else 0.0)  # middle of the exposed opening
        ref = h["c"] + d * (s_in - h["c"] @ d)
        for k, o in enumerate(self.items):
            if use_obj_drop:  # wide drawer: three slots spread across the drawer box, inset 6 cm from its
                # side walls and kept 9 cm right of the left hand; the marker lies front-to-back
                dpts = es.mesh_points_world(sc.st, self.drawer["body1"][0])
                if os.environ.get("D3_FLOOR_SLOT", "1") == "1":
                    # the tray's floor, not the (wider) front panel: points within 1 cm of the drawer's lowest point,
                    # behind the front panel; an item released beside the tray falls to the table
                    zf = dpts[:, 2].min()
                    fl = dpts[(dpts[:, 2] < zf + 0.01) & ((dpts @ d) < h["face"] - 0.01)]
                    dl = (fl if len(fl) > 8 else dpts)[:, :2] @ lat[:2]
                    lo_ = max(dl.min() + 0.04, lat_pt + 0.10)
                    hi_ = dl.max() - 0.04
                    frac = 0.5 if len(self.items) == 1 else [0.0, 0.5, 1.0][k]
                    # along the pull: over the tray floor as it lies now (opened), a few cm behind its front end
                    # (the unit's front panel stands well ahead of its tray, so face + pull overshoots the tray)
                    fd_ = (fl if len(fl) > 8 else dpts) @ d
                    s_slot = min(s_in, float(fd_.max()) - float(os.environ.get("D3_FLOOR_IN", 0.035)))
                    s_slot = max(s_slot, float(fd_.min()) + 0.03)
                    ref = h["c"] + d * (s_slot - h["c"] @ d)
                    if os.environ.get("EVOTABLE_VERBOSE"):
                        fd = (fl if len(fl) > 8 else dpts) @ d
                        print(f"   D3 tray floor lat {dl.min():.3f}..{dl.max():.3f} ({len(fl)} pts) slot range {lo_:.3f}..{hi_:.3f} "
                              f"along-d floor {fd.min():.3f}..{fd.max():.3f} s_in {s_in:.3f} face {h['face']:.3f} "
                              f"front {h['front']:.3f} floor z {zf:.3f} drawer v {es.asset_patches.joint_value(sc.st, self.drawer):.3f}", flush=True)
                else:
                    dl = dpts[:, :2] @ lat[:2]
                    lo_ = max(dl.min() + 0.06, lat_pt + 0.09)
                    hi_ = dl.max() - 0.06
                    frac = 1.0 if len(self.items) == 1 else [0.0, 0.5, 1.0][k]
                xy = ref + lat * (lo_ + max(0.0, hi_ - lo_) * frac - h["c"] @ lat)
                yaw_k = math.degrees(math.atan2(-d[0], d[1]))
            else:   # slots spread over the drawer's right part, 12 cm clear of the left hand (a real palm is wide)
                lo_, hi_ = lat_pt + 0.12, h["lat_hi"] - 0.05
                n_ = len(self.items)
                f1 = float(os.environ.get("D3_SLOT_FRAC", 1.0))
                lk = lo_ + (hi_ - lo_) * f1 if n_ == 1 else lo_ + (hi_ - lo_) * k / (n_ - 1)
                xy = ref + lat * (lk - h["c"] @ lat)
                yaw_k = math.degrees(math.atan2(-lat[0], lat[1]))
            yaw_k += float(os.environ.get("D3_PLACE_YAW", 0.0))
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   D3 drawer before pick {es.asset_patches.joint_value(sc.st, self.drawer):.3f} L tip {np.round(L.tip(), 3)}", flush=True)
            opts = None
            if os.environ.get("D3_PICK_ALIGNED", "1") == "1":   # every drawer variant (Dev cube too: YAM dropped it)
                # pick the block with the fingers already closing along the place direction (across whichever of its
                # sides lies that way), so the hand does not turn the held block on the way: a block turned in the
                # YAM's grasp drops out of the drawer at release
                gopts = es.grasp_options(o)
                gc = next((c for c in gopts if c[0] == "centre"), gopts[0])
                cands = [(gc[0], gc[1], gc[2] + a) for a in (0.0, 90.0, 180.0, -90.0)]
                best = min(cands, key=lambda c: abs(_wrap180(c[2] - yaw_k)))
                opts = [("aligned", best[1], best[2])] + gopts
            if es.pick(R, o, options=opts) is not None:
                if os.environ.get("EVOTABLE_VERBOSE"):
                    print(f"   D3 drawer before place {es.asset_patches.joint_value(sc.st, self.drawer):.3f} L tip {np.round(L.tip(), 3)}", flush=True)
                es.place(R, o, xy[:2], support_z=dmn[2] + 0.006, clearance=0.012, yaw=yaw_k,
                         release_width=0.055,
                         recenter=int(os.environ.get("D3_RECENTER", 0)))
                if os.environ.get("EVOTABLE_VERBOSE"):
                    arm_ = getattr(R, "active", R)
                    print(f"   D3 placed {o.name}: hand tip {np.round(R.tip(), 3)} drawer z {dmn[2]:.3f}..{dmx[2]:.3f} "
                          f"unreach {getattr(arm_, 'unreachable', None)}", flush=True)
        if os.environ.get("D3_SNAP2"):
            c_ = (dmn + dmx) / 2
            _snap(sc, os.environ["D3_SNAP2"], c_ + np.array([0.35, -0.45, 0.35]), c_)
            for o in self.items:
                print(f"   D3 item {o.name} ctr {np.round(_ctr(o), 3)} drawer box {np.round(dmn, 3)} {np.round(dmx, 3)}", flush=True)
        es.retreat(R, 0.35)
        # let go: the spring shuts the drawer
        L.open(60, width=0.05)
        # back off along the pull direction as far as the arm reaches (a unit near the robot leaves little room),
        # then up
        for back in (0.06, 0.04, 0.025):
            try:
                L.move(L.tip() + d * back, speed=0.1)
                break
            except _ra.Unreachable:
                pass
        for up in (0.10, 0.06, 0.03):
            try:
                L.move(L.tip() + np.array([0, 0, up]))
                break
            except _ra.Unreachable:
                pass
        sc.step(240)
        if abs(es.asset_patches.joint_value(sc.st, self.drawer)) > 0.008:
            # Gentle push-shut if cabinet friction stalled the drawer a few cm shy of closed
            try:
                h2 = self._handle(sc)
                p_in = h2["c"] + d * (h2["front"] + 0.045 - h2["c"] @ d)
                p_in[2] = h2["z"]
                L.close(30)
                L.move(p_in, q, speed=0.08)
                L.move(p_in - d * 0.09, q, speed=0.04)
                L.move(p_in + np.array([0, 0, 0.08]), q, speed=0.1)
                sc.step(180)
            except Exception:  # noqa: BLE001
                pass

    def check(self, sc):
        if self.variant in ("task", "all"):
            return self._check_box(sc)
        v = es.asset_patches.joint_value(sc.st, self.drawer)
        closed = abs(v) <= 0.01
        b0_path = self.drawer["body0"][0]
        b0_mn, b0_mx = es.aabb(sc.st.GetPrimAtPath(b0_path))
        cab_upright = bool(_is_upright_3d_prim(sc.st, b0_path, self.cab_up0, 0.90) and -0.02 <= float(b0_mn[2]) <= 0.025 and sc.table.contains(_box_ctr((b0_mn, b0_mx))[:2], margin=-0.02))
        ins = [_inside_body(sc, o, self.drawer["body1"][0], top_margin=0.0, up_local=self.drawer_up0) for o in self.items]
        return _result(ins, [closed, cab_upright], drawer=round(v, 4), cab_upright=cab_upright)


def _snap(sc, path, pos, look):
    """Debug render from an arbitrary camera."""
    import omni.replicator.core as rep
    from PIL import Image
    cam = rep.create.camera(position=tuple(float(v) for v in pos), look_at=tuple(float(v) for v in look),
                            clipping_range=(0.01, 100.0))
    rp = rep.create.render_product(cam, (640, 480))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach(rp)
    for _ in range(6):
        rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
    Image.fromarray(np.asarray(ann.get_data())[..., :3]).save(path)
    ann.detach()
    rp.destroy()


def _box_ctr(b):
    return (np.asarray(b[0]) + np.asarray(b[1])) / 2


TASKS[SpringDrawer.name] = SpringDrawer


# ---------------------------------------------------------------- D5: folding glasses with two hands
class DualFoldGlasses(FoldGlasses):
    """D5 (two-arm H02): one hand picks the glasses up by the bridge and holds them in the air, the other folds
    both temples shut, and the holding hand puts them into the basket, lenses up. Held in the air, the frame
    cannot be shoved over onto its lenses by the temple pushes (the single-arm H02 oracle tipped it every run).
    task variant (reverse): the folded glasses start in the basket; held up the same way, the temples are pushed
    open and the glasses are laid on the grey mat."""
    name = "D5_fold_glasses"
    dual = True
    REG = ((-0.06, 0.06), (-0.13, -0.05))            # in front, between the two arm bases
    TRAY = {"dev": ("storage_basket_plastic_mini_a01", (-0.17, 0.0)),
            "obj": ("storage_basket_plastic_a01", (-0.17, 0.01))}
    MAT = (0.24, 0.18)
    MAT_C = np.array([0.12, 0.02])
    HOLD = np.array([float(v) for v in os.environ.get("D5_HOLD", "0.10:-0.10").split(":")])   # left hand holds here
    HOLD_Z = float(os.environ.get("D5_HOLD_Z", 0.22))
    INSTRUCTION = {
        "dev": "Fold both arms of the glasses and put the glasses into the basket, lenses facing up.",
        "obj": "Fold both arms of the glasses and put the glasses into the basket, lenses facing up.",
        "task": "Take the glasses out of the basket, open both arms and leave them lying on the grey mat.",
    }

    def setup(self, sc, rng, variant, assets):
        os.environ.setdefault("H02_TASK", "unfold")
        super().setup(sc, rng, variant, assets)

    def _bridge_grasps(self, sc):
        """Top-down pinches on the bridge, fingers closing across the frame (front-back): the middle of the two
        temple hinges, a few mm below their height; then the lying-glasses pinches of H02."""
        hs = [es.joint_frame_world(sc.st, jd)[0] for jd in self.temples[:2]]
        mid = (hs[0] + hs[1]) / 2
        lng = hs[1][:2] - hs[0][:2]
        lng /= max(np.linalg.norm(lng), 1e-6)
        sht = np.array([-lng[1], lng[0]])
        yaw = math.degrees(math.atan2(-sht[0], sht[1]))
        mn, mx = self.g.aabb()
        opts = []
        if self._lens_z(sc) < 0.6:            # standing on the frame: the bridge is at the top, by the hinges
            for dz in (0.004, 0.010):
                opts.append((f"bridge-{dz*1000:.0f}mm", np.array([mid[0], mid[1], min(mid[2], mx[2]) - dz]), yaw))
        return opts + self._frame_grasps(sc)

    def _pin(self, sc, L):
        """Left hand pinches the bridge and keeps the glasses where they lie (no lift): held, the frame cannot
        be tipped onto its lenses or slide away while the right hand swings the temples."""
        for name, tip, yaw in self._bridge_grasps(sc)[:3]:
            q = es.yaw_quat(yaw)
            L.open(30)
            L.move(np.array([L.tip()[0], L.tip()[1], max(L.tip()[2], es.TRAVEL_Z)]))
            L.move(np.array([tip[0], tip[1], tip[2] + 0.08]), q)
            L.move(tip, q, speed=0.06)
            L.close()
            c0 = _ctr(self.g).copy()
            L.move(tip + np.array([0, 0, 0.01]), q, speed=0.03)       # does the pinch hold? (1 cm test lift)
            held = _ctr(self.g)[2] > c0[2] + 0.004
            L.move(tip, q, speed=0.03)
            print(f"   D5 pin {name} tip={np.round(tip, 3)} held={held}", flush=True)
            if held:
                return True
            L.open(30)
            L.move(L.tip() + np.array([0, 0, 0.06]))
        return False

    def oracle(self, sc):
        L, R = sc.grippers["left"], sc.grippers["right"]
        unfold = getattr(self, "unfold", False)
        mode = os.environ.get("D5_MODE", "pin")
        if mode == "pin" and not unfold:
            if not self._pin(sc, L):
                return
        else:
            if es.pick(L, self.g, options=self._bridge_grasps(sc), tries=5, lift=0.10) is None:
                return
            L.move(np.array([self.HOLD[0], self.HOLD[1], max(self.HOLD_Z, L.tip()[2])]), speed=0.10)
            sc.step(60)
        targets = [0.0] * len(self.temples) if unfold else self.folded
        zmin = 0.004 if (mode == "pin" and not unfold) else 0.02
        for rnd in range(2):
            for jd, tgt in zip(self.temples, targets):
                if abs(es.asset_patches.joint_value(sc.st, jd) - tgt) > 6.0:
                    es.push_link(R, self.g, jd, tgt, tol=4.0, z_min=zmin)
                if os.environ.get("EVOTABLE_VERBOSE"):
                    print(f"   D5 temple {jd['name'][-12:]} -> {es.asset_patches.joint_value(sc.st, jd):.1f} "
                          f"lens z {self._lens_z(sc):+.2f}", flush=True)
        R.open(30)
        R.move(np.array([0.30, -0.20, 0.30]))
        if mode == "pin" and not unfold:
            # lift by the bridge: the folded temples swing down under the frame, lenses up
            L.move(L.tip() + np.array([0, 0, 0.14]), speed=0.06)
            sc.step(120)
            if os.environ.get("EVOTABLE_VERBOSE"):
                print(f"   D5 lifted: lens z {self._lens_z(sc):+.2f}", flush=True)
        _, lng, _, _ = self._frame(sc)
        y_g = math.degrees(math.atan2(lng[1], lng[0]))
        gy = math.degrees(2 * math.atan2(L.quat.GetImaginary()[2], L.quat.GetReal()))
        if unfold:
            es.place(L, self.g, tuple(self.MAT_C), support_z=0.002 + float(os.environ.get("D5_DROP", 0.01)),
                     yaw=gy + ((0.0 - y_g + 90) % 180 - 90), release_width=0.07, recenter=2)
        else:
            y_t, c_t = _pca_yaw(sc, self.tray)
            tmn, tmx = self.tray.aabb()
            drop = float(os.environ.get("D5_DROP", 0.015))
            es.place(L, self.g, (c_t[0], c_t[1]), support_z=tmn[2] + drop, yaw=gy + ((y_t - y_g + 90) % 180 - 90),
                     release_width=0.07, recenter=2)
        sc.step(120)
        if os.environ.get("EVOTABLE_VERBOSE"):
            print(f"   D5 placed: lens z {self._lens_z(sc):+.2f} temples "
                  f"{[round(es.asset_patches.joint_value(sc.st, j), 1) for j in self.temples]}", flush=True)

    def check(self, sc):
        if getattr(self, "unfold", False):
            return super().check(sc)
        st = sc.st
        folded = [abs(es.asset_patches.joint_value(st, j) - t) <= 15 for j, t in zip(self.temples, self.folded)]
        gmn, gmx = self.g.aabb()
        tmn, tmx = self.tray.aabb()
        gc = (gmn + gmx) / 2
        inside = bool(tmn[0] < gc[0] < tmx[0] and tmn[1] < gc[1] < tmx[1] and gmn[2] > tmn[2] - 0.005 and gmx[2] < tmx[2] + 0.05)
        lz = self._lens_z(sc)
        return _result(folded + [inside, lz > 0.5], lens_z=round(lz, 2))


TASKS[DualFoldGlasses.name] = DualFoldGlasses


def _on_box(o, box, margin=0.035, max_above=0.025):
    bmn, bmx = box
    mn, mx = o.aabb()
    c = (mn + mx) / 2
    return bool(bmn[0] - margin < c[0] < bmx[0] + margin and
                bmn[1] - margin < c[1] < bmx[1] + margin and
                bmn[2] + 0.002 <= mn[2] <= bmx[2] + max_above)


# ---------------------------------------------------------------- H08 (NEW, RoboWild Cafe Service)
class CafeTrayServe:
    """H08: RoboWild cafe service - place coffee cup on left half and milk jug on right half of the serving board,
    both upright. G-Obj: unseen mug & apple on wooden plate. G-Task: clear & separate from board onto left blue mat
    and right grey mat."""
    name = "H08_cafe_tray_serve"
    INSTRUCTION = {
        "dev": "Place the coffee cup on the left side and the milk jug on the right side of the wooden board, both upright.",
        "obj": "Place the cream mug on the left side and the apple on the right side of the wooden board, both upright.",
        "task": "Clear the wooden board: move the coffee cup onto the blue mat on the left and the milk jug onto the grey mat on the right, both upright.",
        "all": "Clear the wooden board: move the cream mug onto the blue mat on the left and the apple onto the grey mat on the right, both upright.",
    }
    SETS = {
        "dev": ("cutting_board_SN9N14FW83", "rw__coffee_cups", "rw__milk_jug"),
        "obj": ("cutting_board_K1NAWU4TGW", "rw__cream_mug", "food_produce_apple_c01"),
        "task": ("cutting_board_SN9N14FW83", "rw__coffee_cups", "rw__milk_jug"),
        "all": ("cutting_board_K1NAWU4TGW", "rw__cream_mug", "food_produce_apple_c01"),
    }
    LMAT = (-0.28, -0.06)
    RMAT = (0.28, -0.06)
    MAT_SZ = (0.20, 0.22)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        board_id, left_id, right_id = self.SETS[variant if variant in self.SETS else "dev"]
        bxy = (float(rng.uniform(-0.04, 0.04)), float(rng.uniform(0.06, 0.12)))
        self.board = sc.add("board", board_id, assets[board_id], xy=bxy, yaw=90.0 + float(rng.uniform(-6, 6)))
        bmn, bmx = self.board.aabb()
        bz = float(bmx[2]) + 0.002
        if variant in ("task", "all"):
            sc.add_box("blue_mat", (*self.MAT_SZ, 0.003), (*self.LMAT, 0.0015), color=COLOR_RGB["azure"], collide=False)
            sc.add_box("grey_mat", (*self.MAT_SZ, 0.003), (*self.RMAT, 0.0015), color=(0.55, 0.56, 0.58), collide=False)
            self.left_item = sc.add("cup", left_id, assets[left_id],
                                    xy=(bxy[0] - 0.085, bxy[1] + float(rng.uniform(-0.015, 0.015))),
                                    yaw=float(rng.uniform(-45, 45)), z=bz)
            self.right_item = sc.add("jug", right_id, assets[right_id],
                                     xy=(bxy[0] + 0.085, bxy[1] + float(rng.uniform(-0.015, 0.015))),
                                     yaw=float(rng.uniform(-45, 45)), z=bz)
        else:
            self.left_item = sc.add_random("cup", left_id, assets[left_id], rng, ((-0.32, -0.14), (-0.18, 0.02)), margin=0.02)
            self.right_item = sc.add_random("jug", right_id, assets[right_id], rng, ((0.14, 0.32), (-0.18, 0.02)), margin=0.02)

    def oracle(self, sc):
        g = sc.grippers["right"]
        if self.variant in ("task", "all"):
            for o, tgt in ((self.left_item, self.LMAT), (self.right_item, self.RMAT)):
                if es.pick(g, o) is not None:
                    es.place(g, o, sc.frame.F(np.array(tgt)), support_z=0.004, recenter=2)
            return
        bmn, bmx = self.board.aabb()
        bc = sc.frame.Finv((bmn[:2] + bmx[:2]) / 2)
        for o, dx in ((self.left_item, -0.085), (self.right_item, 0.085)):
            if es.pick(g, o) is not None:
                es.place(g, o, sc.frame.F(np.array([bc[0] + dx, bc[1]])), support_z=float(bmx[2]) + 0.002, recenter=2)

    def check(self, sc):
        def _upright(o):
            mn, mx = o.aabb()
            return bool(mn[2] > -0.01 and (mx[2] - mn[2]) > 0.04)

        lc = _canon_ctr(sc, self.left_item)
        rc = _canon_ctr(sc, self.right_item)
        if self.variant in ("task", "all"):
            hx, hy = self.MAT_SZ[0] / 2 + 0.025, self.MAT_SZ[1] / 2 + 0.025
            l_ok = abs(lc[0] - self.LMAT[0]) <= hx and abs(lc[1] - self.LMAT[1]) <= hy and _upright(self.left_item)
            r_ok = abs(rc[0] - self.RMAT[0]) <= hx and abs(rc[1] - self.RMAT[1]) <= hy and _upright(self.right_item)
            return _result([bool(l_ok), bool(r_ok)], [bool(self.left_item.aabb()[0][2] < 0.04 and self.right_item.aabb()[0][2] < 0.04)])
        bmn, bmx = self.board.aabb()
        bc_c = sc.frame.Finv((bmn[:2] + bmx[:2]) / 2)
        l_on = _on_box(self.left_item, (bmn, bmx), margin=0.035) and lc[0] < bc_c[0] + 0.02 and _upright(self.left_item)
        r_on = _on_box(self.right_item, (bmn, bmx), margin=0.035) and rc[0] > bc_c[0] - 0.02 and _upright(self.right_item)
        order_ok = bool(lc[0] < rc[0] - 0.04)
        return _result([bool(l_on), bool(r_on), order_ok])


TASKS[CafeTrayServe.name] = CafeTrayServe


# ---------------------------------------------------------------- H09 (NEW, RoboWild Visual Category Sorting)
class CategorySort:
    """H09: Visual semantic category sorting with RoboWild & SimReady everyday objects.
    dev: food items -> left red mat, desk/utility items -> right blue mat.
    obj: completely disjoint food & desk/utility items.
    task: SWAPPED polarity (food -> right blue mat, desk/utility -> left red mat) to expose coordinate overfitting."""
    name = "H09_category_sort"
    INSTRUCTION = {
        "dev": "Sort the items on the table: put the food items on the red mat on the left, and the desk or medicine items on the blue mat on the right.",
        "obj": "Sort the items on the table: put the food items on the red mat on the left, and the desk or stationery items on the blue mat on the right.",
        "task": "Sort the items on the table: put the food items on the blue mat on the right, and the desk or medicine items on the red mat on the left.",
        "all": "Sort the items on the table: put the food items on the blue mat on the right, and the desk or stationery items on the red mat on the left.",
    }
    SETS = {
        "dev": (["food_produce_apple_c01", "sausage_2H8HNDTZ0M"], ["rw__eraser", "medicine_c04"]),
        "obj": (["muffin_5NMRT24M78", "food_produce_apple_b01"], ["medicine_a03", "stationery_marker_alcohol_box_a01"]),
        "task": (["food_produce_apple_c01", "sausage_2H8HNDTZ0M"], ["rw__eraser", "medicine_c04"]),
        "all": (["muffin_5NMRT24M78", "food_produce_apple_b01"], ["medicine_a03", "stationery_marker_alcohol_box_a01"]),
    }
    RED_C = (-0.28, 0.06)
    BLUE_C = (0.28, 0.06)
    MAT_SZ = (0.24, 0.28)
    SLOTS = [(-0.08, -0.02), (0.08, -0.02), (-0.08, 0.14), (0.08, 0.14)]

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        foods, utils = self.SETS[variant if variant in self.SETS else "dev"]
        sc.add_box("red_mat", (*self.MAT_SZ, 0.004), (*self.RED_C, 0.002), color=COLOR_RGB["red"], collide=False)
        sc.add_box("blue_mat", (*self.MAT_SZ, 0.004), (*self.BLUE_C, 0.002), color=COLOR_RGB["azure"], collide=False)
        slots = [self.SLOTS[i] for i in rng.permutation(4)]
        self.foods = []
        self.utils = []
        for k, aid in enumerate(foods):
            sx, sy = slots[k]
            self.foods.append(sc.add(f"f{k}", aid, assets[aid],
                                     xy=(sx + float(rng.uniform(-0.025, 0.025)), sy + float(rng.uniform(-0.025, 0.025))),
                                     yaw=float(rng.uniform(-45, 45))))
        for k, aid in enumerate(utils):
            sx, sy = slots[2 + k]
            self.utils.append(sc.add(f"u{k}", aid, assets[aid],
                                     xy=(sx + float(rng.uniform(-0.025, 0.025)), sy + float(rng.uniform(-0.025, 0.025))),
                                     yaw=float(rng.uniform(-45, 45))))

    def _targets(self):
        if self.variant in ("task", "all"):
            return self.BLUE_C, self.RED_C
        return self.RED_C, self.BLUE_C

    def oracle(self, sc):
        g = sc.grippers["right"]
        f_mat, u_mat = self._targets()
        f_spots = [(f_mat[0], f_mat[1] - 0.065), (f_mat[0], f_mat[1] + 0.065)]
        u_spots = [(u_mat[0], u_mat[1] - 0.065), (u_mat[0], u_mat[1] + 0.065)]
        for o, sp in list(zip(self.foods, f_spots)) + list(zip(self.utils, u_spots)):
            if es.pick(g, o) is not None:
                es.place(g, o, sc.frame.F(np.array(sp)), support_z=0.004)

    def check(self, sc):
        f_mat, u_mat = self._targets()
        hx, hy = self.MAT_SZ[0] / 2 + 0.015, self.MAT_SZ[1] / 2 + 0.015

        def _in(o, mc):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0] - mc[0]) <= hx and abs(c[1] - mc[1]) <= hy and o.aabb()[0][2] < 0.04)

        ok_f = [_in(o, f_mat) for o in self.foods]
        ok_u = [_in(o, u_mat) for o in self.utils]
        on_tbl = all(_ctr(o)[2] > 0 and sc.table.contains(_ctr(o)[:2], margin=-0.02) for o in self.foods + self.utils)
        return _result(ok_f + ok_u, [on_tbl])


TASKS[CategorySort.name] = CategorySort


# ---------------------------------------------------------------- D6 (NEW, RoboWild Dual-Arm Cooperative & Relay)
class BimanualTrayServe:
    """D6: Reach-partitioned bimanual coordination with RoboWild assets.
    dev: left arm places left-side coffee mug onto left half of central board; right arm places right-side milk jug
         onto right half of central board (each side is only reachable by its own arm on X5/YAM).
    obj: disjoint RoboWild objects (cookie & whiteboard eraser) onto a different board.
    task: BIMANUAL CROSS-SWAP HANDOVER via the central relay pad (left item must end on right blue mat, right item
          must end on left red mat - neither arm can reach the opposite mat directly!)."""
    name = "D6_bimanual_tray_serve"
    dual = True
    INSTRUCTION = {
        "dev": "Using both arms, place the mug from the left onto the left side of the central board and the milk jug from the right onto the right side of the board.",
        "obj": "Using both arms, place the muffin from the left onto the left side of the central board and the whiteboard eraser from the right onto the right side of the board.",
        "task": "Swap the two items across the table using the central grey pad as a handoff zone: move the item from the left red mat onto the right blue mat, and move the item from the right blue mat onto the left red mat.",
        "all": "Swap the apple and the marker box across the table using the central grey pad as a handoff zone: move the item from the left red mat onto the right blue mat, and move the item from the right blue mat onto the left red mat.",
    }
    SETS = {
        "dev": ("cutting_board_SN9N14FW83", "rw__cream_mug", "rw__milk_jug"),
        "obj": ("cutting_board_K1NAWU4TGW", "muffin_5NMRT24M78", "rw__eraser"),
        "task": ("cutting_board_SN9N14FW83", "muffin_5NMRT24M78", "medicine_c04"),
        "all": ("cutting_board_K1NAWU4TGW", "food_produce_apple_c01", "stationery_marker_alcohol_box_a01"),
    }
    LMAT = (-0.30, -0.08)
    RMAT = (0.30, -0.08)
    CMAT = (0.0, -0.02)
    MAT_SZ = (0.20, 0.22)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        board_id, lid, rid = self.SETS[variant if variant in self.SETS else "dev"]
        if variant in ("task", "all"):
            sc.add_box("red_mat", (*self.MAT_SZ, 0.003), (*self.LMAT, 0.0015), color=COLOR_RGB["red"], collide=False)
            sc.add_box("blue_mat", (*self.MAT_SZ, 0.003), (*self.RMAT, 0.0015), color=COLOR_RGB["azure"], collide=False)
            sc.add_box("relay_mat", (0.26, 0.20, 0.003), (*self.CMAT, 0.0015), color=(0.55, 0.56, 0.58), collide=False)
            self.board = None
            self.left_item = sc.add("left_item", lid, assets[lid],
                                    xy=(self.LMAT[0] + float(rng.uniform(-0.03, 0.03)), self.LMAT[1] + float(rng.uniform(-0.03, 0.03))),
                                    yaw=float(rng.uniform(-30, 30)))
            self.right_item = sc.add("right_item", rid, assets[rid],
                                     xy=(self.RMAT[0] + float(rng.uniform(-0.03, 0.03)), self.RMAT[1] + float(rng.uniform(-0.03, 0.03))),
                                     yaw=float(rng.uniform(-30, 30)))
        else:
            bxy = (float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.02, 0.04)))
            self.board = sc.add("board", board_id, assets[board_id], xy=bxy, yaw=90.0 + float(rng.uniform(-5, 5)))
            self.left_item = sc.add_random("left_item", lid, assets[lid], rng, ((-0.36, -0.24), (-0.18, -0.02)), margin=0.02)
            self.right_item = sc.add_random("right_item", rid, assets[rid], rng, ((0.24, 0.36), (-0.18, -0.02)), margin=0.02)

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        def _park(g, name):
            es.retreat(g, 0.25)
            px = -0.26 if name == "left" else 0.26
            g.move(np.array([px, -0.22, 0.24]))

        if self.variant in ("task", "all"):
            c_n = sc.frame.F(np.array([0.0, 0.01]))
            c_s = sc.frame.F(np.array([0.0, -0.09]))
            a_l = _arm_for(sc, arms, _ctr(self.left_item)[:2])
            a_r = "right" if a_l == "left" else "left"
            gL, gR = arms[a_l], arms[a_r]
            if es.pick(gL, self.left_item) is not None:
                es.place(gL, self.left_item, c_n, support_z=0.004)
            _park(gL, a_l)
            if es.pick(gR, self.right_item) is not None:
                es.place(gR, self.right_item, c_s, support_z=0.004)
            if es.pick(gR, self.left_item) is not None:
                es.place(gR, self.left_item, sc.frame.F(np.array(self.RMAT)), support_z=0.004)
            _park(gR, a_r)
            if es.pick(gL, self.right_item) is not None:
                es.place(gL, self.right_item, sc.frame.F(np.array(self.LMAT)), support_z=0.004)
            return
        bmn, bmx = self.board.aabb()
        bc = sc.frame.Finv((bmn[:2] + bmx[:2]) / 2)
        a_l = _arm_for(sc, arms, _ctr(self.left_item)[:2])
        a_r = _arm_for(sc, arms, _ctr(self.right_item)[:2])
        if es.pick(arms[a_l], self.left_item) is not None:
            es.place(arms[a_l], self.left_item, sc.frame.F(np.array([bc[0] - 0.07, bc[1]])), support_z=float(bmx[2]) + 0.002, recenter=2)
        _park(arms[a_l], a_l)
        if es.pick(arms[a_r], self.right_item) is not None:
            es.place(arms[a_r], self.right_item, sc.frame.F(np.array([bc[0] + 0.07, bc[1]])), support_z=float(bmx[2]) + 0.002, recenter=2)

    def check(self, sc):
        lc = _canon_ctr(sc, self.left_item)
        rc = _canon_ctr(sc, self.right_item)
        if self.variant in ("task", "all"):
            hx, hy = self.MAT_SZ[0] / 2 + 0.02, self.MAT_SZ[1] / 2 + 0.02
            l_swapped = abs(lc[0] - self.RMAT[0]) <= hx and abs(lc[1] - self.RMAT[1]) <= hy and self.left_item.aabb()[0][2] < 0.04
            r_swapped = abs(rc[0] - self.LMAT[0]) <= hx and abs(rc[1] - self.LMAT[1]) <= hy and self.right_item.aabb()[0][2] < 0.04
            return _result([bool(l_swapped), bool(r_swapped)])
        bmn, bmx = self.board.aabb()
        bc_c = sc.frame.Finv((bmn[:2] + bmx[:2]) / 2)
        l_on = _on_box(self.left_item, (bmn, bmx), margin=0.02) and lc[0] < bc_c[0] + 0.02
        r_on = _on_box(self.right_item, (bmn, bmx), margin=0.02) and rc[0] > bc_c[0] - 0.02
        return _result([bool(l_on), bool(r_on), bool(lc[0] < rc[0] - 0.03)])


TASKS[BimanualTrayServe.name] = BimanualTrayServe


# ---------------------------------------------------------------- H10 (NEW, No-Depth 3D Vertical Precision Stacking)
class StackTower:
    """H10: 3D vertical stacking without depth.
    dev: stack 3 blocks on the central green pad (red bottom -> blue middle -> orange top).
    obj: unseen colors & block aspect ratios (plum -> amber -> teal).
    task: split twin-tower shift (blue on red on left pad; orange on plum on right pad)."""
    name = "H10_stack_tower"
    INSTRUCTION = {
        "dev": "Stack the three blocks on the green pad in the center: red on the bottom, blue in the middle, and orange on top.",
        "obj": "Stack the three blocks on the green pad in the center: purple on the bottom, amber in the middle, and teal on top.",
        "task": "Build two separate two-block towers: stack the blue block on top of the red block on the left pad, and stack the orange block on top of the purple block on the right pad.",
        "all": "Build two separate two-block towers: stack the amber block on top of the purple block on the left pad, and stack the teal block on top of the pink block on the right pad.",
    }
    PAD_C = (0.0, 0.04)
    LPAD = (-0.18, 0.04)
    RPAD = (0.18, 0.04)
    PAD_SZ = (0.14, 0.14)

    def _add_block(self, sc, rng, name, size, color_key, region):
        for _ in range(300):
            x = float(rng.uniform(*region[0]))
            y = float(rng.uniform(*region[1]))
            w = sc.frame.F(np.array([x, y]))
            m = max(size[0], size[1]) / 2 + 0.032
            if not any(b[0][0] - m < w[0] < b[1][0] + m and b[0][1] - m < w[1] < b[1][1] + m for b in sc.placed):
                break
        else:
            raise RuntimeError(f"H10 could not place block {name} without overlap")
        o = sc.add_box(name, size, (x, y, size[2] / 2 + 0.0005), color=COLOR_RGB[color_key],
                       dynamic=True, mass=0.06, yaw=float(rng.uniform(-25, 25)))
        sc.placed.append(o.aabb())
        return o

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        if variant in ("task", "all"):
            sc.add_box("left_pad", (*self.PAD_SZ, 0.003), (*self.LPAD, 0.0015), color=COLOR_RGB["grassGreen"], collide=False)
            sc.add_box("right_pad", (*self.PAD_SZ, 0.003), (*self.RPAD, 0.0015), color=COLOR_RGB["grassGreen"], collide=False)
            if variant == "all":
                specs = [
                    ("b_plum", (0.052, 0.052, 0.044), "plum", ((-0.32, -0.04), (-0.20, -0.06))),
                    ("b_amber", (0.044, 0.044, 0.040), "amber", ((-0.32, 0.04), (-0.20, -0.06))),
                    ("b_pink", (0.052, 0.052, 0.044), "pink", ((0.04, 0.32), (-0.20, -0.06))),
                    ("b_teal", (0.044, 0.044, 0.040), "teal", ((-0.04, 0.32), (-0.20, -0.06))),
                ]
            else:
                specs = [
                    ("b_red", (0.056, 0.056, 0.046), "red", ((-0.32, -0.04), (-0.20, -0.06))),
                    ("b_blue", (0.046, 0.046, 0.042), "azure", ((-0.32, 0.04), (-0.20, -0.06))),
                    ("b_plum", (0.056, 0.056, 0.046), "plum", ((0.04, 0.32), (-0.20, -0.06))),
                    ("b_orange", (0.046, 0.046, 0.042), "orange", ((-0.04, 0.32), (-0.20, -0.06))),
                ]
            self.blocks = [self._add_block(sc, rng, n, sz, ck, reg) for n, sz, ck, reg in specs]
            return
        sc.add_box("center_pad", (*self.PAD_SZ, 0.003), (*self.PAD_C, 0.0015), color=COLOR_RGB["grassGreen"], collide=False)
        if variant == "obj":
            specs = [
                ("b0", (0.058, 0.058, 0.044), "plum"),
                ("b1", (0.050, 0.050, 0.042), "amber"),
                ("b2", (0.042, 0.042, 0.038), "teal"),
            ]
        else:
            specs = [
                ("b0", (0.056, 0.056, 0.046), "red"),
                ("b1", (0.048, 0.048, 0.044), "azure"),
                ("b2", (0.040, 0.040, 0.040), "orange"),
            ]
        regions = [((-0.30, -0.14), (-0.18, 0.04)), ((0.14, 0.30), (-0.18, 0.04)), ((-0.12, 0.12), (-0.20, -0.08))]
        perm = rng.permutation(3)
        self.blocks = [self._add_block(sc, rng, n, sz, ck, regions[perm[i]]) for i, (n, sz, ck) in enumerate(specs)]

    def oracle(self, sc):
        g = sc.grippers["right"]
        if self.variant in ("task", "all"):
            pairs = [(self.blocks[0], self.blocks[1], self.LPAD), (self.blocks[2], self.blocks[3], self.RPAD)]
            for base, top, pad_c in pairs:
                w_pad = sc.frame.F(np.array(pad_c))
                if es.pick(g, base, tries=3) is not None:
                    es.place(g, base, w_pad, support_z=0.004, recenter=2)
                b_ctr = _ctr(base)
                b_top = float(base.aabb()[1][2])
                if es.pick(g, top, tries=3) is not None:
                    es.place(g, top, b_ctr[:2], support_z=b_top + 0.002, recenter=2)
            return
        w_pad = sc.frame.F(np.array(self.PAD_C))
        if es.pick(g, self.blocks[0], tries=3) is not None:
            es.place(g, self.blocks[0], w_pad, support_z=0.004, recenter=2)
        for k in (1, 2):
            prev = self.blocks[k - 1]
            p_ctr = _ctr(prev)
            p_top = float(prev.aabb()[1][2])
            if es.pick(g, self.blocks[k], tries=3) is not None:
                es.place(g, self.blocks[k], p_ctr[:2], support_z=p_top + 0.002, recenter=2)

    def check(self, sc):
        def _on_pad(o, pc):
            c = _canon_ctr(sc, o)
            return bool(abs(c[0] - pc[0]) <= 0.028 and
                        abs(c[1] - pc[1]) <= 0.028 and o.aabb()[0][2] < 0.02)

        def _stacked(top, bot):
            tc, bc = _ctr(top), _ctr(bot)
            tmn, _ = top.aabb()
            _, bmx = bot.aabb()
            return bool(np.linalg.norm(tc[:2] - bc[:2]) <= 0.017 and tmn[2] >= bmx[2] - 0.008)

        if self.variant in ("task", "all"):
            r, b, p, o = self.blocks
            return _result([_on_pad(r, self.LPAD), _stacked(b, r), _on_pad(p, self.RPAD), _stacked(o, p)])
        b0, b1, b2 = self.blocks
        return _result([_on_pad(b0, self.PAD_C), _stacked(b1, b0), _stacked(b2, b1)])


TASKS[StackTower.name] = StackTower


# ---------------------------------------------------------------- H11 (NEW, Culinary Plating + Spatial Beside / Bowl Shift)
class PlateMealServe:
    """H11: Multi-item culinary plating + compound spatial 'beside' relation.
    dev: place apple and muffin onto plate, and mug upright on the grey coaster to the right of the plate.
    obj: unseen food items (red apple & sausage) on wooden plate + coffee cup on right coaster.
    task: container & side-flip shift — put apple and muffin INSIDE the bowl, and mug on the coaster to the LEFT."""
    name = "H11_plate_meal_serve"
    INSTRUCTION = {
        "dev": "Serve the meal: place the apple and the muffin onto the plate, and set the mug upright on the grey coaster to the right of the plate.",
        "obj": "Serve the meal: place the apple and the sausage onto the wooden plate, and set the coffee cup upright on the grey coaster to the right of the plate.",
        "task": "Serve the meal in the bowl: put the apple and the muffin inside the bowl, and set the mug upright on the grey coaster to the left of the bowl.",
        "all": "Serve the meal in the bowl: put the apple and the sausage inside the bowl, and set the coffee cup upright on the grey coaster to the left of the bowl.",
    }
    SETS = {
        "dev": ("plate_1ZM0P4LT9E", ["food_produce_apple_b01", "muffin_5NMRT24M78"], "mug_A07RDPW843"),
        "obj": ("rw__wooden_plate", ["food_produce_apple_c01", "sausage_2H8HNDTZ0M"], "rw__coffee_cups"),
        "task": ("bowl_TF0HE6WFDV", ["food_produce_apple_b01", "muffin_5NMRT24M78"], "mug_A07RDPW843"),
        "all": ("bowl_TF0HE6WFDV", ["food_produce_apple_c01", "sausage_2H8HNDTZ0M"], "rw__coffee_cups"),
    }
    COASTER_SZ = (0.14, 0.14)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        dish_id, food_ids, mug_id = self.SETS[variant if variant in self.SETS else "dev"]
        if variant in ("task", "all"):
            dxy = (float(rng.uniform(0.04, 0.08)), float(rng.uniform(0.05, 0.09)))
            self.coaster_c = (-0.22, dxy[1])
        else:
            dxy = (float(rng.uniform(-0.08, -0.04)), float(rng.uniform(0.05, 0.09)))
            self.coaster_c = (0.22, dxy[1])
        self.dish = sc.add("dish", dish_id, assets[dish_id], xy=dxy, yaw=float(rng.uniform(-15, 15)))
        sc.add_box("coaster", (*self.COASTER_SZ, 0.003), (*self.coaster_c, 0.0015), color=(0.55, 0.56, 0.58), collide=False)
        self.foods = [
            sc.add_random("food0", food_ids[0], assets[food_ids[0]], rng, ((-0.32, -0.08), (-0.22, -0.08)), margin=0.02, tries=300),
            sc.add_random("food1", food_ids[1], assets[food_ids[1]], rng, ((0.02, 0.24), (-0.22, -0.08)), margin=0.02, tries=300),
        ]
        mug_reg = ((0.16, 0.35), (-0.16, 0.16)) if variant in ("task", "all") else ((-0.35, -0.16), (-0.16, 0.16))
        self.mug = sc.add_random("mug", mug_id, assets[mug_id], rng, mug_reg, margin=0.015, tries=400)

    def oracle(self, sc):
        g = sc.grippers["right"]
        dmn, dmx = self.dish.aabb()
        dc = (dmn[:2] + dmx[:2]) / 2
        if self.variant in ("task", "all"):
            drop_z = float(dmx[2]) + 0.020
            offs = [(-0.022, 0.0), (0.022, 0.0)]
        else:
            drop_z = float(dmn[2]) + 0.014
            offs = [(-0.025, 0.0), (0.028, 0.0)]
        for f, (dx, dy) in zip(self.foods, offs):
            if es.pick(g, f, tries=3) is not None:
                tgt = dc + sc.frame.Fdir(np.array([dx, dy]))
                es.place(g, f, tgt, support_z=drop_z, recenter=2)
        if es.pick(g, self.mug, tries=3) is not None:
            es.place(g, self.mug, sc.frame.F(np.array(self.coaster_c)), support_z=0.004, recenter=2)

    def check(self, sc):
        dmn, dmx = self.dish.aabb()
        if self.variant in ("task", "all"):
            f_ok = [_inside(f, (dmn, dmx), top_margin=0.08) for f in self.foods]
        else:
            f_ok = [_on_box(f, (dmn, dmx), margin=0.065) for f in self.foods]
        mc = _canon_ctr(sc, self.mug)
        mmn, mmx = self.mug.aabb()
        m_upright = bool(mmn[2] > -0.01 and (mmx[2] - mmn[2]) > 0.045)
        m_ok = bool(abs(mc[0] - self.coaster_c[0]) <= self.COASTER_SZ[0] / 2 + 0.025 and
                    abs(mc[1] - self.coaster_c[1]) <= self.COASTER_SZ[1] / 2 + 0.025 and m_upright)
        return _result(f_ok + [m_ok])


TASKS[PlateMealServe.name] = PlateMealServe


# ---------------------------------------------------------------- D7 (NEW, Bimanual Cross-Reach Semantic Bin Sort)
class BimanualBinSort:
    """D7: Reach-partitioned bimanual semantic container sorting with cross-table relay.
    dev: food items -> left mini basket; desk/medicine items -> right basket (1 of each starts on opposite side!).
    obj: completely disjoint food & desk/medicine items.
    task: swapped basket polarity (food -> right basket; desk/medicine -> left basket)."""
    name = "D7_bimanual_bin_sort"
    dual = True
    INSTRUCTION = {
        "dev": "Using both arms and the central grey relay pad when needed, put both apples into the basket on the left and both packaged boxes (eraser and medicine box) into the basket on the right.",
        "obj": "Using both arms and the central grey relay pad when needed, put both food items (apple and muffin) into the basket on the left and both medicine boxes into the basket on the right.",
        "task": "Using both arms and the central grey relay pad when needed, put both apples into the basket on the right and both packaged boxes (eraser and medicine box) into the basket on the left.",
        "all": "Using both arms and the central grey relay pad when needed, put both food items (apple and muffin) into the basket on the right and both medicine boxes into the basket on the left.",
    }
    SETS = {
        "dev": (["food_produce_apple_b01", "food_produce_apple_c01"], ["rw__eraser", "medicine_c04"]),
        "obj": (["food_produce_apple_c01", "muffin_5NMRT24M78"], ["medicine_c01", "medicine_c05"]),
        "task": (["food_produce_apple_b01", "food_produce_apple_c01"], ["rw__eraser", "medicine_c04"]),
        "all": (["food_produce_apple_c01", "muffin_5NMRT24M78"], ["medicine_c01", "medicine_c05"]),
    }
    LBIN = (-0.21, 0.01)
    RBIN = (0.21, 0.01)
    BIN_SZ = (0.17, 0.13)
    RELAY = (0.0, -0.09)

    def _add_crate(self, sc, prefix, xy, color):
        bx, by = xy
        w, d = self.BIN_SZ
        wh, wt = 0.038, 0.010
        sc.add_box(f"{prefix}_base", (w, d, 0.006), (bx, by, 0.003), color=color, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_back", (w, wt, wh), (bx, by + d / 2 - wt / 2, wh / 2 + 0.006), color=color, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_front", (w, wt, wh), (bx, by - d / 2 + wt / 2, wh / 2 + 0.006), color=color, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_left", (wt, d, wh), (bx - w / 2 + wt / 2, by, wh / 2 + 0.006), color=color, dynamic=False, collide=True)
        sc.add_box(f"{prefix}_right", (wt, d, wh), (bx + w / 2 - wt / 2, by, wh / 2 + 0.006), color=color, dynamic=False, collide=True)

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        foods, utils = self.SETS[variant if variant in self.SETS else "dev"]
        # True hollow open-top sorting crates (never tip/slide, spacious for 2 items side-by-side!)
        self._add_crate(sc, "left_bin", self.LBIN, (0.24, 0.48, 0.78))
        self._add_crate(sc, "right_bin", self.RBIN, (0.30, 0.62, 0.34))
        sc.add_box("relay_mat", (0.18, 0.14, 0.003), (*self.RELAY, 0.0015), color=(0.55, 0.56, 0.58), collide=False)
        # Guaranteed non-overlapping front-row slots inside BOTH X5 and YAM reach!
        j = lambda: float(rng.uniform(-0.008, 0.008))
        l_slots = [(-0.22, -0.12), (-0.11, -0.12)]
        r_slots = [(0.22, -0.12), (0.11, -0.12)]
        if rng.random() < 0.5:
            l_slots.reverse()
        if rng.random() < 0.5:
            r_slots.reverse()
        self.foods = [
            sc.add("f0", foods[0], assets[foods[0]], xy=(l_slots[0][0] + j(), l_slots[0][1] + j()), yaw=float(rng.uniform(-15, 15))),
            sc.add("f1", foods[1], assets[foods[1]], xy=(r_slots[0][0] + j(), r_slots[0][1] + j()), yaw=float(rng.uniform(-15, 15))),
        ]
        self.utils = [
            sc.add("u0", utils[0], assets[utils[0]], xy=(l_slots[1][0] + j(), l_slots[1][1] + j()), yaw=float(rng.uniform(-15, 15))),
            sc.add("u1", utils[1], assets[utils[1]], xy=(r_slots[1][0] + j(), r_slots[1][1] + j()), yaw=float(rng.uniform(-15, 15))),
        ]

    def _bins(self):
        return (self.RBIN, self.LBIN) if self.variant in ("task", "all") else (self.LBIN, self.RBIN)

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        f_bin, u_bin = self._bins()

        def _park(g, side):
            es.retreat(g, 0.22)
            px = -0.24 if side == "left" else 0.24
            g.move(np.array([px, -0.20, 0.22]))

        def _drop_in(g, o, bn_xy, dx):
            c = sc.frame.F(np.array([bn_xy[0] + dx, bn_xy[1]]))
            es.place(g, o, c, support_z=0.012, travel_z=0.24, recenter=2)

        def _route(o, target_xy, dx):
            tw = sc.frame.F(np.array(target_xy))
            side = _arm_for(sc, arms, _ctr(o)[:2])
            t_side = _arm_for(sc, arms, tw)
            if side == t_side:
                g = arms[side]
                if es.pick(g, o, tries=3) is not None:
                    _drop_in(g, o, target_xy, dx)
                _park(g, side)
            else:
                g1, g2 = arms[side], arms[t_side]
                if es.pick(g1, o, tries=3) is not None:
                    es.place(g1, o, sc.frame.F(np.array(self.RELAY)), support_z=0.005, travel_z=0.24, recenter=2)
                _park(g1, side)
                if es.pick(g2, o, tries=3) is not None:
                    _drop_in(g2, o, target_xy, dx)
                _park(g2, t_side)

        for k, o in enumerate(self.foods):
            _route(o, f_bin, -0.038 if k == 0 else 0.038)
        for k, o in enumerate(self.utils):
            _route(o, u_bin, -0.038 if k == 0 else 0.038)

    def check(self, sc):
        f_bin, u_bin = self._bins()
        hx, hy = self.BIN_SZ[0] / 2 + 0.015, self.BIN_SZ[1] / 2 + 0.015
        def _in_crate(o, bxy):
            c = sc.frame.Finv(_ctr(o)[:2])
            return bool(abs(c[0] - bxy[0]) <= hx and abs(c[1] - bxy[1]) <= hy and o.aabb()[0][2] <= 0.045)
        ok_f = [_in_crate(o, f_bin) for o in self.foods]
        ok_u = [_in_crate(o, u_bin) for o in self.utils]
        return _result(ok_f + ok_u)


TASKS[BimanualBinSort.name] = BimanualBinSort


# ---------------------------------------------------------------- D8 (NEW, Collaborative Dual-Arm Vertical Stacking)
class BimanualTowerRelay:
    """D8: Collaborative monochrome bimanual 4-block size-ordered vertical stacking (ZERO color cues!).
    dev:  4 identical oak cubes (5.6, 4.9, 4.2, 3.5 cm) alternating L/R -> stack largest-to-smallest on central pad.
    obj:  4 identical slate cubes alternating L/R -> stack largest-to-smallest on central pad.
    task: mirror-handedness (R/L/R/L) & shifted central pad -> stack largest-to-smallest.
    all:  4 identical slate cubes, mirror-handedness (R/L/R/L) & shifted central pad."""
    name = "D8_bimanual_tower_relay"
    dual = True
    INSTRUCTION = {
        "dev": "Collaborate with both arms to build a tightly centered four-block tower on the central grey pad using all four wooden cubes, strictly ordered from largest on the bottom to smallest on top.",
        "obj": "Collaborate with both arms to build a tightly centered four-block tower on the central grey pad using all four slate cubes, strictly ordered from largest on the bottom to smallest on top.",
        "task": "Collaborate with both arms to build a tightly centered four-block tower on the shifted central grey pad using all four wooden cubes, strictly ordered from largest on the bottom to smallest on top.",
        "all": "Collaborate with both arms to build a tightly centered four-block tower on the shifted central grey pad using all four slate cubes, strictly ordered from largest on the bottom to smallest on top.",
    }
    PAD_SZ = (0.14, 0.14)

    def _add_blk(self, sc, rng, name, size, color_rgb, region):
        for _ in range(300):
            x = float(rng.uniform(*region[0]))
            y = float(rng.uniform(*region[1]))
            w = sc.frame.F(np.array([x, y]))
            m = max(size[0], size[1]) / 2 + 0.026
            if not any(b[0][0] - m < w[0] < b[1][0] + m and b[0][1] - m < w[1] < b[1][1] + m for b in sc.placed):
                break
        else:
            raise RuntimeError(f"D8 could not place {name} without overlap")
        o = sc.add_box(name, size, (x, y, size[2] / 2 + 0.0005), color=color_rgb,
                       dynamic=True, mass=0.06, yaw=float(rng.uniform(-20, 20)))
        sc.placed.append(o.aabb())
        return o

    def setup(self, sc, rng, variant, assets):
        self.variant = variant
        is_obj = variant in ("obj", "all")
        is_task = variant in ("task", "all")
        self.pad_c = (0.0, -0.05) if is_task else (0.0, 0.02)
        sc.add_box("tower_pad", (*self.PAD_SZ, 0.003), (*self.pad_c, 0.0015), color=(0.55, 0.56, 0.58), collide=False)
        l_reg = ((-0.33, -0.21), (-0.18, 0.015))
        r_reg = ((0.21, 0.33), (-0.18, 0.015))
        mono_col = (0.34, 0.42, 0.50) if is_obj else (0.72, 0.54, 0.34)
        # Tight 5mm monochrome size steps + twin fragile guard pillars flanking the central tower pad
        sizes = [
            (0.054, 0.054, 0.042),
            (0.049, 0.049, 0.040),
            (0.044, 0.044, 0.038),
            (0.039, 0.039, 0.036),
        ]
        regs = (r_reg, l_reg, r_reg, l_reg) if is_task else (l_reg, r_reg, l_reg, r_reg)
        arm_seq = ("right", "left", "right", "left") if is_task else ("left", "right", "left", "right")
        self.guards = [
            sc.add_box("guard_l", (0.024, 0.024, 0.11), (-0.115, self.pad_c[1], 0.0555), color=mono_col, dynamic=True, mass=0.04),
            sc.add_box("guard_r", (0.024, 0.024, 0.11), (0.115, self.pad_c[1], 0.0555), color=mono_col, dynamic=True, mass=0.04),
        ]
        self.blocks = []
        self.arms_seq = list(arm_seq)
        for k, (sz, reg) in enumerate(zip(sizes, regs)):
            self.blocks.append(self._add_blk(sc, rng, f"b{k}", sz, mono_col, reg))

    def oracle(self, sc):
        arms = {n: sc.grippers[n] for n in ("left", "right")}
        def _park(g, side):
            es.retreat(g, 0.28)
            px = -0.28 if side == "left" else 0.28
            g.move(np.array([px, -0.22, 0.28]))

        w_pad = sc.frame.F(np.array(self.pad_c))
        for k, blk in enumerate(self.blocks):
            side = _arm_for(sc, arms, _ctr(blk)[:2])
            g = arms[side]
            if k == 0:
                if es.pick(g, blk, tries=3) is not None:
                    es.place(g, blk, w_pad, support_z=0.004, release_width=0.072, recenter=2)
            else:
                prev = self.blocks[k - 1]
                p_ctr = _ctr(prev)
                p_top = float(prev.aabb()[1][2])
                if es.pick(g, blk, tries=3) is not None:
                    es.place(g, blk, p_ctr[:2], support_z=p_top + 0.002, release_width=0.066, recenter=2)
            _park(g, side)

    def check(self, sc):
        b0, b1, b2, b3 = self.blocks
        c0 = _canon_ctr(sc, b0)
        on_pad = bool(abs(c0[0] - self.pad_c[0]) <= 0.026 and
                      abs(c0[1] - self.pad_c[1]) <= 0.026 and b0.aabb()[0][2] < 0.02)

        def _stacked(top, bot):
            tc, bc = _ctr(top), _ctr(bot)
            tmn, _ = top.aabb()
            _, bmx = bot.aabb()
            return bool(np.linalg.norm(tc[:2] - bc[:2]) <= 0.024 and tmn[2] >= bmx[2] - 0.008)

        guards_ok = all(g.aabb()[1][2] > 0.085 for g in self.guards)
        return _result([on_pad, _stacked(b1, b0), _stacked(b2, b1), _stacked(b3, b2)], [guards_ok])


TASKS[BimanualTowerRelay.name] = BimanualTowerRelay

# RoboRSI-Gen v3.0, v4.0 & v5.0: register zero-duplication real-USD boutique tasks
import l2_tasks_v3 as _l2_v3  # noqa: E402
TASKS.update(_l2_v3.TASKS_V3)
import l2_tasks_v4 as _l2_v4  # noqa: E402
TASKS.update(_l2_v4.TASKS_V4)
import l2_tasks_v5 as _l2_v5  # noqa: E402
TASKS.update(_l2_v5.V5_TASKS)
