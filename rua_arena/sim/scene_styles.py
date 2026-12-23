"""EvoTable fixed scenes v3: 2 Dev + 4 held-out, with large scene-to-scene differences.

A scene fixes everything around the task: the environment (RoboDojo room, or a real indoor HDRI), the
floor, the TABLE (shape, size, height, material, legs), furniture and props, lights, and a PLACEMENT
PROFILE: the distribution of the rigid transform (yaw, offset) that puts the task's canonical layout on
this table. The scene itself has no random draws; per layout, the placement frame is drawn from
(seed, scene) and must keep the task's canonical footprint on the table (`prepare`). So a layout is
rebuilt from (task, variant, seed, scene) exactly, and different scenes put the same task in visibly
different places and orientations.

The world frame is the robot/camera frame: cameras and grippers do not move with the scene; the table
top is always at z = 0 and the table always contains the origin region the robot works in.

    id         set       table                          environment            placement (yaw, offset)
    dev_lab    Dev       rect 1.40 x 0.90, h 0.76      bare grey floor         identity
    dev_wood   Dev       rect 1.40 x 0.90, h 0.76      RoboDojo default room   identity
    kitchen    held out  round D 1.80, h 0.76, marble  HDRI kiara_interior     yaw any, offset <= 0.12
    office     held out  L-desk 1.7 x 1.0 + wing, h 0.73, ash   HDRI poly_haven_studio   yaw 0+-20 or 90+-15, x shift
    workshop   held out  bench 2.2 x 1.0, h 0.92, steel        HDRI carpentry_shop_02   yaw 0+-12 or 180+-12, x +-0.55
    dining     held out  oval 2.1 x 1.32, h 0.75, walnut      HDRI bush_restaurant     yaw +-40, x +-0.35, y +-0.08
"""
import hashlib
import json
import math
import os

import numpy as np

import reach
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

E = os.environ.get("RUA_ASSETS_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets")))
RB = f"{E}/assets/robodojo"
HDRI = f"{E}/assets/hdri"
ROOM_USD = {"Simple_Room_nolight": "simple_room_nolight.usd"}
CLUTTER = f"{RB}/Clutter/%s/%s/object.usdz"
REACH_Z = 0.6       # nothing of the scene may be above the table surface below this height
# the task footprint must stay inside the robot/camera working box in the world frame, whatever the
# placement: the robot base and cameras do not move with the scene, so a layout must stay reachable/visible
WORK_BOX = ((-0.78, 0.78), (-0.56, 0.62))

# ------------------------------------------------------------------ scene definitions (constants)
# furniture: (name, centre xyz, size xyz, material id or rgb)   (world frame; z = 0 is the table top)
# props:     (name, clutter category, variant, x, y, top z of the support, yaw deg, uniform scale)
# lights:    ("rect", intensity, (w, h), translate, rotate) | ("distant", intensity, rotate, rgb)
# layout:    {"yaw": [(centre, half_range), ...] choice then uniform, "dx": (lo, hi), "dy": (lo, hi),
#             "r": max offset radius (round tables)}
SCENES = {
    # ---------------------------------------------------------------- Dev (public)
    "dev_wood": {
        "set": "dev",
        "env": {
            "robowild": "objects/background/home_012/background.usda",
            "anchor": (0.0, 0.0), "robot_side": 180.0, "dome_intensity": 360,
            "rw_props": [
                ("cabinet_c", "objects/misc/walnut_closet_cabinet/fixed_base_compound/surface_contact_refined/model.usda", -1.00, 1.95, 0.0, 90.0, 1.0),
                ("bookcase",  "objects/misc/modular_award_bookcase/source_fullres_dds_ceiling_wash/model.usda", 0.75, 1.95, 0.0, 0.0, 1.0),
                ("plant_l",   "objects/extwin/Plant4_1/model_Plant4_1_69323.usd", -1.40, 1.45, 0.0, 30.0, 1.0),
                ("plant_r",   "objects/extwin/Plant1_1/model_Plant1_1_69323.usd",  1.40, 1.45, 0.0, -25.0, 1.0),
                ("lamp_c",    "objects/misc/floor_lamp/model.usda",               -0.25, 1.85, 0.0, 0.0, 1.0),
                ("plant_bl",  "objects/extwin/Plant4_1/model_Plant4_1_69323.usd", -1.35, -1.65, 0.0, -20.0, 1.0),
                ("plant_br",  "objects/extwin/Plant1_1/model_Plant1_1_69323.usd",  1.35, -1.65, 0.0, 25.0, 1.0),
            ],
        },
        "table": {"kind": "rect", "size": (1.4, 0.9), "height": 0.76, "material": "material_0111",
                  "legs": "four", "leg_color": (0.25, 0.14, 0.07)},
        "lights": [
            ("rect", 6200, (1.8, 1.2), (0.0, 0.0, 1.40), (0.0, 0.0, 0.0)),
            ("rect", 5200, (2.2, 1.2), (0.0, 1.5, 1.40), (18.0, 0.0, 0.0)),
            ("rect", 4200, (1.8, 1.0), (0.0, -1.2, 1.35), (-18.0, 0.0, 0.0)),
        ],
        "layout": None,
        "note": "S-D1 v5.9: Refined warm modern parquet study (home_012) with natural ash-oak desk, bookcase, cabinet, marble wall & plants",
    },
    "dev_living": {
        "set": "holdout",
        # ArtVIP small living room; bright white matte desk in front of the sofa (v5.0 top-tier G-Scene!)
        "env": {"artvip": "small_living_room/smalllivingroom", "anchor": (5.62, 3.66), "robot_side": 0.0},
        "table": {"kind": "rect", "size": (1.4, 0.9), "height": 0.76, "material": "material_0084",
                  "legs": "four", "leg_color": (0.85, 0.85, 0.83)},
        "layout": {"yaw": [(0, 15)], "dx": (-0.10, 0.10), "dy": (-0.03, 0.03)},
        "note": "G-Scene S1: ArtVIP bright modern living room, matte white desk + TV/plants/sofa",
    },
    # ---------------------------------------------------------------- held out (private content)
    "kitchen": {
        "set": "holdout",
        # ArtVIP kitchen: round table in the open end of the kitchen, the robot looks at the island and counters
        "env": {"artvip": "kitchen/kitchen", "anchor": (2.75, 4.0), "robot_side": 180.0},
        "table": {"kind": "round", "size": (1.8, 1.8), "height": 0.76, "material": "material_0084",
                  "legs": "pedestal", "leg_color": (0.92, 0.92, 0.90)},
        "layout": {"yaw": [(0, 180)], "r": 0.12},
    },
    "dining": {
        "set": "holdout",
        # v5.9: ArtVIP dining room rotated to face dining chairs & sideboard (+Y), plus rich walnut buffet/plants on -Y wall
        "env": {
            "artvip": "dining_room/diningroom", "anchor": (2.9, 2.4), "robot_side": -90.0,
            "rw_props": [
                ("dining_buffet",  "objects/misc/walnut_closet_cabinet/fixed_base_compound/surface_contact_refined/model.usda", 0.0, -1.90, 0.0, 180.0, 1.0),
                ("dining_plant_l", "objects/extwin/Plant1_1/model_Plant1_1_69323.usd", -1.25, -1.70, 0.0, 20.0, 1.0),
                ("dining_plant_r", "objects/extwin/Plant4_1/model_Plant4_1_69323.usd",  1.25, -1.70, 0.0, -30.0, 1.0),
                ("dining_lamp",    "objects/misc/floor_lamp/model.usda",               -0.85, -1.85, 0.0, 15.0, 1.0),
            ],
        },
        "table": {"kind": "ellipse", "size": (2.1, 1.32), "height": 0.75, "material": "material_0134",
                  "legs": "four", "leg_color": (0.30, 0.18, 0.10)},
        "layout": {"yaw": [(0, 40)], "dx": (-0.35, 0.35), "dy": (-0.08, 0.08)},
    },
    "study": {
        "set": "holdout",
        # ArtVIP large (Chinese-style) living room: L-shaped desk in the open half of the room
        "env": {"artvip": "large_living_room/largelivingroom", "anchor": (2.15, 3.55), "robot_side": -90.0},
        "table": {"kind": "union", "parts": [(0.0, 0.0, 1.7, 1.0), (0.6, 0.8, 0.5, 0.6)], "height": 0.73,
                  "material": "material_0111", "legs": "panels", "leg_color": (0.25, 0.25, 0.27)},
        "layout": {"yaw": [(0, 20), (90, 15)], "dx": (-0.3, 0.3), "dy": (-0.05, 0.4)},
    },
    "parlor": {
        "set": "holdout",
        # ArtVIP kitchen with parlour: a counter-height steel bench where the sofa was, facing the kitchen
        "env": {"artvip": "kitchen_with_parlor/kitchen_with_parlor", "anchor": (4.45, 3.2), "robot_side": 0.0},
        "table": {"kind": "rect", "size": (2.2, 1.0), "height": 0.92, "material": "material_0047",
                  "legs": "frame", "leg_color": (0.15, 0.30, 0.55)},
        "layout": {"yaw": [(0, 12), (180, 12)], "dx": (-0.55, 0.55), "dy": (-0.04, 0.04)},
    },
    # ---------------------------------------------------------------- RoboWild high-quality shift rooms
    "rw_office": {
        "set": "holdout",
        "env": {
            "robowild": "objects/background/home_023.03/background.usda",
            "anchor": (3.2, 4.5), "robot_side": 180.0, "dome_intensity": 380,
            "rw_props": [
                ("bookcase", "objects/misc/modular_award_bookcase/source_fullres_dds_ceiling_wash/model.usda", -0.85, 2.35, 0.0, 0.0,   1.0),
                ("cabinet",  "objects/misc/walnut_closet_cabinet/fixed_base_compound/surface_contact_refined/model.usda", 1.15, 2.35, 0.0, 90.0, 1.0),
                ("plant_l",  "objects/extwin/Plant1_1/model_Plant1_1_69323.usd", -1.45, 1.75, 0.0, 20.0,  1.0),
                ("plant_r",  "objects/extwin/Plant4_1/model_Plant4_1_69323.usd",  1.45, 1.75, 0.0, -35.0, 1.0),
                ("lamp_bg",  "objects/misc/floor_lamp/model.usda",                0.20, 2.20, 0.0, 10.0,  1.0),
            ],
        },
        "table": {"kind": "rect", "size": (1.6, 0.96), "height": 0.76, "material": "material_0111",
                  "legs": "four", "leg_color": (0.22, 0.22, 0.24)},
        "lights": [
            ("rect", 5800,  (1.8, 1.2), (0.0, 0.1, 1.45), (0.0, 0.0, 0.0)),
            ("rect", 4500,  (2.2, 1.2), (0.0, 1.6, 1.45), (18.0, 0.0, 0.0)),
        ],
        "layout": {"yaw": [(0, 25)], "dx": (-0.22, 0.22), "dy": (-0.06, 0.06)},
        "note": "RoboWild conference/office room (home_023.03) with bookcase, walnut cabinet, floor lamp, and plants",
    },
    "rw_study": {
        "set": "holdout",
        "env": {
            "robowild": "objects/background/home_012/background.usda",
            "anchor": (0.0, 0.0), "robot_side": 180.0, "dome_intensity": 550,
            "rw_props": [
                ("cabinet_c", "objects/misc/walnut_closet_cabinet/fixed_base_compound/surface_contact_refined/model.usda", -1.05, 2.25, 0.0, 90.0, 1.0),
                ("bookcase",  "objects/misc/modular_award_bookcase/source_fullres_dds_ceiling_wash/model.usda", 0.75, 2.25, 0.0, 0.0, 1.0),
                ("plant_l",   "objects/extwin/Plant4_1/model_Plant4_1_69323.usd", -1.45, 1.65, 0.0, 30.0,  1.0),
                ("plant_r",   "objects/extwin/Plant1_1/model_Plant1_1_69323.usd",  1.45, 1.65, 0.0, -25.0, 1.0),
                ("lamp_c",    "objects/misc/floor_lamp/model.usda",               -0.25, 2.15, 0.0, 0.0,   1.0),
            ],
        },
        "table": {"kind": "ellipse", "size": (1.85, 1.15), "height": 0.75, "material": "material_0134",
                  "legs": "four", "leg_color": (0.28, 0.16, 0.09)},
        "lights": [
            ("rect", 14000, (2.0, 1.4), (0.0, 0.0, 1.35), (0.0, 0.0, 0.0)),
            ("rect", 12000, (2.4, 1.2), (0.0, 1.5, 1.35), (20.0, 0.0, 0.0)),
            ("rect", 6000,  (1.6, 1.0), (0.0, -0.8, 1.25), (-20.0, 0.0, 0.0)),
        ],
        "layout": {"yaw": [(0, 30)], "dx": (-0.25, 0.25), "dy": (-0.06, 0.06)},
        "note": "RoboWild warm walnut study/lounge (home_012) with walnut oval desk, bookcase, cabinet, and plants",
    },
    "rw_studio": {
        "set": "holdout",
        "env": {
            "robowild": "objects/background/scene051_office_final/background.usda",
            "anchor": (3.2, 4.5), "robot_side": 90.0, "dome_intensity": 600,
            "rw_props": [
                ("bookcase",  "objects/misc/modular_award_bookcase/source_fullres_dds_ceiling_wash/model.usda", -0.85, 1.75, 0.0, 175.0, 1.0),
                ("cabinet",   "objects/misc/walnut_closet_cabinet/fixed_base_compound/surface_contact_refined/model.usda", 1.10, 1.80, 0.0, 185.0, 1.0),
                ("plant_r",   "objects/extwin/Plant1_1/model_Plant1_1_69323.usd",  1.65, 1.35, 0.0, -25.0, 1.0),
                ("lamp_l",    "objects/misc/floor_lamp/model.usda",               -1.55, 1.55, 0.0, 145.0, 1.0),
            ],
        },
        "table": {"kind": "rect", "size": (1.7, 0.96), "height": 0.84, "material": "material_0047",
                  "legs": "frame", "leg_color": (0.18, 0.24, 0.32)},
        "lights": [
            ("rect", 12000, (1.6, 1.0), (0.0, 0.2, 1.85), (0.0, 0.0, 0.0)),
            ("rect", 6000,  (1.2, 0.8), (0.0, 1.5, 1.85), (15.0, 0.0, 0.0)),
        ],
        "layout": {"yaw": [(0, 20)], "dx": (-0.28, 0.28), "dy": (-0.05, 0.05)},
        "note": "RoboWild architectural studio (scene051_office_final) with steel workbench and background furniture",
    },
}
DEV_SCENES = [k for k, v in SCENES.items() if v["set"] == "dev"]
HOLDOUT_SCENES = [k for k, v in SCENES.items() if v["set"] == "holdout"]
STYLE_SETS = {"dev": DEV_SCENES, "holdout": HOLDOUT_SCENES, **{k: [k] for k in SCENES}}
ALIASES = {"desk_wood": "dev_wood"}
ARTVIP_ROOMS = f"{E}/assets/artvip/Scenes"
ROBOWILD_ROOT = f"{E}/assets/robowild"
# keep-out volume in the world frame: nothing of a room may stay here (robot, cameras, table surroundings)
ROBOT_ZONE = ((-1.0, 1.0), (-1.55, -0.30))   # x, y of the robot bases / front camera side
TABLE_PAD = 0.12                            # free margin around the table footprint
KEEP_Z = 1.55                               # above the table top (top camera at 1.3 m)

# conservative canonical footprint of each task (objects, staging spots and oracle working space)
FOOTPRINT = {
    "H07_pencils_by_card": ((-0.37, 0.37), (-0.40, 0.31)),
    "H05_laptop_space": ((-0.58, 0.62), (-0.47, 0.38)),
    "D2_notebook_from_stack": ((-0.32, 0.32), (-0.40, 0.36)),
    "D3_spring_drawer": ((-0.40, 0.40), (-0.40, 0.45)),
    "H08_cafe_tray_serve": ((-0.40, 0.40), (-0.28, 0.24)),
    "H09_category_sort": ((-0.44, 0.44), (-0.28, 0.24)),
    "D6_bimanual_tray_serve": ((-0.44, 0.44), (-0.28, 0.22)),
    "H01_lamp_on_book": ((-0.30, 0.30), (-0.30, 0.30)),
    "H10_stack_tower": ((-0.38, 0.38), (-0.24, 0.16)),
    "H11_plate_meal_serve": ((-0.38, 0.38), (-0.24, 0.18)),
    "D7_bimanual_bin_sort": ((-0.44, 0.44), (-0.24, 0.20)),
    "D8_bimanual_tower_relay": ((-0.42, 0.42), (-0.24, 0.16)),
}
DEFAULT_FOOTPRINT = ((-0.45, 0.45), (-0.40, 0.40))
# tasks whose layout must keep roughly facing the robot (a drawer unit faces the person who uses it):
# the placement yaw is drawn within +-limit instead of from the scene's yaw profile; offsets still apply
YAW_LIMIT = {
    # Single-arm (18 tasks) — keep canonical left/right/front/back consistent with camera view
    "H01_lamp_on_book": 18.0,
    "H03_unfold_basket": 15.0,
    "H04_child_safety": 12.0,
    "H05_laptop_space": 10.0,
    "H06_restore_photo": 15.0,
    "H07_pencils_by_card": 15.0,
    "H08_cafe_tray_serve": 15.0,
    "H09_category_sort": 15.0,
    "H10_stack_tower": 15.0,
    "H11_plate_meal_serve": 15.0,
    "H11_shelf_book_insert": 15.0,
    "H13_peg_in_slot": 15.0,
    "H14_size_order_lineup": 15.0,
    "H15_detour_board_push": 15.0,
    "H16_color_zone_matrix": 15.0,
    "H17_unstack_uncover": 15.0,
    "H19_shelf_tier_organize": 12.0,
    "H21_breadbox_store": 15.0,
    "H22_cutlery_align": 15.0,
    "H23_graduated_dish_stack": 15.0,
    "H24_medicine_triage": 15.0,
    "H25_marble_bowl_corral": 15.0,
    "H26_trash_bin_dispose": 15.0,
    "H27_multi_drawer_sort": 12.0,
    "H28_toolbox_unlatch_open": 12.0,
    # Dual-arm (15 v5.0 boutique tasks) — keep canonical left/right arm assignment aligned with physical arms
    "D1_carton_take_out": 8.0,
    "D2_notebook_from_stack": 8.0,
    "D3_spring_drawer": 8.0,
    "D4_pack_and_latch": 8.0,
    "D5_fold_glasses": 8.0,
    "D6_bimanual_tray_serve": 8.0,
    "D7_bimanual_bin_sort": 8.0,
    "D8_bimanual_tower_relay": 8.0,
    "D9_bimanual_block_swap": 8.0,
    "D10_bimanual_bridge_build": 8.0,
    "D12_bimanual_meal_prep": 8.0,
    "D16_bimanual_gift_pack": 8.0,
    "D18_bimanual_book_press": 8.0,
    "D19_bimanual_workshop_kit": 8.0,
    "D20_bimanual_corridor_handoff": 8.0,
    "D21_bimanual_counterweight": 8.0,
    "D22_bimanual_pallet_pack": 8.0,
    "D23_double_door_cabinet": 8.0,
    "D24_sliding_door_cabinet": 8.0,
    "D25_bimanual_tray_carry": 8.0,
    "D26_bimanual_sleeve_slide": 8.0,
    "D27_bimanual_carton_unpack": 8.0,
    "D28_bimanual_handover": 8.0,
    "D29_bimanual_swap_coasters": 8.0,
    "D30_laptop_stabilize_open": 8.0,
    "D31_drawer_kit_bimanual": 8.0,
    "D32_bimanual_pitcher_pour": 8.0,
    "D33_bimanual_sweep_dustpan": 8.0,
    "D34_bimanual_dual_sort": 8.0,
    "D35_bimanual_bar_reorient": 8.0,
}


# ------------------------------------------------------------------ helpers
def _mat(st, path, color, rough=0.5, metallic=0.0):
    m = UsdShade.Material.Define(st, path)
    s = UsdShade.Shader.Define(st, path + "/shader")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    m.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return m


def _bind(prim, m):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(m, UsdShade.Tokens.strongerThanDescendants)


def _off(st, path):
    p = st.GetPrimAtPath(path)
    if p:
        p.SetActive(False)


def _material(st, mat_id, mat_path):
    from isaacsim.replicator.behavior.utils.scene_utils import create_mdl_material
    d = f"{RB}/Material/{mat_id}"
    mdls = sorted(f for f in os.listdir(d) if f.endswith(".mdl"))
    return create_mdl_material(os.path.join(d, mdls[0]), os.path.splitext(mdls[0])[0], mat_path)


def _paint(st, prim_path, spec, tag):
    if isinstance(spec, str):
        try:
            _bind(st.GetPrimAtPath(prim_path), _material(st, spec, f"/World/scene/Looks/{tag}"))
            return spec
        except Exception as e:  # noqa: BLE001
            print(f"   scene material {spec}: {type(e).__name__}: {e}; flat grey used", flush=True)
            spec = (0.6, 0.6, 0.6)
    _bind(st.GetPrimAtPath(prim_path), _mat(st, f"/World/scene/Looks/{tag}", spec))
    return "rgb"


def _wrap(st, path, ref):
    x = UsdGeom.Xform.Define(st, path)
    kid = UsdGeom.Xform.Define(st, path + "/asset")
    kid.GetPrim().GetReferences().AddReference(ref)
    return x, kid


def _box(st, path, centre, size, collide=True):
    x = UsdGeom.Xform.Define(st, path)
    g = UsdGeom.Cube.Define(st, path + "/geom")
    g.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(g).SetScale(Gf.Vec3f(*size))
    UsdGeom.XformCommonAPI(x).SetTranslate(Gf.Vec3d(*centre))
    if collide:
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    return path + "/geom"


def _room(sc, name, floor_z):
    from evotable_sim import aabb
    st = sc.st
    x, kid = _wrap(st, "/World/scene/room", f"{RB}/Room/{name}/{ROOM_USD.get(name, 'base0.usd')}")
    sc.app.update()
    UsdGeom.Xformable(x.GetPrim()).AddScaleOp().Set(Gf.Vec3f(0.5, 0.5, 0.5))
    sc.app.update()
    t = UsdGeom.Xformable(x.GetPrim()).AddTranslateOp()
    tz = float(floor_z)
    for _ in range(5):  # the bound of a referenced asset lags one update behind a transform change
        t.Set(Gf.Vec3d(0.0, 0.0, tz))
        for _ in range(3):
            sc.app.update()
        mn, _ = aabb(x.GetPrim())
        nz = float(floor_z) - (mn[2] - tz)
        if abs(nz - tz) < 0.003:
            break
        tz = nz
    t.Set(Gf.Vec3d(0.0, 0.0, tz))
    for _ in range(3):
        sc.app.update()
    for pr in Usd.PrimRange(kid.GetPrim(), Usd.TraverseInstanceProxies()):
        if pr.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(pr).CreateKinematicEnabledAttr(True)


def _artvip_room(sc, env, table_height):
    """Reference an ArtVIP digital-twin room and move it so that `anchor` (room x, y) is under the table
    centre and the room direction `robot_side` (deg, room frame) points to the robot (world -y). Furniture
    and small fixtures in the keep-out volume are switched off; walls there are an error. The room is static
    scenery: its rigid bodies become static colliders and its joints are switched off."""
    from evotable_sim import aabb
    from pxr import PhysxSchema
    st = sc.st
    x = UsdGeom.Xform.Define(st, "/World/scene/room")
    kid = UsdGeom.Xform.Define(st, "/World/scene/room/asset")
    kid.GetPrim().GetReferences().AddReference(f"{ARTVIP_ROOMS}/{env['artvip']}.usd")
    sc.app.update()
    theta = -90.0 - float(env["robot_side"])
    xf = UsdGeom.Xformable(x.GetPrim())
    xf.AddTranslateOp(opSuffix="world").Set(Gf.Vec3d(0.0, 0.0, -float(table_height)))
    xf.AddRotateZOp().Set(theta)
    xf.AddTranslateOp(opSuffix="anchor").Set(Gf.Vec3d(-env["anchor"][0], -env["anchor"][1], 0.0))
    for _ in range(3):
        sc.app.update()
    joints = []
    for pr in Usd.PrimRange(kid.GetPrim()):
        if pr.IsA(UsdPhysics.Joint):
            joints.append(pr)
            continue
        if pr.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(pr).CreateRigidBodyEnabledAttr(False)
        if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(pr).CreateArticulationEnabledAttr(False)
    for pr in joints:
        pr.SetActive(False)
    # keep-out boxes (world): robot zone and padded table footprint, from the floor up to KEEP_Z
    hx, hy = sc.table.half_extent()
    zlo, zhi = -float(table_height) + 0.03, KEEP_Z
    boxes = [(ROBOT_ZONE[0], ROBOT_ZONE[1]), ((-hx - TABLE_PAD, hx + TABLE_PAD), (-hy - TABLE_PAD, hy + TABLE_PAD))]

    def hits(mn, mx):
        if mx[2] < zlo or mn[2] > zhi:
            return False
        return any(mn[0] < bx[1] and mx[0] > bx[0] and mn[1] < by[1] and mx[1] > by[0] for bx, by in boxes)

    removed, walls = [], []
    roots = [c for c in kid.GetPrim().GetChildren()]
    shell = [c for c in roots if c.GetName().lower().startswith("model_0") and c.GetName()[7:8].isdigit()]
    for c in roots:
        if c in shell:
            continue
        mn, mx = aabb(c)
        if np.all(np.isfinite(mn)) and hits(mn, mx):
            c.SetActive(False)
            removed.append(c.GetName())
    off = []
    for sh in shell:  # the room shell: switch off small fixtures (pendant lamps ...), refuse walls
        for pr in list(Usd.PrimRange(sh)):
            if not pr.IsA(UsdGeom.Mesh):
                continue
            mn, mx = aabb(pr)
            if not np.all(np.isfinite(mn)) or not hits(mn, mx):
                continue
            ext = mx - mn
            if mx[2] < zlo + 0.06:   # floor
                continue
            if min(ext[0], ext[1]) > 3.0:   # room-scale shell mesh (floor + walls in one): checked by rendering
                continue
            if max(ext[0], ext[1]) < 1.5 and ext[2] < 1.5:   # fixtures, decor, pendant lamps
                off.append(pr)
                removed.append(pr.GetName())
            else:
                walls.append(f"{pr.GetName()} mn {np.round(mn, 2)} mx {np.round(mx, 2)}")
    for pr in off:
        pr.SetActive(False)
    if walls:
        raise RuntimeError(f"room {env['artvip']}: structure inside the keep-out volume: " + "; ".join(walls[:4]))
    # our own (invisible) floor collider at the room floor, so dropped objects land where the room floor is
    f = st.GetPrimAtPath("/World/floor")
    if f:
        UsdGeom.XformCommonAPI(f).SetTranslate(Gf.Vec3d(0, 0, -float(table_height) - 0.01))
        UsdGeom.Imageable(f).MakeInvisible()
    _off(st, "/World/sun")
    for prop in env.get("rw_props", []):
        name, rel_usd, px, py, z_off, yaw, scale = prop
        _rw_prop(sc, name, rel_usd, px, py, -float(table_height) + float(z_off), yaw=yaw, scale=scale)
    d = st.GetPrimAtPath("/World/dome")
    if d:
        UsdLux.DomeLight(d).GetIntensityAttr().Set(250)
    return {"room": env["artvip"], "theta": round(theta, 1), "removed": sorted(set(removed))}


def _rw_prop(sc, name, rel_usd, x, y, floor_z, yaw=0.0, scale=1.0):
    """Place a static RoboWild furniture/decor USD on the room floor behind the table."""
    from evotable_sim import aabb
    from pxr import PhysxSchema
    st = sc.st
    full = f"{ROBOWILD_ROOT}/{rel_usd}"
    if not os.path.isfile(full):
        return
    xf, kid = _wrap(st, f"/World/scene/rw_{name}", full)
    sc.app.update()
    kxf = UsdGeom.Xformable(kid.GetPrim())
    kxf.AddRotateZOp().Set(float(yaw))
    if abs(scale - 1.0) > 1e-4:
        kxf.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    for _ in range(2):
        sc.app.update()
    mn, mx = aabb(kid.GetPrim())
    if np.all(np.isfinite(mn)):
        UsdGeom.Xformable(xf.GetPrim()).AddTranslateOp().Set(
            Gf.Vec3d(float(x) - (mn[0] + mx[0]) / 2, float(y) - (mn[1] + mx[1]) / 2, float(floor_z) - mn[2]))
    for _ in range(2):
        sc.app.update()
    for pr in Usd.PrimRange(kid.GetPrim(), Usd.TraverseInstanceProxies()):
        if pr.IsA(UsdPhysics.Joint):
            pr.SetActive(False)
            continue
        if pr.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(pr).CreateRigidBodyEnabledAttr(False)
        if pr.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(pr).CreateCollisionEnabledAttr(False)
        if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(pr).CreateArticulationEnabledAttr(False)


def _robowild_room(sc, env, table_height):
    """Reference a RoboWild indoor room shell + optional background furniture props."""
    from evotable_sim import aabb
    from pxr import PhysxSchema
    st = sc.st
    x = UsdGeom.Xform.Define(st, "/World/scene/room")
    kid = UsdGeom.Xform.Define(st, "/World/scene/room/asset")
    kid.GetPrim().GetReferences().AddReference(f"{ROBOWILD_ROOT}/{env['robowild']}")
    sc.app.update()
    theta = -90.0 - float(env.get("robot_side", 180.0))
    xf = UsdGeom.Xformable(x.GetPrim())
    xf.AddTranslateOp(opSuffix="world").Set(Gf.Vec3d(0.0, 0.0, -float(table_height)))
    xf.AddRotateZOp().Set(theta)
    ax, ay = env.get("anchor", (0.0, 0.0))
    xf.AddTranslateOp(opSuffix="anchor").Set(Gf.Vec3d(-float(ax), -float(ay), 0.0))
    for _ in range(3):
        sc.app.update()
    # Align lowest floor vertex cleanly to -table_height if room floor wasn't at z=0
    mn, _ = aabb(x.GetPrim())
    if np.all(np.isfinite(mn)) and abs(mn[2] - (-float(table_height))) > 0.05:
        dz = -float(table_height) - mn[2]
        for op in xf.GetOrderedXformOps():
            if op.GetOpName() == "xformOp:translate:world":
                op.Set(Gf.Vec3d(0.0, 0.0, -float(table_height) + dz))
                break
        for _ in range(2):
            sc.app.update()
    joints = []
    for pr in Usd.PrimRange(kid.GetPrim()):
        if pr.IsA(UsdPhysics.Joint):
            joints.append(pr)
            continue
        if pr.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(pr).CreateRigidBodyEnabledAttr(False)
        if pr.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(pr).CreateCollisionEnabledAttr(False)
        if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(pr).CreateArticulationEnabledAttr(False)
    for pr in joints:
        pr.SetActive(False)
    for prop in env.get("rw_props", []):
        name, rel_usd, px, py, z_off, yaw, scale = prop
        _rw_prop(sc, name, rel_usd, px, py, -float(table_height) + float(z_off), yaw=yaw, scale=scale)
    f = st.GetPrimAtPath("/World/floor")
    if f:
        UsdGeom.XformCommonAPI(f).SetTranslate(Gf.Vec3d(0, 0, -float(table_height) - 0.01))
        UsdGeom.Imageable(f).MakeInvisible()
    _off(st, "/World/sun")
    d = st.GetPrimAtPath("/World/dome")
    if d:
        UsdLux.DomeLight(d).GetIntensityAttr().Set(float(env.get("dome_intensity", 500)))
    return {"room": env["robowild"], "theta": round(theta, 1), "props": len(env.get("rw_props", []))}


def _dome(st, texture, intensity, yaw=0.0):
    d = UsdLux.DomeLight.Define(st, "/World/scene/background")
    d.CreateIntensityAttr(intensity)
    d.CreateTextureFileAttr().Set(Sdf.AssetPath(texture))
    d.CreateTextureFormatAttr().Set(UsdLux.Tokens.latlong)
    if yaw:
        UsdGeom.XformCommonAPI(d.GetPrim()).SetRotate(Gf.Vec3f(0, 0, float(yaw)))
    _off(st, "/World/dome")
    _off(st, "/World/sun")


def _lights(st, spec):
    for k, l in enumerate(spec):
        if l[0] == "rect":
            _, inten, (w, h), tr, rot = l
            r = UsdLux.RectLight.Define(st, f"/World/scene/light{k}")
            r.CreateIntensityAttr(inten)
            r.CreateWidthAttr(w)
            r.CreateHeightAttr(h)
            UsdGeom.XformCommonAPI(r.GetPrim()).SetTranslate(Gf.Vec3d(*tr))
            UsdGeom.XformCommonAPI(r.GetPrim()).SetRotate(Gf.Vec3f(*rot))
        else:
            _, inten, rot, rgb = l
            d = UsdLux.DistantLight.Define(st, f"/World/scene/light{k}")
            d.CreateIntensityAttr(inten)
            d.CreateColorAttr(Gf.Vec3f(*rgb))
            UsdGeom.XformCommonAPI(d.GetPrim()).SetRotate(Gf.Vec3f(*rot))


def _table_uv(st):
    """Planar UVs on the table meshes so that textured MDL materials map onto the top."""
    root = st.GetPrimAtPath("/World/table")
    for pr in Usd.PrimRange(root):
        if pr.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(pr)
            pts = m.GetPointsAttr().Get()
            pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            pv.Set([Gf.Vec2f(float(p[0]) * 1.5, float(p[1]) * 1.5) for p in pts])


def _legs(st, shape, height, kind, color):
    """Visual table base (no collision): it is below the table top and never in the arm's way."""
    if not kind:
        return
    mat = _mat(st, "/World/scene/Looks/legs", color, rough=0.5, metallic=0.3 if kind == "frame" else 0.0)
    th = shape.thickness
    h = height - th
    zc = -th - h / 2
    paths = []
    if kind == "pedestal":
        c = UsdGeom.Cylinder.Define(st, "/World/scene/leg_column")
        c.CreateRadiusAttr(0.07)
        c.CreateHeightAttr(h)
        UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(0, 0, zc))
        b = UsdGeom.Cylinder.Define(st, "/World/scene/leg_base")
        b.CreateRadiusAttr(0.35)
        b.CreateHeightAttr(0.04)
        UsdGeom.XformCommonAPI(b).SetTranslate(Gf.Vec3d(0, 0, -height + 0.02))
        paths = ["/World/scene/leg_column", "/World/scene/leg_base"]
    else:
        polys = shape.polygons()
        corners = []
        for poly in polys:
            ctr = poly.mean(axis=0)
            if len(poly) == 4:
                pts = poly
            else:  # round-ish: four legs at 70% radius on the diagonals
                pts = [ctr + (poly[int(len(poly) * f)] - ctr) * 0.72 for f in (0.125, 0.375, 0.625, 0.875)]
            for p in pts:
                corners.append(ctr + (np.asarray(p) - ctr) * (0.92 if len(poly) == 4 else 1.0))
        w = 0.06 if kind != "panels" else 0.04
        for k, p in enumerate(corners):
            paths.append(_box(st, f"/World/scene/leg{k}", (float(p[0]), float(p[1]), zc), (w, w, h), collide=False))
        if kind == "frame":  # stretchers of a workbench
            hx, hy = shape.half_extent()
            paths.append(_box(st, "/World/scene/shelf_low", (0, 0, -height + 0.18), (2 * hx * 0.92, 2 * hy * 0.9, 0.03),
                              collide=False))
    for p in paths:
        _bind(st.GetPrimAtPath(p), mat)


def _floor(st, z, spec):
    p = _box(st, "/World/scene/floor", (0, 0, z - 0.01), (12, 12, 0.02))
    _paint(st, p, spec, "floor")
    _off(st, "/World/floor")


def _furniture(sc, name, centre, size, spec):
    p = _box(sc.st, f"/World/scene/{name}", centre, size)
    _paint(sc.st, p, spec, f"furn_{name}")


def _prop(sc, name, cat, var, x, y, top, yaw, scale):
    from evotable_sim import aabb, select_physx_variant
    st = sc.st
    xf, kid = _wrap(st, f"/World/scene/{name}", CLUTTER % (cat, var))
    sc.app.update()
    select_physx_variant(kid.GetPrim())
    UsdGeom.Xformable(kid.GetPrim()).AddRotateZOp().Set(float(yaw))
    UsdGeom.Xformable(kid.GetPrim()).AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    for _ in range(2):
        sc.app.update()
    mn, mx = aabb(kid.GetPrim())
    UsdGeom.Xformable(xf.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(x - (mn[0] + mx[0]) / 2, y - (mn[1] + mx[1]) / 2, top - mn[2]))
    for _ in range(2):
        sc.app.update()
    for pr in Usd.PrimRange(kid.GetPrim(), Usd.TraverseInstanceProxies()):
        if pr.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(pr).CreateRigidBodyEnabledAttr(False)
        if pr.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(pr).CreateCollisionEnabledAttr(False)


def _resolve(scene):
    scene = ALIASES.get(scene, scene)
    if scene not in SCENES:
        raise KeyError(f"unknown scene {scene!r}; have {sorted(SCENES)}")
    return scene


def table_shape(scene):
    from evotable_sim import TableShape
    t = SCENES[_resolve(scene)]["table"]
    return TableShape(t["kind"], t.get("size", (1.0, 1.0)), parts=t.get("parts"))


# ------------------------------------------------------------------ build
def apply(sc, scene, rng=None, clutter=None):
    """Build a fixed scene right after Scene.reset() and before the task setup (no random draws)."""
    if scene in (None, "none"):
        return {"scene": "none"}
    scene = _resolve(scene)
    spec = SCENES[scene]
    st = sc.st
    t = spec["table"]
    rec = {"scene": scene, "set": spec["set"], "table": {"kind": t["kind"], "size": t.get("size"),
                                                          "parts": t.get("parts"), "height": t["height"]}}
    UsdGeom.Xform.Define(st, "/World/scene")
    floor_z = -t["height"]
    if t["kind"] != "rect" or tuple(t["size"]) != (1.4, 0.9):
        sc.set_table(table_shape(scene))
        _table_uv(st)
    env = spec.get("env")
    if env and "artvip" in env:
        rec["room"] = _artvip_room(sc, env, t["height"])
    elif env and "robowild" in env:
        rec["room"] = _robowild_room(sc, env, t["height"])
    elif env and "room" in env:
        _room(sc, env["room"], floor_z)
        _dome(st, f"{RB}/Background/brown_photostudio_02_4k.hdr", env.get("hdr", 1000))
        f = st.GetPrimAtPath("/World/floor")
        if f:  # keep a collider at the floor, but do not show the slab
            UsdGeom.XformCommonAPI(f).SetTranslate(Gf.Vec3d(0, 0, floor_z - 0.01))
            UsdGeom.Imageable(f).MakeInvisible()
    elif env and "hdri" in env:
        _dome(st, f"{HDRI}/{env['hdri']}_2k.hdr", env.get("intensity", 1000), env.get("yaw", 0.0))
        _floor(st, floor_z, spec.get("floor", (0.5, 0.5, 0.5)))
        rec["hdri"] = env["hdri"]
    if "material" in t:
        rec["table_material"] = _paint(st, "/World/table", t["material"], "table")
    _legs(st, sc.table, t["height"], t.get("legs"), t.get("leg_color", (0.3, 0.3, 0.3)))
    _lights(st, spec.get("lights", []))
    for f in spec.get("furniture", []):
        _furniture(sc, *f)
    for p in spec.get("props", []):
        try:
            _prop(sc, *p)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"scene {scene}: prop {p[0]} failed: {type(e).__name__}: {e}") from e
    bad = check_clearance(sc, scene)
    if bad:
        raise RuntimeError(f"scene {scene}: " + "; ".join(bad))
    return rec


def sample_frame(scene, task, seed, tries=400, variant=None):
    """Placement frame of a task layout on a scene's table, drawn from (seed, scene); the task's canonical
    footprint must lie on the table with a 3 cm margin and inside WORK_BOX, and the task's reach footprint
    must be reachable by every robot of the task's class (reach.py). Identity for scenes without a placement
    profile. With `variant`, the footprint is the measured one of that variant (reach.table_extent: object
    extents and table-level oracle points) instead of the conservative FOOTPRINT box, and the reach footprint
    is that variant's arm-trace footprint."""
    from evotable_sim import Frame
    scene = _resolve(scene)
    prof = SCENES[scene].get("layout")
    if not prof:
        return Frame()
    shape = table_shape(scene)
    measured = reach.table_extent(task, variant) if variant else None
    (x0, x1), (y0, y1) = measured or FOOTPRINT.get(task, DEFAULT_FOOTPRINT)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [(x0 + x1) / 2, y0], [(x0 + x1) / 2, y1],
                        [x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]])
    salt = int.from_bytes(hashlib.sha256(f"frame|{scene}".encode()).digest()[:4], "big")
    rng = np.random.default_rng([int(seed), salt])
    tcls = reach.task_class(task)
    # Keep shift rooms meaningfully translated/rotated (breaking Dev coordinate memorization)
    # while staying inside both robots' kinematics and clear of fixed robot bases.
    max_dx = 0.05 if tcls == "dual" else 0.10
    dy_lo, dy_hi = (0.00, 0.04) if tcls == "dual" else (-0.03, 0.05)
    for scale in (1.0, 0.6, 0.3, 0.0):
        n_tries = tries if scale == 1.0 else 120
        for _ in range(n_tries):
            if scale == 0.0:
                theta, tx, ty = 0.0, 0.0, 0.0
            else:
                c, half = prof["yaw"][int(rng.integers(len(prof["yaw"])))]
                theta = float(c + rng.uniform(-half, half))
                if task in YAW_LIMIT:
                    lim = YAW_LIMIT[task] * scale
                    theta = float(rng.uniform(-lim, lim))
                if "r" in prof:
                    r_cap = min(float(prof["r"]), max_dx) * scale
                    a, r = rng.uniform(0, 2 * math.pi), r_cap * math.sqrt(rng.uniform())
                    tx, ty = float(r * math.cos(a)), float(np.clip(r * math.sin(a), dy_lo * scale, dy_hi * scale))
                else:
                    dx0, dx1 = prof.get("dx", (0, 0))
                    dy0, dy1 = prof.get("dy", (0, 0))
                    dx0, dx1 = max(dx0, -max_dx) * scale, min(dx1, max_dx) * scale
                    dy0, dy1 = max(dy0, dy_lo) * scale, min(dy1, dy_hi) * scale
                    if dx0 > dx1:
                        dx0, dx1 = -max_dx * scale, max_dx * scale
                    if dy0 > dy1:
                        dy0, dy1 = dy_lo * scale, dy_hi * scale
                    tx, ty = float(rng.uniform(dx0, dx1)), float(rng.uniform(dy0, dy1))
            fr = Frame(theta, tx, ty)
            w = fr.F(corners)
            (bx0, bx1), (by0, by1) = WORK_BOX
            if (np.all(shape.contains(w, margin=0.03)) and np.all((w[:, 0] >= bx0) & (w[:, 0] <= bx1))
                    and np.all((w[:, 1] >= by0) & (w[:, 1] <= by1)) and reach.layout_reachable(task, fr, variant)):
                return fr
            if scale == 0.0:
                return fr
    raise RuntimeError(f"scene {scene}: no placement of {task} fits the table")


def prepare(sc, scene, task_name, seed, variant=None):
    """Build the scene and set the task's placement frame (call after reset, before task.setup)."""
    rec = apply(sc, scene)
    if scene not in (None, "none"):
        sc.frame = sample_frame(scene, task_name, seed, variant=variant)
        rec["frame"] = sc.frame.to_dict()
    return rec


def check_clearance(sc, scene=None):
    """No scene object (furniture, prop) may be over the table top below REACH_Z."""
    from evotable_sim import aabb
    root = sc.st.GetPrimAtPath("/World/scene")
    bad = []
    if not root:
        return bad
    for prim in root.GetChildren():
        nm = prim.GetName()
        if nm in ("room", "Looks", "background", "floor", "leg_column", "leg_base") or nm.startswith(("light", "leg", "shelf_low")):
            continue
        mn, mx = aabb(prim)
        if not np.all(np.isfinite(mn)) or mx[2] < -0.005 or mn[2] > REACH_Z:
            continue
        xs = np.linspace(mn[0], mx[0], 7)
        ys = np.linspace(mn[1], mx[1], 7)
        grid = np.array([[x, y] for x in xs for y in ys])
        if np.any(sc.table.contains(grid, margin=-0.05)):
            bad.append(f"{nm} over the table: mn {np.round(mn, 3)} mx {np.round(mx, 3)}")
    return bad


def fingerprint(scene):
    scene = _resolve(scene)
    return hashlib.sha256(json.dumps(SCENES[scene], sort_keys=True, default=list).encode()).hexdigest()[:16]
