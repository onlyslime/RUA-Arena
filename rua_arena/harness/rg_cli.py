"""Sandboxed agent-side robot CLI for RoboGeneralize-RSI harnesses.

Strictly enforces the benchmark observation contract:
  - RGB images only (front + wrist camera(s); NO depth maps, NO pixel-to-3D oracle).
  - Live camera intrinsics & extrinsics (cam_to_world) + robot proprioception (state).
  - Zero simulator ground-truth state; /check returns binary task_complete only.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path


def _post(port: int, endpoint: str, payload: dict) -> dict:
    url = f"http://127.0.0.1:{port}/{endpoint}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _save_images(obs: dict, img_dir: Path, tag: str) -> dict[str, str]:
    img_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for cam, b64 in (obs.get("images") or {}).items():
        p = img_dir / f"{tag}_{cam}.png"
        p.write_bytes(base64.b64decode(b64))
        paths[cam] = str(p)
    return paths


def main() -> None:
    port = int(os.environ.get("RG_ENV_PORT", "18820"))
    img_dir = Path(os.environ.get("RG_IMG_DIR", "obs"))

    ap = argparse.ArgumentParser(prog="rg_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_look = sub.add_parser("look", help="Capture RGB images + live camera calibration + robot state (NO depth)")
    p_look.add_argument("--tag", default="obs")

    p_move = sub.add_parser("move", help="Move an arm tip to [x,y,z] (and optional roll,pitch,yaw deg)")
    p_move.add_argument("--arm", default="right")
    p_move.add_argument("--x", type=float, required=True)
    p_move.add_argument("--y", type=float, required=True)
    p_move.add_argument("--z", type=float, required=True)
    p_move.add_argument("--roll", type=float, default=None)
    p_move.add_argument("--pitch", type=float, default=None)
    p_move.add_argument("--yaw", type=float, default=None)
    p_move.add_argument("--speed", type=float, default=None)
    p_move.add_argument("--compliance", type=float, default=None)

    p_grip = sub.add_parser("gripper", help="Open or close gripper on an arm")
    p_grip.add_argument("--arm", default="right")
    p_grip.add_argument("--action", choices=["open", "close"], required=True)
    p_grip.add_argument("--width_cm", type=float, default=None)

    p_comp = sub.add_parser("compliance", help="Set arm compliance (0.1..1.0)")
    p_comp.add_argument("--arm", default="right")
    p_comp.add_argument("--value", type=float, required=True)

    p_park = sub.add_parser("park", help="Park arm(s) out of camera view")
    p_park.add_argument("--arm", default=None)

    sub.add_parser("evaluate", help="Check binary task completion (returns task_complete bool only)")

    p_det = sub.add_parser("detect", help="Segment & localize object in 3D via SAM 3.1 + DA3-GIANT pure-RGB calibrated depth")
    p_det.add_argument("--camera", default="front")
    p_det.add_argument("--query", required=True)

    p_unp = sub.add_parser("unproject", help="Unproject pixel (u, v) to 3D world (x, y, z) via multi-view DA3-GIANT depth")
    p_unp.add_argument("--camera", default="front")
    p_unp.add_argument("--u", type=float, required=True)
    p_unp.add_argument("--v", type=float, required=True)

    p_grp = sub.add_parser("grasp", help="Plan 6-DoF grasps via SAM 3.1 + DA3-GIANT + GraspGenX neural grasp planner")
    p_grp.add_argument("--camera", default="front")
    p_grp.add_argument("--query", required=True)
    p_grp.add_argument("--topk", type=int, default=5)

    args = ap.parse_args()

    if args.cmd == "look":
        obs = _post(port, "look", {"include_depth": False})
        cam_info = _post(port, "camera_info", {}).get("cameras", {})
        paths = _save_images(obs, img_dir, args.tag)
        out = {
            "cameras": obs.get("cameras", []),
            "image_paths": paths,
            "state": obs.get("state", {}),
            "camera_intrinsics": {
                k: {kk: v[kk] for kk in ("width", "height", "fx", "fy", "cx", "cy")}
                for k, v in cam_info.items()
            },
            "camera_poses": {k: v["cam_to_world"] for k, v in cam_info.items()},
        }
        print(json.dumps(out, indent=2))
    elif args.cmd == "move":
        body = {"arm": args.arm, "x": args.x, "y": args.y, "z": args.z}
        for k in ("roll", "pitch", "yaw", "speed", "compliance"):
            v = getattr(args, k)
            if v is not None:
                body[k] = v
        res = _post(port, "move", body)
        print(json.dumps(res, indent=2))
    elif args.cmd == "gripper":
        body = {"arm": args.arm, "command": args.action}
        if args.width_cm is not None:
            body["width_cm"] = args.width_cm
        res = _post(port, "gripper", body)
        print(json.dumps(res, indent=2))
    elif args.cmd == "compliance":
        res = _post(port, "set_compliance", {"arm": args.arm, "scale": args.value})
        print(json.dumps(res, indent=2))
    elif args.cmd == "park":
        body = {"arm": args.arm} if args.arm else {}
        res = _post(port, "park", body)
        print(json.dumps(res, indent=2))
    elif args.cmd == "evaluate":
        if os.environ.get("RG_ALLOW_EVALUATE", "0") != "1":
            print(json.dumps({"error": "evaluate is disabled during test episodes; verify completion visually via look"}, indent=2))
            return
        res = _post(port, "check", {})
        if "error" in res:
            print(json.dumps({"error": res["error"]}, indent=2))
            return
        if "task_complete" in res:
            print(json.dumps({"task_complete": bool(res["task_complete"])}, indent=2))
            return
        final = res.get("final") or {}
        print(json.dumps({"task_complete": bool(final.get("success", False))}, indent=2))
    elif args.cmd in ("detect", "unproject", "grasp"):
        p_port = int(os.environ.get("RG_PERCEPTION_PORT", "0") or "0")
        if p_port <= 0:
            print(json.dumps({"ok": False, "error": "external perception tools not enabled for this harness"}, indent=2))
            return
        obs = _post(port, "look", {"include_depth": False})
        cam_info = _post(port, "camera_info", {}).get("cameras", {})
        raw_imgs = obs.get("images") or {}
        cam = args.camera
        if cam not in raw_imgs or cam not in cam_info:
            print(json.dumps({"ok": False, "error": f"camera '{cam}' unavailable; available={sorted(raw_imgs.keys())}"}, indent=2))
            return
        def _pack(cn: str) -> dict:
            ci = cam_info[cn]
            return {
                "image_base64": raw_imgs[cn],
                "intrinsics": [[ci["fx"], 0.0, ci["cx"]], [0.0, ci["fy"], ci["cy"]], [0.0, 0.0, 1.0]],
                "T_world_from_cam": ci["cam_to_world"],
                "convention": "usd_opengl",
            }
        prim = _pack(cam)
        extras = [_pack(cn) for cn in sorted(raw_imgs.keys()) if cn != cam and cn in cam_info]
        if args.cmd == "unproject":
            res = _post(p_port, "unproject_pixel", dict(prim, u=args.u, v=args.v, extra_views=extras))
        elif args.cmd == "detect":
            res = _post(p_port, "segment_3d", dict(prim, text_prompt=args.query, extra_views=extras, plan_grasps=False))
        else:
            res = _post(p_port, "segment_3d", dict(prim, text_prompt=args.query, extra_views=extras, plan_grasps=True, topk=args.topk))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
