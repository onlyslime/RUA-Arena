#!/usr/bin/env python3
"""Standalone GraspGenX 6-DoF Neural Grasp Planner HTTP Server (port 18116)."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _encode_npy(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_npy(b64: str) -> np.ndarray:
    buf = io.BytesIO(base64.b64decode(b64))
    return np.asarray(np.load(buf, allow_pickle=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18116)
    ap.add_argument("--ckpt-dir", default=os.environ.get("RUA_GRASPGENX_CKPT", "./models/GraspGenXModel"))
    ap.add_argument("--gripper-cfg-dir", default=os.environ.get("RUA_GRIPPER_CFG_DIR", "./models/GraspGenXModel/gripper_models"))
    args = ap.parse_args()

    os.environ["GRASPGENX_CHECKPOINT_DIR"] = args.ckpt_dir
    os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = args.gripper_cfg_dir

    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.utils.checkpoint_io import load_model_cfg
    from graspgenx.x_grippers import make_sweep_volume_gripper_info

    print(f"[GraspGenXServer] Loading GraspGenXModel from {args.ckpt_dir}...", flush=True)
    c = Path(args.ckpt_dir) / "release"
    cfg = load_model_cfg(str(c / "gen"), str(c / "dis"))
    params = {
        "extents_open": [0.0888, 0.018328, 0.015],
        "offset_open": [0.0, -0.00144, 0.15007],
        "extents_mid": [0.0448, 0.018328, 0.015],
        "offset_mid": [0.0, -0.00144, 0.15007],
        "fingertip_depth": 0.15757,
    }
    tip_offset = np.array(params["offset_open"], dtype=np.float64)
    gripper = make_sweep_volume_gripper_info(**params, name="arx_x5_face_box")
    sampler = GraspGenXSampler(cfg, gripper_info=gripper)
    lock = threading.Lock()
    print(f"[GraspGenXServer] GraspGenX READY on 127.0.0.1:{args.port}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("", "/health", "/healthz"):
                self._reply({"ok": True, "status": "healthy", "model": "GraspGenX"})
            else:
                self._reply({"error": "not_found"}, 404)

        def do_POST(self) -> None:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path.rstrip("/") != "/plan_point_clouds":
                    self._reply({"error": f"unknown endpoint {self.path}"}, 404)
                    return
                pts = _decode_npy(req["pc_segment_base64"]).astype(np.float32)
                if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 16:
                    self._reply({
                        "grasps_base64": _encode_npy(np.zeros((0, 4, 4), dtype=np.float64)),
                        "scores_base64": _encode_npy(np.zeros((0,), dtype=np.float64)),
                        "contact_pts_base64": _encode_npy(np.zeros((0, 3), dtype=np.float64)),
                        "backend": "GraspGenX",
                    })
                    return
                # Subsample if huge to keep inference fast (~1.5s)
                if len(pts) > 1024:
                    rng = np.random.default_rng(0)
                    pts = pts[rng.choice(len(pts), size=1024, replace=False)]
                num_grasps = int(req.get("num_grasps", 48))
                topk = int(req.get("topk", 12))
                with lock:
                    torch.manual_seed(0)
                    np.random.seed(0)
                    gs_t, sc_t = GraspGenXSampler.run_inference(
                        pts,
                        sampler,
                        num_grasps=num_grasps,
                        topk_num_grasps=topk,
                        min_grasps=1,
                        max_tries=1,
                        remove_outliers=False,
                    )
                gs = gs_t.detach().cpu().numpy().astype(np.float64)
                sc = sc_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
                # Translate each grasp frame to fingertip grasp center & filter under-table approaches
                out_g, out_s, out_c = [], [], []
                for g, s in zip(gs, sc):
                    if not (bool(np.all(np.isfinite(g))) and bool(np.isfinite(s))):
                        continue
                    R = g[:3, :3]
                    p_tip = R @ tip_offset + g[:3, 3]
                    if not bool(np.all(np.isfinite(p_tip))):
                        continue
                    # Tabletop reachability filter: approach +Z must point downward toward table (tilt <= ~70 deg, R[2,2] <= -0.35)
                    # and fingertip must stay above table surface (p_tip[2] >= -0.02).
                    if R[2, 2] > -0.35 or p_tip[2] < -0.02:
                        continue
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = R
                    T[:3, 3] = p_tip
                    out_g.append(T)
                    out_s.append(float(s))
                    out_c.append(p_tip)
                # Strictly do NOT re-admit rejected under-table / inverted grasps when out_g is empty!
                if out_g:
                    # Prefer top-down tabletop-reachable grasps (higher -R[2,2]) among high-confidence candidates
                    rank_key = [s_ * (0.55 + 0.45 * float(-T_[2, 2])) for T_, s_ in zip(out_g, out_s)]
                    order = np.argsort(rank_key)[::-1]
                    g_arr = np.stack([out_g[i] for i in order], axis=0)
                    s_arr = np.asarray([rank_key[i] for i in order], dtype=np.float64)
                    c_arr = np.stack([out_c[i] for i in order], axis=0)
                else:
                    g_arr = np.zeros((0, 4, 4), dtype=np.float64)
                    s_arr = np.zeros((0,), dtype=np.float64)
                    c_arr = np.zeros((0, 3), dtype=np.float64)
                self._reply({
                    "grasps_base64": _encode_npy(g_arr),
                    "scores_base64": _encode_npy(s_arr),
                    "contact_pts_base64": _encode_npy(c_arr),
                    "backend": "GraspGenX",
                })
            except Exception as exc:
                self._reply({"error": f"{type(exc).__name__}: {exc}"}, 500)

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
