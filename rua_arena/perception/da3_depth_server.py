#!/usr/bin/env python3
"""Standalone DA3-GIANT Pure-RGB Calibrated Metric Depth HTTP Server (port 18115).

Handles:
  - >=3 non-collinear calibrated views: DA3 native `align_to_input_ext_scale=True` (Umeyama).
  - 2 calibrated views (e.g. single-arm front + right_wrist) or degenerate 3+ views:
    `align_to_input_ext_scale=False` followed by exact metric baseline scaling
    `scale = ||c_in[i] - c_in[j]|| / ||c_pred[i] - c_pred[j]||` using DA3's predicted
    extrinsics vs the known calibrated camera extrinsics (zero Umeyama rank failure!).
  - 1 view fallback: DA3 metric inference without Umeyama crash.
"""
from __future__ import annotations

import argparse
import os
import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from depth_anything_3.api import DepthAnything3


def _encode_npy(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _cam_centers(ext: np.ndarray) -> np.ndarray:
    """Extract world-space camera centers from [N, 3|4, 4] world->cam extrinsics."""
    arr = np.asarray(ext, dtype=np.float64)
    centers = []
    for i in range(arr.shape[0]):
        R = arr[i, :3, :3]
        t = arr[i, :3, 3]
        centers.append(-(R.T @ t))
    return np.stack(centers, axis=0)


def _baseline_scale(E_in: np.ndarray, E_pred: np.ndarray | None) -> float:
    if E_pred is None or len(E_in) < 2 or len(E_pred) < 2:
        return 1.0
    try:
        c_in = _cam_centers(E_in)
        c_pr = _cam_centers(E_pred)
        ratios = []
        n = min(len(c_in), len(c_pr))
        for i in range(n):
            for j in range(i + 1, n):
                d_in = float(np.linalg.norm(c_in[i] - c_in[j]))
                d_pr = float(np.linalg.norm(c_pr[i] - c_pr[j]))
                if d_in > 1e-4 and d_pr > 1e-5:
                    ratios.append(d_in / d_pr)
        if ratios:
            s = float(np.median(ratios))
            if np.isfinite(s) and 0.01 < s < 100.0:
                return s
    except Exception:
        pass
    return 1.0


def _conditioned_2view_inference(model, images, E_in: np.ndarray, K_in: np.ndarray, pres: int):
    """Run DA3-GIANT WITH (E, K) camera conditioning for 2 calibrated views (e.g. franka/ur5e)
    where DA3's 3-point Umeyama fails and stock _normalize_extrinsics median([0, d]) collapses to 0.
    Normalizes camera translations by the exact 2-view physical baseline d_in so cam0 is at origin
    and cam1 is at unit distance 1.0, runs the conditioned forward pass, and rescales predicted depth
    by exact metric baseline ratio d_in / d_pred.
    """
    from depth_anything_3.utils.geometry import affine_inverse

    imgs_cpu, extrinsics, intrinsics = model._preprocess_inputs(
        images, E_in, K_in, pres, "upper_bound_resize"
    )
    imgs, ex_t, in_t = model._prepare_model_inputs(imgs_cpu, extrinsics, intrinsics)
    transform = affine_inverse(ex_t[:, :1])
    ex_t_norm = ex_t @ transform
    c2ws = affine_inverse(ex_t_norm)
    dists = c2ws[..., :3, 3].norm(dim=-1)
    nz = dists[dists > 1e-4]
    norm_dist = torch.median(nz) if nz.numel() > 0 else torch.tensor(1.0, device=dists.device, dtype=dists.dtype)
    norm_dist = torch.clamp(norm_dist, min=1e-2)
    ex_t_norm = ex_t_norm.clone()
    ex_t_norm[..., :3, 3] = ex_t_norm[..., :3, 3] / norm_dist

    raw_output = model._run_model_forward(imgs, ex_t_norm, in_t, [], False, False, "saddle_balanced")
    pred = model._convert_to_prediction(raw_output)
    scale = _baseline_scale(E_in, getattr(pred, "extrinsics", None))
    if scale == 1.0 and float(norm_dist.item()) > 1e-2:
        c_in = _cam_centers(E_in)
        d_in = float(np.linalg.norm(c_in[1] - c_in[0])) if len(c_in) >= 2 else 1.0
        if getattr(pred, "extrinsics", None) is None:
            scale = d_in
    return pred, float(scale)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18115)
    ap.add_argument("--ckpt", default=os.environ.get("RUA_DA3_CKPT", "./models/DA3-GIANT"))
    ap.add_argument("--process-res", type=int, default=504)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[DA3Server] Loading DA3-GIANT from {args.ckpt} on {device}...", flush=True)
    torch.manual_seed(0)
    model = DepthAnything3.from_pretrained(args.ckpt).to(device).eval()
    lock = threading.Lock()
    print(f"[DA3Server] DA3-GIANT READY on 127.0.0.1:{args.port}", flush=True)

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
                self._reply({"ok": True, "status": "healthy", "model": "DA3-GIANT"})
            else:
                self._reply({"error": "not_found"}, 404)

        def do_POST(self) -> None:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path.rstrip("/") != "/da3_depth":
                    self._reply({"error": f"unknown endpoint {self.path}"}, 404)
                    return
                images = []
                for b64 in req["images_base64"]:
                    raw_b64 = b64.split(",", 1)[1] if "," in b64 else b64
                    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB"), dtype=np.uint8)
                    images.append(img)
                K = np.asarray(req["intrinsics"], dtype=np.float32) if req.get("intrinsics") is not None else None
                E = np.asarray(req["extrinsics"], dtype=np.float32) if req.get("extrinsics") is not None else None
                pres = int(req.get("process_res", args.process_res))
                scale_factor = 1.0
                scale_mode = "native"
                with lock, torch.inference_mode():
                    if K is not None and E is not None:
                        pred = None
                        if len(images) >= 3:
                            try:
                                pred = model.inference(
                                    images,
                                    extrinsics=E,
                                    intrinsics=K,
                                    align_to_input_ext_scale=True,
                                    process_res=pres,
                                )
                                scale_mode = "umeyama_3plus"
                            except Exception:
                                pred = None
                        if pred is None and len(images) >= 2:
                            try:
                                pred, scale_factor = _conditioned_2view_inference(model, images, E, K, pres)
                                scale_mode = f"conditioned_baseline_{len(images)}view"
                            except Exception as _ce:
                                print(f"[DA3Server] conditioned {len(images)}-view fallback: {_ce}", flush=True)
                                pred = None
                        if pred is None:
                            pred = model.inference(images, process_res=pres)
                            scale_factor = _baseline_scale(E, getattr(pred, "extrinsics", None))
                            scale_mode = f"uncond_baseline_{len(images)}view"
                    else:
                        pred = model.inference(images, process_res=pres)
                        scale_mode = "uncalibrated"
                depths = []
                confs = []
                for i, img in enumerate(images):
                    d = np.asarray(pred.depth[i], dtype=np.float32) * float(scale_factor)
                    h, w = img.shape[:2]
                    if d.shape != (h, w):
                        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
                    depths.append(_encode_npy(d))
                    if getattr(pred, "conf", None) is not None:
                        c = np.asarray(pred.conf[i], dtype=np.float32)
                        if c.shape != (h, w):
                            c = cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
                        confs.append(_encode_npy(c))
                self._reply({
                    "depths_npy_b64": depths,
                    "confs_npy_b64": confs,
                    "model": "DA3-GIANT",
                    "scale_factor": float(scale_factor),
                    "scale_mode": scale_mode,
                })
            except Exception as exc:
                self._reply({"error": f"{type(exc).__name__}: {exc}"}, 500)

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
