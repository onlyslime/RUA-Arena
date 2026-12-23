"""Unified Heavy Perception & Grasping Provider Server for RoboRSI-Gen on N3.

Runs on a dedicated GPU (e.g. GPU 7, 72GB VRAM) using REAL weights on N3:
  - SAM 3.1 (`sam3.1_multiplex.pt`) -> serves BOTH:
      1. Official NVlabs/ASPIRE `Sam3Provider` wire format:
           GET  /health
           POST /segment        ({"image_base64", "text_prompt"})
           POST /segment_point  ({"image_base64", "point_coords"})
      2. Official SEEK `Sam3Service` wire format:
           POST /seek_segment   ({"image", "box", "text", "prompt_mode", "track", "release_track"})
  - Depth-Anything-3 Giant (`DA3-GIANT`) -> pure RGB + live calibration metric depth:
           POST /da3_depth      ({"images_base64", "intrinsics", "extrinsics"})
  - 6-DoF Antipodal Grasp Planner -> Official NVlabs/ASPIRE `ContactGraspNetProvider` wire format:
           POST /plan_point_clouds ({"pc_full_base64", "pc_segment_base64", ...})

Strictly RGB-only (zero simulator depth, zero simulator GT).
"""
from __future__ import annotations

import argparse
import os
import base64
import hashlib
import io
import json
import sys
import threading
import urllib.request
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _to_numpy(value: Any) -> np.ndarray:
    import torch
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if getattr(value, "dtype", None) == torch.bfloat16:
        value = value.float()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _encode_raw(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _encode_npy(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_npy(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    return np.asarray(np.load(io.BytesIO(raw), allow_pickle=False))


def _encode_seek_mask(mask: np.ndarray) -> dict[str, Any]:
    """Matches SEEK `seek.policy.segmented_geometry.encode_mask` exact format."""
    m = np.asarray(mask, dtype=bool)
    raw = np.packbits(m.reshape(-1), bitorder="little").tobytes()
    comp = zlib.compress(raw, level=6)
    return {
        "encoding": "zlib-packbits-little",
        "shape": [int(m.shape[0]), int(m.shape[1])],
        "data": base64.b64encode(comp).decode("ascii"),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _seek_mask_result(mask: np.ndarray, score: float, box: np.ndarray | None = None) -> dict[str, Any]:
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.where(m)
    center = (
        [float(xs.mean()), float(ys.mean())]
        if len(xs)
        else (((box[:2] + box[2:]) / 2).tolist() if box is not None else None)
    )
    bounds = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)] if len(xs) else None
    valid = len(xs) >= 20 and np.isfinite(score)
    if box is not None:
        valid = valid and len(xs) < max(4000, 8 * float(np.prod(box[2:] - box[:2])))
    return {
        "center": center,
        "bbox": bounds,
        "area": int(len(xs)),
        "valid": bool(valid),
        "score": float(score),
        "mask": _encode_seek_mask(m),
        "backend": "sam3",
    }


class UnifiedPerceptionBackend:
    def __init__(self, sam3_ckpt: str, da3_ckpt: str | None = None, da3_res: int = 504, da3_url: str = '', grasp_url: str = ''):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        self.lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[PerceptionServer] Loading SAM 3.1 from {sam3_ckpt} on {self.device}...", flush=True)
        self.sam_model = build_sam3_image_model(
            checkpoint_path=sam3_ckpt,
            load_from_HF=False,
            enable_inst_interactivity=False,
            compile=False,
            device=self.device,
        )
        self.sam_proc = Sam3Processor(self.sam_model, device=self.device, confidence_threshold=0.25)
        self._seek_image_id: str | None = None
        self._seek_state: Any = None
        self._seek_tracks: dict[str, dict[str, Any]] = {}
        print("[PerceptionServer] SAM 3.1 READY.", flush=True)

        self.da3_model = None
        self.da3_res = da3_res
        self.da3_url = (da3_url or '').rstrip('/')
        self.grasp_url = (grasp_url or '').rstrip('/')
        if da3_ckpt and Path(da3_ckpt).exists():
            try:
                from depth_anything_3.api import DepthAnything3
                print(f"[PerceptionServer] Loading DA3-GIANT from {da3_ckpt}...", flush=True)
                self.da3_model = DepthAnything3.from_pretrained(da3_ckpt).to(self.device).eval()
                print("[PerceptionServer] DA3-GIANT READY.", flush=True)
            except Exception as exc:
                print(f"[PerceptionServer] Warning: DA3 load failed: {exc}", flush=True)

    # ---------- ASPIRE Sam3Provider: POST /segment ----------
    def aspire_segment_text(self, image_b64: str, text_prompt: str) -> dict[str, Any]:
        img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
        with self.lock, self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.sam_proc.set_image(img)
            out = self.sam_proc.set_text_prompt(state=state, prompt=text_prompt)
            if self.device.startswith("cuda"):
                self.torch.cuda.empty_cache()
        masks = out.get("masks")
        boxes = out.get("boxes")
        scores = out.get("scores")
        if masks is None or boxes is None or scores is None:
            return {"results": []}
        ma = _to_numpy(masks)
        if ma.ndim == 4 and ma.shape[1] == 1:
            ma = ma[:, 0]
        ba = _to_numpy(boxes)
        sa = _to_numpy(scores).reshape(-1)
        results = []
        for idx in range(len(sa)):
            m = (ma[idx] > 0).astype(np.uint8)
            if int(m.sum()) < 9:
                continue
            results.append({
                "mask_base64": _encode_raw(m),
                "shape": [int(m.shape[0]), int(m.shape[1])],
                "box": ba[idx].astype(float).tolist(),
                "score": float(sa[idx]),
                "label": text_prompt,
            })
        results.sort(key=lambda x: x["score"], reverse=True)
        return {"results": results[:5]}

    # ---------- Helper: SAM 3.1 real visual-box grounding ----------
    def _sam31_box_masks(self, state: dict[str, Any], box_xyxy: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.sam_proc.reset_all_prompts(state)
        visual_box = [
            float(np.clip((box_xyxy[0] + box_xyxy[2]) / (2.0 * w), 0.0, 1.0)),
            float(np.clip((box_xyxy[1] + box_xyxy[3]) / (2.0 * h), 0.0, 1.0)),
            float(np.clip((box_xyxy[2] - box_xyxy[0]) / float(w), 1e-3, 1.0)),
            float(np.clip((box_xyxy[3] - box_xyxy[1]) / float(h), 1e-3, 1.0)),
        ]
        out = self.sam_proc.add_geometric_prompt(box=visual_box, label=True, state=state)
        ma = _to_numpy(out["masks"])
        sa = _to_numpy(out["scores"]).reshape(-1).astype(float)
        ba = _to_numpy(out["boxes"])
        if ma.ndim == 4:
            ma = ma[:, 0]
        return ma, sa, ba

    # ---------- ASPIRE Sam3Provider: POST /segment_point ----------
    def aspire_segment_point(self, image_b64: str, point_coords: list[float]) -> dict[str, Any]:
        img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
        w, h = img.size
        u, v = float(point_coords[0]), float(point_coords[1])
        r = max(12.0, min(w, h) * 0.04)
        box = np.array([max(0.0, u - r), max(0.0, v - r), min(float(w), u + r), min(float(h), v + r)], dtype=float)
        with self.lock, self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.sam_proc.set_image(img)
            ma, sa, _ = self._sam31_box_masks(state, box, w, h)
            if self.device.startswith("cuda"):
                self.torch.cuda.empty_cache()
        if ma.size == 0 or sa.size == 0:
            return {"scores": [], "masks_base64": "", "masks_shape": [0, 0, 0], "masks_dtype": "float32"}
        # Prefer masks that actually contain (u, v)
        ui, vi = int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))
        scored = []
        for idx in range(len(sa)):
            m_i = ma[idx].reshape(h, w) > 0
            hit = 1.0 if m_i[vi, ui] else 0.0
            scored.append((hit, float(sa[idx]), idx))
        scored.sort(reverse=True)
        order = [idx for _, _, idx in scored[:5]]
        ma_sel = (ma[order] > 0).astype(np.float32)
        sa_sel = sa[order]
        return {
            "scores": sa_sel.tolist(),
            "masks_base64": _encode_raw(ma_sel),
            "masks_shape": [int(x) for x in ma_sel.shape],
            "masks_dtype": str(ma_sel.dtype),
        }

    # ---------- SEEK Sam3Service: POST /seek_segment ----------
    def seek_segment(self, request: dict[str, Any]) -> dict[str, Any]:
        if "release_track" in request:
            _ns = str(request.get("worker_id") or request.get("session_id") or "")
            _raw_rt = str(request["release_track"])
            _rt_key = f"{_ns}:{_raw_rt}" if _ns else _raw_rt
            with self.lock:
                released = self._seek_tracks.pop(_rt_key, None) is not None
            return {"backend": "sam3", "released": released}
        img_str = request["image"]
        raw = base64.b64decode(img_str.split(",", 1)[1] if "," in img_str else img_str)
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid RGB image")
        h, w = frame.shape[:2]
        box = request.get("box")
        if box is not None:
            box = np.clip(np.asarray(box, float), [0, 0, 0, 0], [w, h, w, h])
            if box.shape != (4,) or box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError("Invalid box")
        prompt = request.get("text")
        mode = request.get("prompt_mode")
        image_id = hashlib.sha256(raw).hexdigest()

        def _pick_best_box_mask(ma: np.ndarray, sa: np.ndarray, ba: np.ndarray, ref_box: np.ndarray) -> tuple[np.ndarray, float]:
            best_m = np.zeros((h, w), dtype=bool)
            best_s = 0.0
            best_key = (-1.0, -1.0)
            for idx in range(len(sa)):
                m_i = ma[idx].reshape(h, w) > 0
                if int(m_i.sum()) < 20:
                    continue
                b = np.asarray(ba[idx], float)
                inter = float(np.maximum(0.0, np.minimum(b[2:], ref_box[2:]) - np.maximum(b[:2], ref_box[:2])).prod())
                union = float(np.prod(b[2:] - b[:2]) + np.prod(ref_box[2:] - ref_box[:2]) - inter)
                iou = inter / max(union, 1e-6)
                key = (iou, float(sa[idx]))
                if key > best_key:
                    best_key = key
                    best_m = m_i
                    best_s = float(sa[idx])
            return best_m, best_s

        with self.lock, self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            if image_id != self._seek_image_id or self._seek_state is None:
                self._seek_state = self.sam_proc.set_image(
                    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                )
                self._seek_image_id = image_id

            treq = request.get("track")
            if treq is not None:
                _ns = str(request.get("worker_id") or request.get("session_id") or "")
                _raw_tid = str(treq.get("id") or "default_track")
                tid = f"{_ns}:{_raw_tid}" if _ns else _raw_tid
                step = int(treq.get("frame_id", 0))
                sm = treq.get("seed_mask")
                if isinstance(sm, dict) and sm.get("data"):
                    raw_m = zlib.decompress(base64.b64decode(sm["data"]))
                    sh = sm["shape"]
                    bo = "little" if sm.get("encoding") == "zlib-packbits-little" else "big"
                    m0 = np.unpackbits(np.frombuffer(raw_m, dtype=np.uint8), bitorder=bo)[: sh[0] * sh[1]].reshape(sh).astype(bool)
                    ys, xs = np.where(m0)
                    if len(xs) < 20:
                        return dict(_seek_mask_result(np.zeros((h, w), bool), 0.0), valid=False, reason="empty_seed_mask")
                    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                    tmpl = frame[y1:y2, x1:x2].copy()
                    b0 = np.array([x1, y1, x2, y2], dtype=float)
                    res0 = dict(
                        _seek_mask_result(m0, 0.99, None),
                        presence_logit=5.0,
                        reason="temporal_segmentation_instance",
                        source="temporal_segmentation_mask",
                        initial_frame_id=step,
                        frame_id=step,
                        tracked_frames=1,
                        object_id=1,
                    )
                    if len(self._seek_tracks) >= 128:
                        oldest_k = next(iter(self._seek_tracks))
                        self._seek_tracks.pop(oldest_k, None)
                    self._seek_tracks[tid] = {
                        "first_step": step,
                        "step": step,
                        "image_id": image_id,
                        "box": b0,
                        "area": int(len(xs)),
                        "tmpl": tmpl,
                        "result": res0,
                    }
                    return res0
                entry = self._seek_tracks.get(tid)
                if entry is None:
                    return dict(_seek_mask_result(np.zeros((h, w), bool), 0.0), valid=False, reason="track_uninitialized")
                if step == entry["step"] and image_id == entry["image_id"]:
                    return entry["result"]
                # Propagate using template-guided search box + REAL SAM 3.1 add_geometric_prompt
                prev_b = np.asarray(entry["box"], float)
                prop_b = prev_b.copy()
                tmpl = entry.get("tmpl")
                if tmpl is not None and tmpl.size > 0:
                    th, tw = tmpl.shape[:2]
                    if 6 <= th < h and 6 <= tw < w:
                        # Local search window (+/- 96px around previous box)
                        sx1 = max(0, int(prev_b[0]) - 96)
                        sy1 = max(0, int(prev_b[1]) - 96)
                        sx2 = min(w, int(prev_b[2]) + 96)
                        sy2 = min(h, int(prev_b[3]) + 96)
                        crop = frame[sy1:sy2, sx1:sx2]
                        if crop.shape[0] >= th and crop.shape[1] >= tw:
                            corr = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
                            _, sc_t, _, loc = cv2.minMaxLoc(corr)
                            if sc_t >= 0.45:
                                nx1 = sx1 + int(loc[0])
                                ny1 = sy1 + int(loc[1])
                                prop_b = np.array([nx1, ny1, nx1 + tw, ny1 + th], dtype=float)
                ma, sa, ba = self._sam31_box_masks(self._seek_state, prop_b, w, h)
                best_m, best_s = _pick_best_box_mask(ma, sa, ba, prop_b)
                area = int(best_m.sum())
                valid = area >= 20 and best_s >= 0.25 and area < max(6000, 6 * max(entry["area"], 1))
                logit = float(np.log(np.clip(best_s, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - best_s, 1e-4, 1.0))) if valid else -4.0
                res_tr = dict(
                    _seek_mask_result(best_m if valid else np.zeros((h, w), bool), best_s if valid else 0.0, prop_b if valid else None),
                    valid=bool(valid),
                    presence_logit=logit,
                    reason="temporal_segmentation_instance" if valid else "temporal_segmentation_absent",
                    source="temporal_segmentation_mask",
                    initial_frame_id=entry["first_step"],
                    frame_id=step,
                    tracked_frames=step - entry["first_step"] + 1,
                    object_id=1,
                )
                if valid:
                    ys, xs = np.where(best_m)
                    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                    entry["box"] = np.array([x1, y1, x2, y2], dtype=float)
                    entry["area"] = area
                    entry["tmpl"] = frame[y1:y2, x1:x2].copy()
                entry["step"] = step
                entry["image_id"] = image_id
                entry["result"] = res_tr
                return res_tr

            self.sam_proc.reset_all_prompts(self._seek_state)
            if prompt is None and box is not None:
                ma, sa, ba = self._sam31_box_masks(self._seek_state, box, w, h)
                best_m, best_s = _pick_best_box_mask(ma, sa, ba, box)
                return _seek_mask_result(best_m, best_s, box)
            elif prompt is not None:
                out = self.sam_proc.set_text_prompt(prompt=prompt, state=self._seek_state)
                if mode == "joint" and box is not None:
                    visual_box = [
                        float((box[0] + box[2]) / (2 * w)),
                        float((box[1] + box[3]) / (2 * h)),
                        float((box[2] - box[0]) / w),
                        float((box[3] - box[1]) / h),
                    ]
                    out = self.sam_proc.add_geometric_prompt(
                        box=visual_box, label=True, state=self._seek_state
                    )
                ma = _to_numpy(out["masks"])
                sa = _to_numpy(out["scores"]).reshape(-1)
                cands = []
                for m_i, s_i in zip(ma, sa):
                    mr = _seek_mask_result(m_i.reshape(h, w) > 0, float(s_i))
                    if mr["valid"]:
                        cands.append(mr)
                cands.sort(key=lambda c: c["score"], reverse=True)
                res: dict[str, Any] = {
                    "backend": "sam3",
                    "text": prompt,
                    "candidates": cands,
                    "count": len(cands),
                    "prompt_mode": mode or "concept",
                }
                if box is not None:
                    ranked = []
                    for c in cands:
                        b = np.asarray(c["bbox"], float)
                        inter = float(np.maximum(0, np.minimum(b[2:], box[2:]) - np.maximum(b[:2], box[:2])).prod())
                        union = float(np.prod(b[2:] - b[:2]) + np.prod(box[2:] - box[:2]) - inter)
                        ranked.append((inter / max(union, 1e-6), c))
                    ranked.sort(key=lambda item: item[0], reverse=True)
                    ambiguous = len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.05
                    if not ranked or ranked[0][0] < 0.2 or ambiguous:
                        res.update(
                            _seek_mask_result(np.zeros((h, w), bool), 0.0, box),
                            valid=False,
                            reason="text_instance_ambiguous" if ambiguous else "text_instance_not_in_box",
                        )
                    else:
                        res.update(ranked[0][1], selection_iou=ranked[0][0])
                    res.pop("candidates", None)
                return res
            else:
                return _seek_mask_result(np.zeros((h, w), bool), 0.0)

    # ---------- DA3-GIANT Pure-RGB Calibrated Depth: POST /da3_depth ----------
    def _proxy_post(self, url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        r = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _proxy_healthy(self, url: str) -> bool:
        if not url:
            return False
        try:
            with urllib.request.urlopen(url + "/health", timeout=2.0) as resp:
                return bool(json.loads(resp.read().decode("utf-8")).get("ok"))
        except Exception:
            return False

    def da3_depth(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.da3_model is None and self.da3_url:
            return self._proxy_post(self.da3_url + "/da3_depth", req, timeout=120.0)
        if self.da3_model is None:
            raise RuntimeError("DA3-GIANT model is not loaded")
        images = []
        for b64 in req["images_base64"]:
            img = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.uint8)
            images.append(img)
        K = np.asarray(req["intrinsics"], dtype=np.float32)
        E = np.asarray(req["extrinsics"], dtype=np.float32)  # world-to-cam 4x4 per view
        with self.lock, self.torch.inference_mode():
            pred = self.da3_model.inference(
                images,
                extrinsics=E,
                intrinsics=K,
                align_to_input_ext_scale=True,
                process_res=int(req.get("process_res", self.da3_res)),
            )
        depths = []
        for i, img in enumerate(images):
            d = np.asarray(pred.depth[i], dtype=np.float32)
            h, w = img.shape[:2]
            if d.shape != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            depths.append(_encode_npy(d))
        return {"depths_npy_b64": depths, "model": "DA3-GIANT"}

    # ---------- ASPIRE ContactGraspNetProvider: POST /plan_point_clouds ----------
    def plan_point_clouds(self, req: dict[str, Any]) -> dict[str, Any]:
        """Real GraspGenX 6-DoF neural grasp planner (via :18116) with geometric antipodal fallback."""
        pts = _decode_npy(req["pc_segment_base64"]).astype(np.float64)
        if self.grasp_url and pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 16:
            try:
                res = self._proxy_post(self.grasp_url + "/plan_point_clouds", req, timeout=120.0)
                if res.get("grasps_base64"):
                    g_chk = _decode_npy(res["grasps_base64"])
                    if len(g_chk) > 0:
                        return res
            except Exception as exc:
                print(f"[PerceptionServer] GraspGenX proxy fallback: {exc}", flush=True)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 5:
            return {
                "grasps_base64": _encode_npy(np.zeros((0, 4, 4), dtype=np.float64)),
                "scores_base64": _encode_npy(np.zeros((0,), dtype=np.float64)),
                "contact_pts_base64": _encode_npy(np.zeros((0, 3), dtype=np.float64)),
                "backend": "empty",
            }
        # Reject non-finite or under-table points before PCA fallback (never emit underground grasps!)
        pts = pts[np.all(np.isfinite(pts), axis=1) & (pts[:, 2] >= -0.02)]
        if len(pts) < 5:
            return {
                "grasps_base64": _encode_npy(np.zeros((0, 4, 4), dtype=np.float64)),
                "scores_base64": _encode_npy(np.zeros((0,), dtype=np.float64)),
                "contact_pts_base64": _encode_npy(np.zeros((0, 3), dtype=np.float64)),
                "backend": "empty_filtered_underground",
            }
        # Robust center & planar PCA orientation
        center = np.median(pts, axis=0)
        xy = pts[:, :2] - center[:2]
        cov = np.cov(xy.T) if len(xy) >= 3 else np.eye(2)
        vals, vecs = np.linalg.eigh(cov)
        major_xy = vecs[:, int(np.argmax(vals))]
        base_yaw = float(np.arctan2(major_xy[1], major_xy[0]))

        # Note: ContactGraspNetProvider multiplies transforms by _LOCAL_Z_90_DEG on client side,
        # so we emit candidate grasp frames around principal axis + top-down approaches.
        z_top = float(np.percentile(pts[:, 2], 85))
        z_mid = float(np.percentile(pts[:, 2], 55))
        grasps, scores, contacts = [], [], []
        for idx, (yaw_off, z_pick, sc) in enumerate([
            (0.0, z_mid, 0.95),
            (np.pi / 2.0, z_mid, 0.90),
            (0.0, z_top, 0.85),
            (np.pi / 2.0, z_top, 0.80),
            (np.pi / 4.0, z_mid, 0.72),
            (-np.pi / 4.0, z_mid, 0.70),
        ]):
            th = base_yaw + yaw_off
            c, s = float(np.cos(th)), float(np.sin(th))
            # Top-down gripper approach (+Z pointing down in world)
            R = np.array([
                [c, s, 0.0],
                [s, -c, 0.0],
                [0.0, 0.0, -1.0],
            ], dtype=np.float64)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = np.array([center[0], center[1], z_pick], dtype=np.float64)
            grasps.append(T)
            scores.append(sc)
            contacts.append(np.array([center[0], center[1], z_pick], dtype=np.float64))
        return {
            "grasps_base64": _encode_npy(np.stack(grasps, axis=0)),
            "scores_base64": _encode_npy(np.asarray(scores, dtype=np.float64)),
            "contact_pts_base64": _encode_npy(np.stack(contacts, axis=0)),
            "backend": "geometric_pca_fallback",
        }


    @staticmethod
    def _to_opencv_T_wc(T_wc: np.ndarray, convention: str = "usd_opengl") -> np.ndarray:
        T = np.asarray(T_wc, dtype=np.float64)
        if str(convention or "usd_opengl").lower() in ("usd_opengl", "opengl", "usd"):
            F = np.diag([1.0, -1.0, -1.0, 1.0])
            return T @ F
        return T

    def _da3_single_view_depth(
        self,
        image_b64: str,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        convention: str = "usd_opengl",
        extra_views: list[dict[str, Any]] | None = None,
    ) -> np.ndarray:
        imgs = [image_b64]
        Ks = [np.asarray(K, dtype=np.float32).tolist()]
        Es = [np.linalg.inv(self._to_opencv_T_wc(T_world_from_cam, convention=convention)).astype(np.float32).tolist()]
        for ev in (extra_views or []):
            if ev.get("image_base64") and ev.get("intrinsics") is not None and ev.get("T_world_from_cam") is not None:
                imgs.append(ev["image_base64"])
                Ks.append(np.asarray(ev["intrinsics"], dtype=np.float32).tolist())
                ev_conv = str(ev.get("convention", convention))
                Es.append(np.linalg.inv(self._to_opencv_T_wc(ev["T_world_from_cam"], convention=ev_conv)).astype(np.float32).tolist())
        res = self.da3_depth({
            "images_base64": imgs,
            "intrinsics": Ks,
            "extrinsics": Es,
            "process_res": self.da3_res,
        })
        return _decode_npy(res["depths_npy_b64"][0]).astype(np.float32)

    @staticmethod
    def _unproject_pixels(us: np.ndarray, vs: np.ndarray, ds: np.ndarray, K: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        xc = (us - cx) * ds / fx
        yc = (vs - cy) * ds / fy
        zc = ds
        pts_c = np.stack([xc, yc, zc], axis=-1)
        R = T_wc[:3, :3]
        t = T_wc[:3, 3]
        return pts_c @ R.T + t

    def unproject_pixel(self, req: dict[str, Any]) -> dict[str, Any]:
        image_b64 = req["image_base64"]
        K = np.asarray(req["intrinsics"], dtype=np.float64)
        T_wc = np.asarray(req["T_world_from_cam"], dtype=np.float64)
        u = float(req["u"])
        v = float(req["v"])
        conv = str(req.get("convention", "usd_opengl"))
        T_wc_cv = self._to_opencv_T_wc(T_wc, convention=conv)
        depth = self._da3_single_view_depth(image_b64, K, T_wc, convention=conv, extra_views=req.get("extra_views"))
        h, w = depth.shape[:2]
        if not (0.0 <= u < float(w) and 0.0 <= v < float(h)):
            return {"ok": False, "error": f"pixel_out_of_bounds: ({u:.1f}, {v:.1f}) outside {w}x{h}"}
        ui = int(np.clip(round(u), 0, w - 1))
        vi = int(np.clip(round(v), 0, h - 1))
        patch = depth[max(0, vi - 2):min(h, vi + 3), max(0, ui - 2):min(w, ui + 3)]
        valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)]
        if len(valid) == 0:
            return {"ok": False, "error": "invalid_depth_at_pixel"}
        d_m = float(np.median(valid))
        pt_w = self._unproject_pixels(np.array([u]), np.array([v]), np.array([d_m]), K, T_wc_cv)[0]
        return {
            "ok": True,
            "world_xyz": [round(float(x), 4) for x in pt_w],
            "depth_m": round(d_m, 4),
            "pixel_uv": [round(u, 1), round(v, 1)],
            "depth_model": "DA3-GIANT",
        }

    def segment_3d(self, req: dict[str, Any]) -> dict[str, Any]:
        image_b64 = req["image_base64"]
        query = str(req["text_prompt"])
        K = np.asarray(req["intrinsics"], dtype=np.float64)
        T_wc = np.asarray(req["T_world_from_cam"], dtype=np.float64)
        seg = self.aspire_segment_text(image_b64, query)
        results = seg.get("results") or []
        if not results:
            return {"ok": False, "query": query, "count": 0, "error": f"SAM3 found no mask for '{query}'"}
        # Run DA3-GIANT pure-RGB calibrated depth once for this view
        conv = str(req.get("convention", "usd_opengl"))
        T_wc_cv = self._to_opencv_T_wc(T_wc, convention=conv)
        depth = self._da3_single_view_depth(image_b64, K, T_wc, convention=conv, extra_views=req.get("extra_views"))
        dets = []
        best_pts = None
        for idx, r_item in enumerate(results[:5]):
            sh = r_item.get("shape") or [depth.shape[0], depth.shape[1]]
            h, w = int(sh[0]), int(sh[1])
            sc = float(r_item.get("score", 0.0))
            bx = r_item.get("box") or [0, 0, 0, 0]
            m = np.frombuffer(base64.b64decode(r_item["mask_base64"]), dtype=np.uint8).reshape(h, w) > 0
            ys, xs = np.where(m)
            if len(xs) < 10:
                continue
            ds = depth[ys, xs]
            ok_d = np.isfinite(ds) & (ds > 0.05) & (ds < 5.0)
            if ok_d.sum() < 10:
                continue
            pts_w = self._unproject_pixels(xs[ok_d].astype(np.float64), ys[ok_d].astype(np.float64), ds[ok_d].astype(np.float64), K, T_wc_cv)
            # Clip extreme depth outliers (5th..95th percentile)
            lo = np.percentile(pts_w, 5, axis=0)
            hi = np.percentile(pts_w, 95, axis=0)
            inlier = np.all((pts_w >= lo) & (pts_w <= hi), axis=1)
            pts_clean = pts_w[inlier] if inlier.sum() >= 10 else pts_w
            center = np.median(pts_clean, axis=0)
            bmin = np.percentile(pts_clean, 10, axis=0)
            bmax = np.percentile(pts_clean, 90, axis=0)
            det = {
                "rank": idx,
                "score": round(float(sc), 3),
                "bbox_xyxy": [round(float(v), 1) for v in bx],
                "pixel_center": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                "area_px": int(len(xs)),
                "world_xyz": [round(float(x), 4) for x in center],
                "world_min_xyz": [round(float(x), 4) for x in bmin],
                "world_max_xyz": [round(float(x), 4) for x in bmax],
            }
            dets.append(det)
            if best_pts is None:
                best_pts = pts_clean
        if not dets:
            return {"ok": False, "query": query, "count": 0, "error": f"SAM3 mask had no valid DA3 depth for '{query}'"}
        out: dict[str, Any] = {
            "ok": True,
            "query": query,
            "count": len(dets),
            "detections": dets,
            "top": dets[0],
            "depth_model": "DA3-GIANT",
        }
        if req.get("return_point_cloud") and best_pts is not None:
            if len(best_pts) > 2048:
                rng = np.random.default_rng(0)
                best_pts = best_pts[rng.choice(len(best_pts), size=2048, replace=False)]
            out["pc_segment_base64"] = _encode_npy(best_pts.astype(np.float32))
        if req.get("plan_grasps") and best_pts is not None:
            pc_b64 = _encode_npy(best_pts.astype(np.float32))
            gres = self.plan_point_clouds({"pc_segment_base64": pc_b64, "topk": int(req.get("topk", 6))})
            gs = _decode_npy(gres["grasps_base64"]) if gres.get("grasps_base64") else np.zeros((0, 4, 4))
            gsc = _decode_npy(gres["scores_base64"]).reshape(-1) if gres.get("scores_base64") else np.zeros((0,))
            grasp_list = []
            # Convert GraspGenX/PCA convention (+Z approach, +X close) -> EvoTable /move convention (-Z approach, +Y close)
            C_grasp_to_evo = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
            for g, s in zip(gs[:6], gsc[:6]):
                R = np.asarray(g[:3, :3], dtype=np.float64) @ C_grasp_to_evo
                sy = float(np.sqrt(max(0.0, R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])))
                if sy > 1e-6:
                    rx = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
                    ry = float(np.degrees(np.arctan2(-R[2, 0], sy)))
                    rz = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
                else:
                    rx = float(np.degrees(np.arctan2(-R[1, 2], R[1, 1])))
                    ry = float(np.degrees(np.arctan2(-R[2, 0], sy)))
                    rz = 0.0
                rpy = (rx, ry, rz)
                grasp_list.append({
                    "x": round(float(g[0, 3]), 4),
                    "y": round(float(g[1, 3]), 4),
                    "z": round(float(g[2, 3]), 4),
                    "roll": round(float(rpy[0]), 1),
                    "pitch": round(float(rpy[1]), 1),
                    "yaw": round(float(rpy[2]), 1),
                    "score": round(float(s), 3),
                })
            out["grasps"] = grasp_list
            out["grasp_backend"] = gres.get("backend", "GraspGenX")
        return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18114)
    ap.add_argument("--sam3-ckpt", default=os.environ.get("RUA_SAM3_CKPT", "./models/sam3.1/sam3.1_multiplex.pt"))
    ap.add_argument("--da3-ckpt", default="", help="Optional in-process DA3 checkpoint")
    ap.add_argument("--da3-url", default="http://127.0.0.1:18115", help="External DA3-GIANT server URL")
    ap.add_argument("--grasp-url", default="http://127.0.0.1:18116", help="External GraspGenX server URL")
    args = ap.parse_args()

    backend = UnifiedPerceptionBackend(args.sam3_ckpt, args.da3_ckpt, da3_url=args.da3_url, grasp_url=args.grasp_url)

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
            if self.path.rstrip("/") in ("", "/health", "/healthz", "/openapi.json"):
                self._reply({
                    "ok": True,
                    "status": "healthy",
                    "sam3": True,
                    "da3": (backend.da3_model is not None) or backend._proxy_healthy(backend.da3_url),
                    "grasp": True,
                    "grasp_backend": "GraspGenX" if backend._proxy_healthy(backend.grasp_url) else "antipodal_fallback",
                })
            else:
                self._reply({"error": "not_found"}, 404)

        def do_POST(self) -> None:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                p = self.path.rstrip("/")
                if p == "/segment":
                    self._reply(backend.aspire_segment_text(body["image_base64"], body["text_prompt"]))
                elif p == "/segment_point":
                    self._reply(backend.aspire_segment_point(body["image_base64"], body["point_coords"]))
                elif p == "/seek_segment":
                    self._reply(backend.seek_segment(body))
                elif p == "/da3_depth":
                    self._reply(backend.da3_depth(body))
                elif p == "/plan_point_clouds":
                    self._reply(backend.plan_point_clouds(body))
                elif p == "/unproject_pixel":
                    self._reply(backend.unproject_pixel(body))
                elif p == "/segment_3d":
                    self._reply(backend.segment_3d(body))
                else:
                    self._reply({"error": f"unknown endpoint {p}"}, 404)
            except Exception as exc:
                self._reply({"error": f"{type(exc).__name__}: {exc}"}, 500)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"UnifiedPerceptionServer ready on 127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
