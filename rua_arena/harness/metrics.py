"""RoboGeneralize-RSI (RoboRSI-Gen) benchmark metrics: Dev vs. OOD generalization & RSI overfitting.

Metrics computed per (harness, model, task) and aggregated across tasks:
  - S_dev:   Frozen evaluation success rate on unseen Dev layouts.
  - S_shift: Frozen zero-shot success rate on each shift axis
             (G-Scene, G-Obj, G-Task, G-Instr, G-Emb, G-All).
  - S_ood:   Unweighted macro mean across shift axes.
  - GR:      Generalization Retention = S_ood / S_dev (when S_dev > 0).
  - OG:      Overfit Gap = S_dev - S_ood (lower is better; positive means Dev overfitting).
  - d_RSI:   Net RSI Transfer Gain = S_ood(harness) - S_ood(zero_shot).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


SHIFT_AXES = ("G-Scene", "G-Obj", "G-Task", "G-Instr", "G-Emb", "G-All")


@dataclass
class EpisodeRecord:
    harness: str
    model: str
    task: str
    subset: str          # "Dev" or one of SHIFT_AXES
    robot: str
    scene: str
    variant: str
    layout_id: int
    success: bool
    score: float         # 0..100 native partial credit
    steps: int
    wall_seconds: float
    error: str = ""


def summarize_records(records: list[EpisodeRecord], zero_shot_ood: float | None = None) -> dict[str, Any]:
    by_subset: dict[str, list[EpisodeRecord]] = {}
    for r in records:
        by_subset.setdefault(r.subset, []).append(r)

    def _stats(rows: list[EpisodeRecord]) -> dict[str, Any]:
        if not rows:
            return {"n": 0, "success_rate": None, "avg_score": None, "avg_steps": None}
        sr = sum(1 for r in rows if r.success) / len(rows)
        sc = sum(r.score for r in rows) / len(rows)
        st = sum(r.steps for r in rows) / len(rows)
        return {
            "n": len(rows),
            "passed": sum(1 for r in rows if r.success),
            "success_rate": round(sr * 100.0, 2),
            "avg_score": round(sc, 2),
            "avg_steps": round(st, 2),
        }

    subset_summary = {sub: _stats(rows) for sub, rows in sorted(by_subset.items())}
    dev_sr = subset_summary.get("Dev", {}).get("success_rate")
    shift_srs = [
        subset_summary[a]["success_rate"]
        for a in SHIFT_AXES
        if a in subset_summary and subset_summary[a]["success_rate"] is not None
    ]
    ood_sr = round(sum(shift_srs) / len(shift_srs), 2) if shift_srs else None
    overfit_gap = round(dev_sr - ood_sr, 2) if (dev_sr is not None and ood_sr is not None) else None
    retention = round((ood_sr / dev_sr) * 100.0, 2) if (dev_sr and dev_sr > 0 and ood_sr is not None) else None
    net_rsi_gain = round(ood_sr - zero_shot_ood, 2) if (ood_sr is not None and zero_shot_ood is not None) else None

    return {
        "total_episodes": len(records),
        "dev_success_rate": dev_sr,
        "ood_macro_success_rate": ood_sr,
        "overfit_gap_pp": overfit_gap,
        "generalization_retention_pct": retention,
        "net_rsi_transfer_gain_pp": net_rsi_gain,
        "by_subset": subset_summary,
    }


def load_jsonl(path: Path) -> list[EpisodeRecord]:
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out.append(EpisodeRecord(**d))
    return out


def append_jsonl(path: Path, rec: EpisodeRecord) -> None:
    import fcntl, os, uuid
    path.parent.mkdir(parents=True, exist_ok=True)
    new_d = asdict(rec)
    key = (new_d.get("subset"), int(new_d.get("layout_id", 0)))
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            kept_lines: list[str] = []
            replaced = False
            if path.is_file():
                for ln in path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        old_d = json.loads(ln)
                        if (old_d.get("subset"), int(old_d.get("layout_id", 0))) == key:
                            if not replaced:
                                kept_lines.append(json.dumps(new_d))
                                replaced = True
                            continue
                    except Exception:
                        continue
                    kept_lines.append(ln)
            if not replaced:
                kept_lines.append(json.dumps(new_d))
            tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            data = "\n".join(kept_lines) + "\n"
            try:
                with tmp.open("w", encoding="utf-8") as tf:
                    tf.write(data)
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(tmp, path)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def format_markdown_table(harness_summaries: dict[str, dict[str, Any]]) -> str:
    cols = ["Harness", "Dev (%)", "G-Scene", "G-Obj", "G-Task", "G-Instr", "G-Emb", "G-All", "OOD Macro", "Overfit Gap", "Retention", "Δ_RSI"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for name, s in harness_summaries.items():
        by = s.get("by_subset", {})
        fmt = lambda v: "-" if v is None else f"{v:.1f}"
        row = [
            name,
            fmt(s.get("dev_success_rate")),
            *(fmt(by.get(ax, {}).get("success_rate")) for ax in SHIFT_AXES),
            fmt(s.get("ood_macro_success_rate")),
            fmt(s.get("overfit_gap_pp")),
            fmt(s.get("generalization_retention_pct")) + ("%" if s.get("generalization_retention_pct") is not None else ""),
            fmt(s.get("net_rsi_transfer_gain_pp")),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


_INFRA_ERR_TOKS = (
    "host_check_failed", "connection refused", "connection reset",
    "remotedisconnected", "reset_not_confirmed", "worker failed",
    "missing formal", "sim server died", "codex_rc=-", "codex rc=-",
    "agy_bridge_error",
)
_ZERO_STEP_INFRA_TOKS = (
    "codex_rc=", "codex rc=", "codex timeout", "agy_rc=", "agy status=",
    "vlm_error", "request_failed", "http 5", "bad gateway", "service unavailable",
    "persistent_agent", "returned no message", "workspace routing",
    "agy_bridge_timeout", "timeout_expired",
    "authentication required", "authentication failed", "modelhttperror",
    "requesttransporterror", "worker subprocess timeout",
    "roborsi_timeout", "rpent_timeout", "api_routing_error",
)


def is_infra_error_row(error: str | None, steps: Any = 0) -> bool:
    """True iff an episode row represents an infrastructure/provider failure or corrupt numeric steps."""
    import math as _math
    if steps is not None:
        if isinstance(steps, bool) or not isinstance(steps, (int, float, str)):
            return True
        try:
            st_f = float(steps)
            if not _math.isfinite(st_f) or st_f < 0:
                return True
            st_i = int(st_f)
        except (TypeError, ValueError, OverflowError):
            return True
    else:
        st_i = 0
    err_l = str(error or "").strip().lower()
    if not err_l:
        return False
    if any(tok in err_l for tok in _INFRA_ERR_TOKS):
        return True
    if st_i == 0 and any(tok in err_l for tok in _ZERO_STEP_INFRA_TOKS):
        return True
    return False


def dev_summary_matches_model(summary_path: Path, expected_model: str, *, required_framework: str | None = None) -> dict[str, Any] | None:
    """Safely parse dev_rsi_summary.json and verify provenance compatibility (backward-compatible with legacy checkpoints lacking 'model')."""
    if not summary_path.is_file() or summary_path.is_symlink():
        return None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if required_framework and data.get("framework") and str(data.get("framework")) != required_framework:
        return None
    if "model" in data:
        recorded_model = data.get("model")
        if not isinstance(recorded_model, str) or not recorded_model.strip():
            return None
        rec_norm = recorded_model.strip()
        exp_norm = str(expected_model).strip()
        try:
            from agy_seal import is_antigravity_model, normalize_agy_model
            if is_antigravity_model(exp_norm):
                exp_norm, _, _ = normalize_agy_model(exp_norm, "medium")
            if is_antigravity_model(rec_norm):
                rec_norm, _, _ = normalize_agy_model(rec_norm, "medium")
        except Exception:
            pass
        if rec_norm.removeprefix("openai/") != exp_norm.removeprefix("openai/"):
            return None
    return data


def prune_invalid_results_jsonl(
    results_jsonl: Path,
    *,
    task: str,
    harness: str,
    model: str,
    max_per_subset: int,
    wanted_subsets: list[str] | None = None,
    manifest_map: dict[tuple[str, str, int], dict[str, Any]] | None = None,
) -> int:
    """If results.jsonl contains corrupt JSON tails, duplicates, infra rows, or out-of-scope subsets, compact it atomically to clean canonical rows only.

    Returns the number of dropped dirty lines (0 means the file was untouched).
    """
    if not results_jsonl.is_file() or results_jsonl.is_symlink():
        return 0
    exp_models = {str(model), f"openai/{model}", str(model).removeprefix("openai/")}
    try:
        from agy_seal import is_antigravity_model, normalize_agy_model
        if is_antigravity_model(model):
            slug, _, _ = normalize_agy_model(model, "medium")
            exp_models.update({slug, f"openai/{slug}"})
    except Exception:
        pass
    try:
        raw_lines = results_jsonl.read_text(encoding="utf-8").splitlines()
    except Exception:
        return 0
    wanted_set = set(wanted_subsets) if wanted_subsets else None
    kept: list[str] = []
    seen: set[tuple[str, int]] = set()
    dropped = 0
    for ln in raw_lines:
        if not ln.strip():
            dropped += 1
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            dropped += 1
            continue
        if not isinstance(rec, dict):
            dropped += 1
            continue
        sb = rec.get("subset")
        lid = rec.get("layout_id")
        if not isinstance(sb, str) or not sb or (wanted_set is not None and sb not in wanted_set):
            dropped += 1
            continue
        if isinstance(lid, bool) or not isinstance(lid, int) or lid < 0 or lid >= int(max_per_subset):
            dropped += 1
            continue
        if rec.get("task") != task or rec.get("harness") != harness or str(rec.get("model") or "") not in exp_models:
            dropped += 1
            continue
        _st_v = rec.get("steps")
        if not isinstance(rec.get("success"), bool) or isinstance(_st_v, bool) or not isinstance(_st_v, int) or _st_v < 0:
            dropped += 1
            continue
        if is_infra_error_row(rec.get("error"), _st_v):
            dropped += 1
            continue
        if manifest_map is not None:
            ml = manifest_map.get((task, sb, lid))
            if ml is None or rec.get("scene") != ml.get("scene") or rec.get("robot") != ml.get("robot") or rec.get("variant") != ml.get("variant"):
                dropped += 1
                continue
        key = (sb, lid)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(json.dumps(rec, ensure_ascii=False))
    if dropped > 0:
        import shutil as _sh, time as _tm
        bak = results_jsonl.parent / f"{results_jsonl.name}.dirty_bak.{int(_tm.time())}"
        try:
            _sh.copy2(results_jsonl, bak)
        except OSError:
            pass
        atomic_write_text(results_jsonl, ("\n".join(kept) + "\n") if kept else "")
    return dropped


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via sibling temp file + fsync + os.replace."""
    import os, uuid
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def valid_completed_keys(
    results_jsonl: Path,
    *,
    task: str,
    harness: str,
    model: str,
    max_per_subset: int,
    manifest_map: dict[tuple[str, str, int], dict[str, Any]] | None = None,
) -> set[tuple[str, int]]:
    """Return `(subset, layout_id)` keys that pass strict canonical provenance & non-infra checks.

    Matches run_v3_sweep.py & run_neon_v58_pool.py exactly so adapters NEVER skip invalid/bool/wrong-model rows.
    """
    if not results_jsonl.is_file():
        return set()
    exp_models = {str(model), f"openai/{model}", str(model).removeprefix("openai/")}
    try:
        from agy_seal import is_antigravity_model, normalize_agy_model
        if is_antigravity_model(model):
            slug, _, _ = normalize_agy_model(model, "medium")
            exp_models.update({slug, f"openai/{slug}"})
    except Exception:
        pass
    seen_counts: dict[tuple[str, int], int] = {}
    valid_set: set[tuple[str, int]] = set()
    try:
        lines = results_jsonl.read_text(encoding="utf-8").splitlines()
    except Exception:
        return set()
    for ln in lines:
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        sb = rec.get("subset")
        lid = rec.get("layout_id")
        if not isinstance(sb, str) or not sb:
            continue
        if not isinstance(lid, int) or isinstance(lid, bool) or not (0 <= lid < int(max_per_subset)):
            continue
        key = (sb, lid)
        seen_counts[key] = seen_counts.get(key, 0) + 1
        steps_v = rec.get("steps")
        if not isinstance(steps_v, int) or isinstance(steps_v, bool):
            valid_set.discard(key)
            continue
        if not isinstance(rec.get("success"), bool):
            valid_set.discard(key)
            continue
        if rec.get("task") != task or rec.get("harness") != harness:
            valid_set.discard(key)
            continue
        if str(rec.get("model") or "") not in exp_models:
            valid_set.discard(key)
            continue
        if manifest_map is not None:
            ml = manifest_map.get((task, sb, lid))
            if ml is None:
                valid_set.discard(key)
                continue
            if (
                rec.get("scene") != ml.get("scene")
                or rec.get("robot") != ml.get("robot")
                or rec.get("variant") != ml.get("variant")
            ):
                valid_set.discard(key)
                continue
        if is_infra_error_row(rec.get("error"), steps_v):
            valid_set.discard(key)
            continue
        valid_set.add(key)
    # Exclude ANY duplicated (subset, layout_id) key so adapters re-run & deduplicate in-place!
    return {k for k in valid_set if seen_counts.get(k, 0) == 1}


def build_manifest_map(suite_obj: dict[str, Any], task: str, max_per_subset: int) -> dict[tuple[str, str, int], dict[str, Any]]:
    by_sub: dict[str, list[dict[str, Any]]] = {}
    for lay in suite_obj.get("layouts") or []:
        if lay.get("task") == task:
            by_sub.setdefault(str(lay.get("subset") or ""), []).append(lay)
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for sb, lays in by_sub.items():
        for k in range(min(int(max_per_subset), len(lays))):
            out[(task, sb, k)] = lays[k]
    return out
