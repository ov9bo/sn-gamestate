"""Export bird's-eye detections to JSONL + static HTML player (no video encode)."""

from __future__ import annotations

import base64
import json
import logging
import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import pandas as pd

from tracklab.callbacks import Callback

if TYPE_CHECKING:
    from tracklab.engine import TrackingEngine

log = logging.getLogger(__name__)

PITCH_WIDTH_M = 105 + 2 * 10
PITCH_HEIGHT_M = 68 + 2 * 5


def _json_safe(v: Any) -> Any:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if pd.isna(v):
        return None
    return v


def _entity_from_row(row: pd.Series) -> Optional[Dict[str, Any]]:
    if "role" in row.index and row.get("role") == "ball":
        bp = row.get("bbox_pitch")
        if not isinstance(bp, dict):
            return None
        xm = float(np.clip(bp.get("x_bottom_middle", 0.0), -10000, 10000))
        ym = float(np.clip(bp.get("y_bottom_middle", 0.0), -10000, 10000))
        return {
            "track_id": _json_safe(row.get("track_id")),
            "x": xm,
            "y": ym,
            "role": "ball",
            "team": None,
            "label": None,
        }
    bp = row.get("bbox_pitch")
    if not isinstance(bp, dict):
        return None
    xm = float(np.clip(bp.get("x_bottom_middle", 0.0), -10000, 10000))
    ym = float(np.clip(bp.get("y_bottom_middle", 0.0), -10000, 10000))
    role = row.get("role")
    team = row.get("team") if "team" in row.index else None
    tid = _json_safe(row.get("track_id"))

    label: Optional[str] = None
    if role == "player" and "jersey_number" in row.index:
        jn = row.get("jersey_number")
        if jn is not None and not (isinstance(jn, float) and np.isnan(jn)):
            try:
                label = str(int(jn))
            except (TypeError, ValueError):
                label = None
    if role == "goalkeeper":
        label = "GK"
    elif role == "referee":
        label = "RE"
    elif role == "other":
        label = "OT"

    return {
        "track_id": tid,
        "x": xm,
        "y": ym,
        "role": _json_safe(role),
        "team": _json_safe(team),
        "label": label,
    }


class BevWebExportCallback(Callback):
    """Writes frames.jsonl + manifest.json and copies Radar.png + bev_replay.html per video."""

    after_saved_state = False

    def __init__(
        self,
        enabled: bool = True,
        default_fps: float = 25.0,
        timer_offset_sec: float = 0.0,
        out_subdir: str = "bev_web",
    ):
        self.enabled = enabled
        self.default_fps = float(default_fps)
        self.timer_offset_sec = float(timer_offset_sec)
        self.out_subdir = out_subdir

    def on_video_loop_end(
        self,
        engine: "TrackingEngine",
        video_metadata: pd.Series,
        video_idx: int,
        detections: pd.DataFrame,
        image_pred: pd.DataFrame,
    ):
        if not self.enabled:
            return
        if detections is None or detections.empty:
            log.warning("BevWebExport: no detections for video %s; skipping export.", video_idx)
            return

        ts = engine.tracker_state
        image_metadatas = ts.image_metadatas[ts.image_metadatas.video_id == video_idx]
        if image_metadatas.empty:
            log.warning("BevWebExport: no image metadatas for video %s.", video_idx)
            return

        video_name = str(ts.video_metadatas.loc[video_idx]["name"])
        fps = self.default_fps
        for key in ("fps", "frame_rate", "FPS"):
            if key in video_metadata.index and video_metadata[key] is not None:
                try:
                    f = float(video_metadata[key])
                    if f > 0:
                        fps = f
                        break
                except (TypeError, ValueError):
                    pass

        vis_dir = Path("visualization")
        out_dir = vis_dir / self.out_subdir / video_name
        out_dir.mkdir(parents=True, exist_ok=True)

        radar_src = Path(__file__).resolve().parent / "Radar.png"
        if radar_src.is_file():
            shutil.copy2(radar_src, out_dir / "Radar.png")
        else:
            log.warning("BevWebExport: Radar.png not found at %s", radar_src)

        html_src = Path(__file__).resolve().parent / "web" / "bev_replay.html"
        if not html_src.is_file():
            log.warning("BevWebExport: bev_replay.html template not found at %s", html_src)

        by_image = detections.groupby("image_id")
        jsonl_path = out_dir / "frames.jsonl"
        frame_index = 0
        frames_buf: List[Dict[str, Any]] = []
        last_known: Dict[Any, Dict[str, Any]] = {}
        with open(jsonl_path, "w", encoding="utf-8") as jf:
            for image_id in image_metadatas.index:
                img_df = by_image.get_group(image_id) if image_id in by_image.groups else pd.DataFrame()
                entities: List[Dict[str, Any]] = []
                if not img_df.empty and "bbox_pitch" in img_df.columns:
                    for _, row in img_df.iterrows():
                        ent = _entity_from_row(row)
                        if ent is not None:
                            entities.append(ent)
                # Track last-known positions and add stale entries with dedup
                current_ids = {e["track_id"] for e in entities if e.get("track_id") is not None}
                for e in entities:
                    if e.get("track_id") is not None:
                        last_known[e["track_id"]] = {**e, "stale": False}

                # Proximity dedup: remove ghosts near a current detection on same team
                dedup_dist = 12.0
                remove_tids = set()
                for tid, le in last_known.items():
                    if tid in current_ids:
                        continue
                    s_team = le.get("team")
                    for e in entities:
                        if e.get("team") == s_team and e.get("track_id") in current_ids:
                            dx = le["x"] - e["x"]
                            dy = le["y"] - e["y"]
                            if (dx * dx + dy * dy) ** 0.5 < dedup_dist:
                                remove_tids.add(tid)
                                break
                for tid in remove_tids:
                    del last_known[tid]

                # Add stale entries, capped at 11 per team
                team_counts: Dict[str, int] = {}
                for e in entities:
                    t = e.get("team")
                    if t and e.get("role") in ("player", "goalkeeper"):
                        team_counts[t] = team_counts.get(t, 0) + 1
                for tid, le in last_known.items():
                    if tid in current_ids:
                        continue
                    t = le.get("team")
                    if t and le.get("role") in ("player", "goalkeeper"):
                        if team_counts.get(t, 0) >= 11:
                            continue
                        team_counts[t] = team_counts.get(t, 0) + 1
                    entities.append({**le, "stale": True})
                rec = {
                    "frame_index": frame_index,
                    "image_id": str(image_id),
                    "entities": entities,
                }
                jf.write(json.dumps(rec) + "\n")
                frames_buf.append(rec)
                frame_index += 1

        manifest = {
            "version": 1,
            "video_name": video_name,
            "fps": fps,
            "timer_offset_sec": self.timer_offset_sec,
            "n_frames": frame_index,
            "pitch_width_m": PITCH_WIDTH_M,
            "pitch_height_m": PITCH_HEIGHT_M,
            "radar_png": "Radar.png",
            "frames_jsonl": "frames.jsonl",
        }
        with open(out_dir / "manifest.json", "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

        bundle = {"manifest": manifest, "frames": frames_buf}
        data_js = out_dir / "data.js"
        with open(data_js, "w", encoding="utf-8") as df:
            df.write("window.__BEV__ = ")
            json.dump(bundle, df)
            df.write(";\n")

        if html_src.is_file():
            tpl = html_src.read_text(encoding="utf-8")
            b64 = base64.b64encode(
                json.dumps(bundle, separators=(",", ":")).encode("utf-8")
            ).decode("ascii")
            marker = '<body data-bev64="">'
            if marker not in tpl:
                log.warning("BevWebExport: template missing %r; copying raw HTML", marker)
                shutil.copy2(html_src, out_dir / "bev_replay.html")
            else:
                merged = tpl.replace(marker, f'<body data-bev64="{b64}">', 1)
                (out_dir / "bev_replay.html").write_text(merged, encoding="utf-8")

        log.info(
            "BevWebExport: wrote %s (%d frames), %s, bev_replay.html — open HTML in browser",
            jsonl_path,
            frame_index,
            data_js.name,
        )
