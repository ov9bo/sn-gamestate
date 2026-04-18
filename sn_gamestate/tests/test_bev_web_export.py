"""Smoke test for BEV web export callback (no full TrackLab run)."""

import importlib.util
import json
import tempfile
from pathlib import Path

import pandas as pd

_pkg = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "bev_web_export", _pkg / "visualization" / "bev_web_export.py",
)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
BevWebExportCallback = _mod.BevWebExportCallback


class _TS:
    def __init__(self):
        self.image_metadatas = pd.DataFrame(
            {"file_path": ["f0.jpg", "f1.jpg"], "video_id": [0, 0]},
            index=[100, 101],
        )
        self.video_metadatas = pd.DataFrame({"name": ["testvid"]}, index=[0])


class _Engine:
    def __init__(self):
        self.tracker_state = _TS()


def test_bev_export_writes_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dets = pd.DataFrame(
        [
            {
                "image_id": 100,
                "bbox_pitch": {"x_bottom_middle": 10.0, "y_bottom_middle": 5.0},
                "role": "player",
                "team": "left",
                "track_id": 1,
                "jersey_number": 9.0,
            },
            {
                "image_id": 101,
                "bbox_pitch": {"x_bottom_middle": 11.0, "y_bottom_middle": 5.5},
                "role": "player",
                "team": "left",
                "track_id": 1,
                "jersey_number": 9.0,
            },
        ]
    )
    img_pred = pd.DataFrame()
    cb = BevWebExportCallback(enabled=True, default_fps=25.0, timer_offset_sec=12.0)
    meta = pd.Series({"fps": 25.0})
    cb.on_video_loop_end(_Engine(), meta, 0, dets, img_pred)

    out = Path("visualization/bev_web/testvid")
    assert (out / "frames.jsonl").is_file()
    assert (out / "manifest.json").is_file()
    assert (out / "data.js").is_file()
    assert (out / "bev_replay.html").is_file()
    assert (out / "Radar.png").is_file()
    with open(out / "manifest.json", encoding="utf-8") as f:
        m = json.load(f)
    assert m["n_frames"] == 2
    assert m["timer_offset_sec"] == 12.0
    txt = (out / "data.js").read_text(encoding="utf-8")
    assert txt.startswith("window.__BEV__ = ")
    html = (out / "bev_replay.html").read_text(encoding="utf-8")
    assert 'data-bev64="' in html and 'data-bev64="">' not in html
