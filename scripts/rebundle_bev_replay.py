"""Embed data.js bundle into bev_replay.html for file:// playback (no full re-track)."""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder",
        type=Path,
        help="Folder containing data.js and the bev_replay.html template copy",
    )
    p.add_argument(
        "--template",
        type=Path,
        default=None,
        help="Path to bev_replay.html template (default: sn_gamestate/visualization/web/bev_replay.html)",
    )
    args = p.parse_args()
    folder = args.folder.resolve()
    data_js = folder / "data.js"
    if not data_js.is_file():
        raise SystemExit(f"Missing {data_js}")

    raw = data_js.read_text(encoding="utf-8").strip()
    m = re.match(r"^\s*window\.__BEV__\s*=\s*(.+);\s*$", raw, re.DOTALL)
    if not m:
        raise SystemExit("Could not parse data.js (expected window.__BEV__ = ... ;)")
    bundle = json.loads(m.group(1))

    if args.template is not None:
        tpl_path = args.template.resolve()
    else:
        tpl_path = (
            Path(__file__).resolve().parents[1]
            / "sn_gamestate"
            / "visualization"
            / "web"
            / "bev_replay.html"
        )
    if not tpl_path.is_file():
        raise SystemExit(f"Missing template {tpl_path}")

    tpl = tpl_path.read_text(encoding="utf-8")
    b64 = base64.b64encode(json.dumps(bundle, separators=(",", ":")).encode("utf-8")).decode(
        "ascii"
    )
    marker = '<body data-bev64="">'
    if marker not in tpl:
        raise SystemExit(f"Template must contain exactly: {marker!r}")
    merged = tpl.replace(marker, f'<body data-bev64="{b64}">', 1)
    out_html = folder / "bev_replay.html"
    out_html.write_text(merged, encoding="utf-8")
    print(f"Wrote {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
