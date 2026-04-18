import cv2
import numpy as np
from pathlib import Path

from tracklab.utils.cv2 import draw_text
from tracklab.visualization import ImageVisualizer

from sn_calibration_baseline.soccerpitch import SoccerPitch

import logging

log = logging.getLogger(__name__)

pitch_file = Path(__file__).parent / "Radar.png"

# Module-level cache for last-known player positions (keyed by track_id).
# Cleared at the start of each video by MatchWithRadar.preproces().
_last_known_positions = {}


class Pitch(ImageVisualizer):
    def draw_frame(self, image, detections_pred, detections_gt, image_pred, image_gt):
        draw_pitch(image, detections_pred, detections_gt, image_pred)

class Radar(ImageVisualizer):
    def draw_frame(self, image, detections_pred, detections_gt, image_pred, image_gt):
        for detection, group in zip([detections_pred, detections_gt], ["Predictions", "Ground Truth"]):
            if detection is not None and "bbox_pitch" in detection:
                draw_radar_view(image, detection, group=group)


class RadarOnly(ImageVisualizer):
    def draw_frame(self, image, detections_pred, detections_gt, image_pred, image_gt):
        # Render a clean BEV canvas instead of overlaying on broadcast frame.
        image[:] = 0
        if detections_pred is not None and "bbox_pitch" in detections_pred:
            draw_radar_view(image, detections_pred, group="Predictions")


class MatchWithRadar(ImageVisualizer):
    """Keep broadcast frame visible, overlay a compact BEV radar in the bottom-right corner."""

    def preproces(self, video_detections_pred, video_detections_gt, video_image_pred, video_image_gt):
        _last_known_positions.clear()

    def draw_frame(self, image, detections_pred, detections_gt, image_pred, image_gt):
        if detections_pred is not None and "bbox_pitch" in detections_pred:
            draw_compact_radar(image, detections_pred, use_last_known=True)
        elif _last_known_positions:
            # No current detections — draw only last-known positions
            draw_compact_radar(image, None, use_last_known=True)


def _get_label(detection):
    """Return short label string for a detection, or None."""
    cat = None
    if "jersey_number" in detection.index and detection.get("jersey_number") is not None:
        if "role" in detection.index and detection.get("role") == "player":
            jn = detection.get("jersey_number")
            if not (isinstance(jn, float) and np.isnan(jn)):
                cat = f"{int(jn)}"
    if "role" in detection.index:
        if detection.get("role") == "goalkeeper":
            cat = "GK"
        elif detection.get("role") == "referee":
            cat = "RE"
        elif detection.get("role") == "other":
            cat = "OT"
    return cat


def _draw_labeled_circle(patch, px, py, radius, color, label, font_scale, alpha=1.0):
    """Draw a filled circle with a text label centered inside it."""
    draw_color = color
    if alpha < 1.0:
        draw_color = tuple(int(c * alpha + 128 * (1 - alpha)) for c in color)
    cv2.circle(patch, (px, py), radius, draw_color, -1)
    cv2.circle(patch, (px, py), radius, (0, 0, 0), 1)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        tx = px - tw // 2
        ty = py + th // 2
        cv2.putText(patch, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(patch, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), 1, cv2.LINE_AA)


# Maximum outfield players per team (excludes GK).  Used by dedup logic to
# avoid showing >11 markers for one side.
_MAX_PLAYERS_PER_TEAM = 11

# When a new detection appears within this many meters of a stale (ghost)
# position on the same team, the ghost is assumed to be the same player who
# was re-detected under a new track ID — so the ghost is discarded.
_DEDUP_DISTANCE_M = 12.0


def draw_compact_radar(patch, detections, radar_width_frac=0.30, margin=12, use_last_known=False):
    """Draw a compact BEV radar in the bottom-right corner of the frame."""
    frame_h, frame_w = patch.shape[:2]
    pitch_width = 105 + 2 * 10
    pitch_height = 68 + 2 * 5
    radar_w = int(frame_w * radar_width_frac)
    radar_h = int(radar_w * pitch_height / pitch_width)

    # Load and resize radar background
    if pitch_file is not None:
        radar_img = cv2.resize(cv2.imread(str(pitch_file)), (radar_w, radar_h))
    else:
        radar_img = np.ones((radar_h, radar_w, 3), dtype=np.uint8) * 255

    # Position: bottom-right with margin
    x1 = frame_w - radar_w - margin
    y1 = frame_h - radar_h - margin
    x2 = x1 + radar_w
    y2 = y1 + radar_h

    # Clip to frame bounds
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(frame_w, x2), min(frame_h, y2)
    if x2c <= x1c or y2c <= y1c:
        return

    rh, rw = y2c - y1c, x2c - x1c
    roi = patch[y1c:y2c, x1c:x2c, :]
    radar_crop = radar_img[:rh, :rw, :]
    if roi.size == 0 or radar_crop.size == 0:
        return

    # Blend radar background onto frame
    alpha = 0.7
    patch[y1c:y2c, x1c:x2c, :] = cv2.addWeighted(roi, 1 - alpha, radar_crop, alpha, 0.0)

    # Draw border and team side lines
    cv2.rectangle(patch, (x1c, y1c), (x2c, y2c), (200, 200, 200), 2)
    cv2.line(patch, (x1c, y1c), (x1c, y2c), (0, 0, 255), 3)
    cv2.line(patch, (x2c, y1c), (x2c, y2c), (255, 0, 0), 3)

    # Scale factors: pitch coords -> pixel offset from radar center
    sx = radar_w / pitch_width
    sy = radar_h / pitch_height
    cx = x1 + radar_w // 2
    cy = y1 + radar_h // 2

    circle_r = max(6, int(sx * 4))
    font_scale = max(0.25, sx * 0.55)
    ball_r = max(4, int(sx * 2.5))

    current_track_ids = set()
    # Collect current detection positions per team for dedup
    current_positions = []  # list of (team, x, y)

    if detections is not None:
        for _, detection in detections.iterrows():
            bbox_name = "bbox_pitch"
            if not isinstance(detection.get(bbox_name), dict):
                continue
            x_middle = np.clip(detection[bbox_name]["x_bottom_middle"], -10000, 10000)
            y_middle = np.clip(detection[bbox_name]["y_bottom_middle"], -10000, 10000)

            # Determine color and role
            is_ball = "role" in detection.index and detection.get("role") == "ball"
            if is_ball:
                color = (255, 255, 255)
            elif "role" in detection.index and detection.get("role") == "referee":
                color = (238, 210, 2)
            elif "role" in detection.index and detection.get("role") == "other":
                color = (0, 255, 0)
            elif "team" in detection.index:
                color = (0, 0, 255) if detection.get("team") == "left" else (255, 0, 0)
            else:
                color = (0, 0, 0)

            px = int(cx + x_middle * sx)
            py = int(cy + y_middle * sy)

            if is_ball:
                cv2.circle(patch, (px, py), ball_r, color, -1)
                cv2.circle(patch, (px, py), ball_r, (0, 0, 0), 2)
                continue

            # Track last-known position
            tid = detection.get("track_id")
            team = detection.get("team")
            if use_last_known and tid is not None and not (isinstance(tid, float) and np.isnan(tid)):
                current_track_ids.add(tid)
                current_positions.append((team, x_middle, y_middle))
                _last_known_positions[tid] = {
                    "x": x_middle,
                    "y": y_middle,
                    "role": detection.get("role"),
                    "team": team,
                    "jersey_number": detection.get("jersey_number"),
                    "color": color,
                }

            cat = _get_label(detection)
            _draw_labeled_circle(patch, px, py, circle_r, color, cat, font_scale)

    # Draw stale (last-known) positions with proximity-based dedup
    if use_last_known:
        stale_ids = [tid for tid in _last_known_positions if tid not in current_track_ids]

        # Remove ghosts that are near a current detection on the same team
        dedup_remove = set()
        for tid in stale_ids:
            info = _last_known_positions[tid]
            s_team = info.get("team")
            sx_m, sy_m = info["x"], info["y"]
            for c_team, cx_m, cy_m in current_positions:
                if c_team == s_team:
                    dist = ((sx_m - cx_m) ** 2 + (sy_m - cy_m) ** 2) ** 0.5
                    if dist < _DEDUP_DISTANCE_M:
                        dedup_remove.add(tid)
                        break
        for tid in dedup_remove:
            del _last_known_positions[tid]

        # Rebuild stale list after dedup
        stale_ids = [tid for tid in _last_known_positions if tid not in current_track_ids]

        # Count current players per team and cap stale additions at 11 total
        team_counts = {}
        for _, cx_m, cy_m in current_positions:
            pass
        # Count from current detections
        if detections is not None:
            for _, det in detections.iterrows():
                t = det.get("team")
                r = det.get("role")
                if t and r in ("player", "goalkeeper"):
                    team_counts[t] = team_counts.get(t, 0) + 1

        for tid in stale_ids:
            info = _last_known_positions[tid]
            t = info.get("team")
            r = info.get("role")
            if t and r in ("player", "goalkeeper"):
                count = team_counts.get(t, 0)
                if count >= _MAX_PLAYERS_PER_TEAM:
                    continue
                team_counts[t] = count + 1
            x_m = np.clip(info["x"], -10000, 10000)
            y_m = np.clip(info["y"], -10000, 10000)
            px = int(cx + x_m * sx)
            py = int(cy + y_m * sy)
            color = info.get("color", (0, 0, 0))
            cat = None
            jn = info.get("jersey_number")
            if jn is not None and not (isinstance(jn, float) and np.isnan(jn)):
                cat = f"{int(jn)}"
            if info.get("role") == "goalkeeper":
                cat = "GK"
            elif info.get("role") == "referee":
                cat = "RE"
            elif info.get("role") == "other":
                cat = "OT"
            _draw_labeled_circle(patch, px, py, circle_r, color, cat, font_scale, alpha=0.4)


def draw_pitch(
    patch,
    detections_pred,
    detections_gt,
    image_pred,
    line_thickness=3,
):
    # Draw the lines on the image pitch
    if "lines" in image_pred:
        image_height, image_width, _ = patch.shape
        for name, line in image_pred["lines"].items():
            if name == "Circle central" and len(line) > 4:
                points = np.array([(int(p["x"] * image_width), int(p["y"]*image_height)) for p in line])
                ellipse = cv2.fitEllipse(points)
                cv2.ellipse(patch, ellipse, color=SoccerPitch.palette[name], thickness=line_thickness)
            else:
                for j in np.arange(len(line)-1):
                    cv2.line(
                        patch,
                        (int(line[j]["x"] * image_width), int(line[j]["y"] * image_height)),
                        (int(line[j+1]["x"] * image_width), int(line[j+1]["y"] * image_height)),
                        color=SoccerPitch.palette[name],
                        thickness=line_thickness,  # TODO : make this a parameter
                    )

def draw_radar_view(patch, detections, scale=4, delta=32, group="Ground Truth"):
    frame_h, frame_w = patch.shape[:2]
    pitch_width = 105 + 2 * 10  # pitch size + 2 * margin
    pitch_height = 68 + 2 * 5  # pitch size + 2 * margin
    sign = -1 if group == "Ground Truth" else +1
    y_delta = 3
    radar_center_x = int(frame_w / 2 - pitch_width * scale / 2 * sign - delta * sign)
    radar_center_y = int(frame_h - pitch_height * scale / 2 - y_delta)
    radar_top_x = int(radar_center_x - pitch_width * scale / 2)
    radar_top_y = int(frame_h - pitch_height * scale - y_delta)
    radar_width = int(pitch_width * scale)
    radar_height = int(pitch_height * scale)
    if pitch_file is not None:
        radar_img = cv2.resize(cv2.imread(str(pitch_file)), (pitch_width * scale, pitch_height * scale))
        cv2.line(radar_img, (0, 0), (0, radar_img.shape[0]), thickness=6, color=(0, 0, 255))
        cv2.line(radar_img, (radar_img.shape[1], 0), (radar_img.shape[1], radar_img.shape[0]), thickness=6, color=(255, 0, 0))
    else:
        radar_img = np.ones((pitch_height * scale, pitch_width * scale, 3)) * 255

    # Clip the target ROI to frame bounds to avoid empty slices in addWeighted.
    y1 = max(0, radar_top_y)
    y2 = min(patch.shape[0], radar_top_y + radar_height)
    x1 = max(0, radar_top_x)
    x2 = min(patch.shape[1], radar_top_x + radar_width)
    if y2 <= y1 or x2 <= x1:
        return

    roi = patch[y1:y2, x1:x2, :]
    h, w = roi.shape[:2]
    radar_img = radar_img[:h, :w, :]
    if roi.size == 0 or radar_img.size == 0:
        return

    alpha = 0.3
    patch[y1:y2, x1:x2, :] = cv2.addWeighted(roi, 1 - alpha, radar_img, alpha, 0.0)
    draw_text(
        patch,
        group,
        (radar_center_x, radar_top_y - 5),
        0, 1, 1,
        color_txt=(255, 255, 255),
        color_bg=None,
        alignH="c",
        alignV="t",
    )
    for name, detection in detections.iterrows():
        if "role" in detection and detection.role == "ball":
            # Draw ball as white circle
            if isinstance(detection.get("bbox_pitch"), dict):
                bx = np.clip(detection["bbox_pitch"]["x_bottom_middle"], -10000, 10000)
                by = np.clip(detection["bbox_pitch"]["y_bottom_middle"], -10000, 10000)
                cv2.circle(
                    patch,
                    (radar_center_x + int(bx * scale), radar_center_y + int(by * scale)),
                    max(scale, 3),
                    (255, 255, 255),
                    -1,
                )
                cv2.circle(
                    patch,
                    (radar_center_x + int(bx * scale), radar_center_y + int(by * scale)),
                    max(scale, 3),
                    (0, 0, 0),
                    1,
                )
            continue
        if "role" in detection and "team" in detection:
            color = (0, 0, 255) if detection.team == "left" else (255, 0, 0)
        else:
            color = (0, 0, 0)
        bbox_name = "bbox_pitch"
        if not isinstance(detection[bbox_name], dict):
            continue
        x_middle = np.clip(detection[bbox_name]["x_bottom_middle"], -10000, 10000)
        y_middle = np.clip(detection[bbox_name]["y_bottom_middle"], -10000, 10000)
        cat = None
        if "jersey_number" in detection and detection.jersey_number is not None:
            if "role" in detection and detection.role == "player":
                if isinstance(detection.jersey_number, float) and np.isnan(detection.jersey_number):
                    cat = None
                else:
                    cat = f"{int(detection.jersey_number)}"

        if "role" in detection:
            if detection.role == "goalkeeper":
                cat = "GK"
            elif detection.role == "referee":
                cat = "RE"
                color = (238, 210, 2)
            elif detection.role == "other":
                cat = "OT"
                color = (0, 255, 0)
        if cat is not None:
            draw_text(
                patch,
                cat,
                (radar_center_x + int(x_middle * scale),
                 radar_center_y + int(y_middle * scale)),
                1,
                0.2*scale,
                1,
                color_txt=color,
                color_bg=None,
                alignH="c",
                alignV="b",
            )
        else:
            cv2.circle(
                patch,
                (radar_center_x + int(x_middle * scale),
                 radar_center_y + int(y_middle * scale)),
                scale,
                color=color,
                thickness=-1
            )
