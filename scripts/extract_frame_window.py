import argparse
from pathlib import Path

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract a frame window to a new MP4.")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output", required=True, help="Output video path")
    parser.add_argument("--start-frame", type=int, required=True, help="Start frame index (0-based)")
    parser.add_argument("--num-frames", type=int, required=True, help="Number of frames to extract")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open output video writer: {out_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    written = 0
    for _ in range(args.num_frames):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1

    writer.release()
    cap.release()
    print(f"Wrote {written} frames to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
