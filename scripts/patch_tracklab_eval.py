import importlib.util
from pathlib import Path


OLD = "self.trackeval_dataset_name = type(self.tracking_dataset).__name__"
NEW = "self.trackeval_dataset_name = self.trackeval_dataset_class.__name__"
CV2_OLD = "video_file, frame_id = file_path.split(\":\")"
CV2_NEW = "video_file, frame_id = file_path.rsplit(\":\", 1)"


def main() -> int:
    spec = importlib.util.find_spec("tracklab.wrappers.eval.trackeval_evaluator")
    if spec is None or spec.origin is None:
        print("Could not locate tracklab evaluator module in active environment.")
        return 1

    targets = [
        (Path(spec.origin), OLD, NEW, "evaluator naming"),
    ]

    cv2_spec = importlib.util.find_spec("tracklab.utils.cv2")
    if cv2_spec is None or cv2_spec.origin is None:
        print("Could not locate tracklab cv2 module in active environment.")
        return 1
    targets.append((Path(cv2_spec.origin), CV2_OLD, CV2_NEW, "windows video path split"))

    for target, old, new, label in targets:
        content = target.read_text(encoding="utf-8")
        if new in content:
            print(f"Already patched ({label}): {target}")
            continue
        if old not in content:
            print(f"Patch anchor not found ({label}) in: {target}")
            return 2
        content = content.replace(old, new, 1)
        target.write_text(content, encoding="utf-8")
        print(f"Patched ({label}): {target}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
