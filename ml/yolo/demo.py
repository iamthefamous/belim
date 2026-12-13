"""Live posture detection with ByteTrack tracking on a webcam or a video file.

Each tracked person shows how long their current bad posture has lasted. A phone together with
head_down raises a text-neck warning. Press q to quit.
"""

import argparse
import time

import cv2
from ultralytics import YOLO

BAD_POSTURES = {"forward_head", "head_down", "side_lean"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="runs/posture/weights/best.pt")
    parser.add_argument("--source", default="0", help="camera index or video file")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    bad_since = {}

    for result in model.track(source, stream=True, persist=True, tracker="bytetrack.yaml",
                              conf=args.conf, verbose=False):
        frame = result.plot()
        now = time.monotonic()
        labels = [result.names[int(c)] for c in result.boxes.cls.tolist()]
        ids = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(labels)

        seen = set()
        for label, track_id, xyxy in zip(labels, ids, result.boxes.xyxy.tolist()):
            if track_id is None or label == "phone":
                continue
            seen.add(track_id)
            if label not in BAD_POSTURES:
                bad_since.pop(track_id, None)
                continue
            started = bad_since.setdefault(track_id, now)
            x1, _, _, y2 = (int(v) for v in xyxy)
            cv2.putText(frame, f"{label} for {now - started:.0f}s", (x1 + 5, y2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        for track_id in bad_since.keys() - seen:
            del bad_since[track_id]

        if "phone" in labels and "head_down" in labels:
            cv2.putText(frame, "Text neck: phone + head down", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        cv2.imshow("posture demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
