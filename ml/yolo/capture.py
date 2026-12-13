"""Capture webcam photos for the posture dataset, sorted into one folder per posture.

Keys: 1-4 start saving photos of that posture (1 per second), space pauses, q quits.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from classes import POSTURES

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "webcam"
SAVE_INTERVAL_S = 1.0


def draw_overlay(view, posture, counts, target):
    status, color = (f"REC {posture}", (0, 0, 255)) if posture else ("paused", (0, 200, 255))
    cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    for i, name in enumerate(POSTURES):
        count = f"{counts[name]}/{target}" if target else counts[name]
        line = f"{i + 1}: {name} ({count})"
        cv2.putText(view, line, (10, 60 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(view, "space: pause   q: quit", (10, view.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", help="name of this recording session, e.g. s1")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--target", type=int, help="photos per posture in this session; pauses when reached")
    args = parser.parse_args()

    session_dir = DATA_DIR / args.session
    counts = {p: len(list((session_dir / p).glob("*.jpg"))) for p in POSTURES}
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    posture = None
    last_saved = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("The camera stopped sending frames")
            now = time.monotonic()
            if posture and args.target and counts[posture] >= args.target:
                posture = None
            if posture and now - last_saved >= SAVE_INTERVAL_S:
                out_dir = session_dir / posture
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%H%M%S_%f")
                cv2.imwrite(str(out_dir / f"{args.session}_{posture}_{stamp}.jpg"), frame)
                counts[posture] += 1
                last_saved = now

            view = cv2.flip(frame, 1)
            draw_overlay(view, posture, counts, args.target)
            cv2.imshow("capture", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                posture = None
            elif ord("1") <= key < ord("1") + len(POSTURES):
                posture = POSTURES[key - ord("1")]
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print({**counts, "saved_to": str(session_dir)})


if __name__ == "__main__":
    main()
