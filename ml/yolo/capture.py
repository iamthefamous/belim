"""Capture webcam photos for the posture dataset, sorted into one folder per posture.

Keys: 1-4 start a hold of that posture: after 2 s to get into the pose, 1 photo per second until
space, --hold or --target pauses it. q quits.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from classes import POSTURES

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "webcam"
SAVE_INTERVAL_S = 1.0
# Pressing the key means reaching for the keyboard, so the first photo waits until the pose is back.
START_DELAY_S = 2.0


def status_line(posture, held, hold):
    if not posture:
        return "paused", (0, 200, 255)
    if held == 0:
        return f"get ready: {posture}", (0, 200, 255)
    progress = f" {held}/{hold}" if hold else ""
    return f"REC {posture}{progress}", (0, 0, 255)


def draw_overlay(view, status, color, counts, target):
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
    parser.add_argument("--hold", type=int, help="photos per hold; pauses after each so you can change position")
    args = parser.parse_args()

    session_dir = DATA_DIR / args.session
    counts = {p: len(list((session_dir / p).glob("*.jpg"))) for p in POSTURES}
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    posture = None
    held = 0
    next_shot = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("The camera stopped sending frames")
            now = time.monotonic()
            if posture and args.target and counts[posture] >= args.target:
                posture = None
            if posture and args.hold and held >= args.hold:
                posture = None
            if posture and now >= next_shot:
                out_dir = session_dir / posture
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%H%M%S_%f")
                cv2.imwrite(str(out_dir / f"{args.session}_{posture}_{stamp}.jpg"), frame)
                counts[posture] += 1
                held += 1
                next_shot = now + SAVE_INTERVAL_S

            view = cv2.flip(frame, 1)
            draw_overlay(view, *status_line(posture, held, args.hold), counts, args.target)
            cv2.imshow("capture", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                posture = None
            elif ord("1") <= key < ord("1") + len(POSTURES):
                posture = POSTURES[key - ord("1")]
                held = 0
                next_shot = now + START_DELAY_S
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print({**counts, "saved_to": str(session_dir)})


if __name__ == "__main__":
    main()
