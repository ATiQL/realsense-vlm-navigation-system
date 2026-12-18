"""Save what the walker sees and reports, as a dated record of a set-up check.

Used during laboratory set-up, before a recorded run, to keep proof of each check: the camera picture
with the three sector readings and the named objects written on it, and one line per check in
`checks.csv` in the same folder. The walker must be running with `--show`, because the picture and
the readings are read from its display.

This records set-up checks only. A test run is recorded by the walker itself with `--evaluate`.

USAGE

    python scripts/snapshot_check.py --label "box on tape 1, 19 in tall"
    python scripts/snapshot_check.py --label "..." --out "../thesis/DTR Thesis/Eval/setup_checks"
"""

import argparse
import csv
import json
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "thesis" / "DTR Thesis" / "Eval" / "setup_checks"


def grab_frame(base: str) -> np.ndarray:
    stream = urllib.request.urlopen(base + "/stream.mjpg", timeout=5)
    buffer = b""
    while True:
        buffer += stream.read(4096)
        start = buffer.find(b"\xff\xd8")
        end = buffer.find(b"\xff\xd9", start + 2)
        if start != -1 and end != -1:
            return cv2.imdecode(np.frombuffer(buffer[start:end + 2], np.uint8), cv2.IMREAD_COLOR)


def read_state(base: str) -> dict:
    events = urllib.request.urlopen(base + "/events", timeout=5)
    for raw in events:
        line = raw.decode("utf-8").strip()
        if line.startswith("data:") and '"sectors"' in line:
            return json.loads(line[5:])
    raise RuntimeError("the display sent no sector readings")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="what was set up, in a few words")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ui", default="http://127.0.0.1:8321")
    args = parser.parse_args()

    state = read_state(args.ui)
    frame = grab_frame(args.ui)
    now = datetime.now()
    sectors = state["sectors"]
    reading = "  ".join(f"{name.upper()} {s['status']} {s['clearance_m']:.2f} m"
                        for name, s in (("left", sectors["left"]), ("centre", sectors["centre"]),
                                        ("right", sectors["right"])))
    objects = ", ".join(f"{o.get('label')} {o.get('distance_m')} m"
                        for o in state.get("objects", [])) or "none"

    rows = state.get("sector_bands", {}).get("rows")
    cols = state.get("sector_bands", {}).get("cols")
    if rows and cols:
        for x1, x2 in cols:
            cv2.rectangle(frame, (x1, rows[0]), (x2 - 1, rows[1]), (0, 255, 255), 1)
    banner = np.zeros((70, frame.shape[1], 3), np.uint8)
    cv2.putText(banner, f"{now:%Y-%m-%d %H:%M:%S}  {args.label}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    short = "   ".join(f"{name} {s['status']} {s['clearance_m']:.2f}m"
                       for name, s in (("L", sectors["left"]), ("C", sectors["centre"]),
                                       ("R", sectors["right"])))
    cv2.putText(banner, short, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(banner, f"objects: {objects}"[:90], (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (200, 200, 200), 1)

    args.out.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in args.label)[:50].strip("_")
    path = args.out / f"{now:%Y%m%d_%H%M%S}_{safe}.jpg"
    cv2.imwrite(str(path), np.vstack([banner, frame]))

    log = args.out / "checks.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["time", "label", "left", "left_m", "centre", "centre_m", "right",
                             "right_m", "objects", "image"])
        writer.writerow([f"{now:%Y-%m-%d %H:%M:%S}", args.label,
                         sectors["left"]["status"], sectors["left"]["clearance_m"],
                         sectors["centre"]["status"], sectors["centre"]["clearance_m"],
                         sectors["right"]["status"], sectors["right"]["clearance_m"],
                         objects, path.name])
    print(path)
    print(reading)
    print("objects:", objects)


if __name__ == "__main__":
    main()
