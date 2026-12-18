"""Measure the camera's tilt from its own motion sensor.

The D455 carries an accelerometer. Held still, it measures only gravity, and the direction of gravity
relative to the camera gives the tilt. Used to record the mounting for item A3 of the laboratory
checklist, where a phone level laid on the camera would measure the phone rather than the lens.

The walker must not be running, because only one program can hold the camera.

Two angles are reported, both 0 when the camera is level:

- forward tilt: the lens pointing up or down
- sideways tilt: the camera leaning left or right

The sign of each depends on the axes of the sensor, so tip the camera slightly to learn which way
is which if that matters.

USAGE

    python scripts/measure_camera_tilt.py            one averaged reading
    python scripts/measure_camera_tilt.py --watch    live reading while adjusting
"""

import argparse
import math
import time

import pyrealsense2 as rs

SAMPLES = 200


def average(pipeline, samples: int) -> tuple[float, float, float]:
    sums = [0.0, 0.0, 0.0]
    count = 0
    while count < samples:
        for frame in pipeline.wait_for_frames():
            if frame.is_motion_frame():
                data = frame.as_motion_frame().get_motion_data()
                sums[0] += data.x
                sums[1] += data.y
                sums[2] += data.z
                count += 1
    return sums[0] / count, sums[1] / count, sums[2] / count


def angles(ax: float, ay: float, az: float) -> tuple[float, float]:
    forward = math.degrees(math.atan2(az, math.hypot(ax, ay)))
    sideways = math.degrees(math.atan2(ax, math.hypot(ay, az)))
    return forward, sideways


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true",
                        help="keep printing the tilt while the camera is adjusted; Ctrl+C to stop")
    args = parser.parse_args()

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.accel)
    pipeline.start(config)
    try:
        time.sleep(1.0)
        if args.watch:
            while True:
                forward, sideways = angles(*average(pipeline, 30))
                print(f"\rforward {forward:+5.1f}   sideways {sideways:+5.1f}   ", end="",
                      flush=True)
        ax, ay, az = average(pipeline, SAMPLES)
    except KeyboardInterrupt:
        print()
        return
    finally:
        pipeline.stop()

    forward, sideways = angles(ax, ay, az)
    print(f"average of {SAMPLES} readings: x={ax:.3f}  y={ay:.3f}  z={az:.3f}  m/s^2")
    print(f"forward tilt:  {forward:+.1f} degrees")
    print(f"sideways tilt: {sideways:+.1f} degrees")


if __name__ == "__main__":
    main()
