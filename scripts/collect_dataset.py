"""Collect labelled ESP32 gestures or check a serial connection without saving."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time

if __package__:
    from . import features as ft, sensor
else:
    import features as ft
    import sensor

GESTURES = {"1": "rapprochement", "2": "eloignement", "3": "maintien", "4": "va_et_vient"}


def save_observation(path, session_id, gesture, values, times):
    """Create a file only for a complete first session and never overwrite a run."""
    if gesture not in ft.LABELS:
        raise ValueError("Unknown gesture.")
    values = [round(float(d), 2) for d in values]
    times = [round(float(t), 3) for t in times]
    ft.session_features(values, times)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if session_id == 1 else "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if session_id == 1:
            writer.writerow(ft.FIELDNAMES)
        for i, (elapsed, distance) in enumerate(zip(times, values), 1):
            writer.writerow([session_id, gesture, i, elapsed, distance])


def collect(device, path):
    saved = 0
    print("Recording labelled 20-sample sessions. Press Ctrl+C to stop.")
    while True:
        for key, gesture in GESTURES.items():
            print(f"{key}. {ft.LABELS[gesture]}")
        choice = input("Gesture (0 to finish): ").strip()
        if choice == "0":
            print(f"Saved {saved} sessions." if saved else "No sessions saved.")
            return
        if choice not in GESTURES:
            print("Choose a number from the menu.")
            continue
        try:
            repetitions = int(input("Number of repetitions: "))
            if repetitions <= 0:
                raise ValueError
        except ValueError:
            print("Enter a positive integer.")
            continue
        completed = 0
        gesture = GESTURES[choice]
        while completed < repetitions:
            prompt = f"{ft.LABELS[gesture]} {completed+1}/{repetitions}. Enter to start, q for menu: "
            if input(prompt).strip().lower() == "q":
                break
            for n in (3, 2, 1):
                print(n, flush=True)
                time.sleep(1)
            device.reset_input_buffer()
            print("Start the gesture now.", flush=True)
            try:
                values, times = sensor.read_window(device)
                save_observation(path, saved + 1, gesture, values, times)
            except (TimeoutError, ValueError) as exc:
                print(f"{exc} Session discarded. Please retry.")
                continue
            completed += 1
            saved += 1
            print(f"Session {saved} saved ({times[-1]:.3f} s) in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Serial device, e.g. COM5 or /dev/ttyUSB0")
    parser.add_argument("--check", action="store_true", help="Read one window without creating a CSV")
    parser.add_argument("--output-dir", type=Path, default=ft.DATA / "recordings")
    args = parser.parse_args()
    try:
        with sensor.connect(args.port) as device:
            if args.check:
                print("Keep a hand 5 to 60 cm from the sensor.")
                distances, times = sensor.read_window(device)
                print(f"{len(distances)} samples in {times[-1]:.3f} s")
                print("Distances (cm):", distances)
                return
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            collect(device, args.output_dir / f"raw_measurements_{stamp}.csv")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    except (EOFError, KeyboardInterrupt):
        print("\nCollection stopped.")


if __name__ == "__main__":
    main()
