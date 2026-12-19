"""Replay a labelled session or run experimental serial inference on the computer."""
import argparse
from pathlib import Path
import time

import joblib
import numpy as np
import sklearn

if __package__:
    from . import build_features, features as ft, sensor
else:
    import build_features
    import features as ft
    import sensor


def load_model(path):
    """Only load a trusted model exported locally by section 11 of the notebook."""
    if not path.is_file():
        raise FileNotFoundError("Model not found. Run Notebook_V2.ipynb through section 11 first.")
    bundle = joblib.load(path)
    meta = bundle["metadata"]
    if (meta["features"] != ft.FEATURES or meta["speed"] != "absolute"
            or meta["samples_per_session"] != ft.N_SAMPLES):
        raise ValueError("The model uses an incompatible feature schema.")
    if meta["sklearn_version"] != sklearn.__version__:
        raise ValueError("Regenerate the model in this scikit-learn environment.")
    return bundle["model"]


def run_prediction(model, distances, times):
    row = ft.model_input(distances, times)
    start = time.perf_counter()
    pred = model.predict(row)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    duration = times[-1] - times[0]
    print(f"Window: {duration:.3f} s | Prediction only: {elapsed_ms:.3f} ms")
    print(row.to_string(index=False))
    print("Predicted gesture:", ft.LABELS.get(pred, pred))
    if duration > 2.2 or np.diff(times).max() > ft.GAP_WARNING:
        print("Warning: long or irregular sampling interval.")
    return pred


def replay(model, csv_file, session_id):
    raw = build_features.load_raw_data(csv_file)
    group = raw.loc[raw.session_id == session_id]
    if group.empty:
        raise ValueError(f"Session {session_id} not found in {csv_file.name}.")
    distances, times = ft.validate_session(group)
    print(f"Replay: {csv_file.name} | Session {session_id}")
    prediction = run_prediction(model, distances, times)
    print("Recorded gesture:", ft.LABELS[group.gesture.iloc[0]])
    return prediction


def live(model, port, continuous):
    with sensor.connect(port) as device:
        print("Experimental mode. Every window is assigned one of four gestures.")
        if continuous:
            print("Press Ctrl+C to stop.")
            for values, times in sensor.stream_windows(device):
                run_prediction(model, values, times)
            return
        while input("Enter to record a gesture, q to exit: ").strip().lower() != "q":
            device.reset_input_buffer()
            print("Start the gesture now.", flush=True)
            try:
                values, times = sensor.read_window(device)
                run_prediction(model, values, times)
            except (ValueError, TimeoutError) as exc:
                print(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ft.RESULTS / "gesto_class_v2.joblib",
                        help="Trusted local model exported by the notebook")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path, help="Raw CSV containing labelled sessions")
    mode.add_argument("--port", help="Serial device, e.g. COM5")
    parser.add_argument("--session", type=int, help="Session to replay (default: 19)")
    parser.add_argument("--continuous", action="store_true", help="Sliding window, five-sample stride")
    args = parser.parse_args()
    if args.continuous and not args.port:
        parser.error("--continuous requires --port")
    if args.session is not None and args.replay is None:
        parser.error("--session requires --replay")
    try:
        model = load_model(args.model)
        if args.replay:
            replay(model, args.replay, 19 if args.session is None else args.session)
        else:
            live(model, args.port, args.continuous)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")


if __name__ == "__main__":
    main()
