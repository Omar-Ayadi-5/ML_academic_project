"""Rebuild the V1 feature table and timing report from one labelled recording."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import features as ft
else:
    import features as ft


def load_raw_data(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing = set(ft.FIELDNAMES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df = df[ft.FIELDNAMES].copy()
    df["gesture"] = df["gesture"].astype("string").str.strip().str.lower()
    for col in ["session_id", "sample_index", "elapsed_s", "distance_cm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_features(df):
    rows, checks = [], []
    for sid, group in df.groupby("session_id", sort=True, dropna=False):
        item = {"session_id": sid, "gesture": group.gesture.iloc[0], "sample_count": len(group)}
        try:
            if not np.isfinite(sid) or int(sid) != sid:
                raise ValueError("Invalid session ID.")
            distances, times = ft.validate_session(group)
            values = ft.session_features(distances, times)
        except (TypeError, ValueError) as exc:
            checks.append({**item, "status": "REJECTED", "reason": str(exc)})
            continue

        duration = times[-1] - times[0]
        max_gap = np.diff(times).max()
        warning = duration > 2.2 or max_gap > ft.GAP_WARNING
        rows.append({"session_id": int(sid), **values, "gesture": item["gesture"]})
        checks.append({
            **item,
            "duration_s": duration,
            "max_sampling_gap_s": max_gap,
            "status": "RETAINED",
            "reason": "Long or irregular sampling interval" if warning else "",
        })
    columns = ["session_id", *ft.FEATURES, "gesture"]
    report = ["session_id", "gesture", "sample_count", "duration_s",
              "max_sampling_gap_s", "status", "reason"]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(checks, columns=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path, default=ft.HISTORICAL)
    parser.add_argument("--output-dir", type=Path, default=ft.RESULTS / "processed")
    args = parser.parse_args()
    out = args.output_dir
    try:
        raw = load_raw_data(args.csv_file)
        table, quality = build_features(raw)
        if out.resolve() == ft.DATA.resolve():
            parser.error("Use a separate output directory to protect the reference data.")
        out.mkdir(parents=True, exist_ok=True)
        for filename, frame in [
            ("gesture_features.csv", table),
            ("gesture_features_model.csv", table[ft.FEATURES + ["gesture"]]),
            ("session_quality_report.csv", quality),
        ]:
            frame.to_csv(out / filename, index=False, float_format="%.4f", lineterminator="\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(raw)} measurements | {len(table)} retained | {len(quality)-len(table)} rejected")
    print(f"Feature tables and quality report: {out}")
    if table.empty:
        raise SystemExit("No complete sessions found. Check the quality report.")


if __name__ == "__main__":
    main()
