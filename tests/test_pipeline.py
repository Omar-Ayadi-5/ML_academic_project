"""Regression checks for the reference data and gesture processing."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from scripts import build_features, collect_dataset, features as ft, sensor


class ReferenceDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = build_features.load_raw_data(ft.HISTORICAL)
        cls.holdout = build_features.load_raw_data(ft.NEW_TEST)
        cls.table = pd.read_csv(ft.DATA / "gesture_features_model.csv")

    def test_rebuild_matches_every_reference_row(self):
        rebuilt, quality = build_features.build_features(self.history)
        self.assertEqual(len(self.history), 16000)
        self.assertEqual(len(rebuilt), 800)
        self.assertTrue(quality.status.eq("RETAINED").all())
        self.assertEqual(quality.reason.ne("").sum(), 133)
        serialized = rebuilt.drop(columns="session_id").to_csv(
            index=False, float_format="%.4f", lineterminator="\n"
        )
        self.assertEqual(serialized, (ft.DATA / "gesture_features_model.csv").read_text())

    def test_reference_predictions_without_extra_training(self):
        x = self.table[ft.FEATURES].copy()
        x["speed"] = x.speed.abs()
        y = self.table.gesture
        train, test, train_y, test_y = train_test_split(
            x, y, stratify=y, test_size=0.2, random_state=42
        )
        self.assertEqual((len(train), len(test)), (640, 160))
        tree = DecisionTreeClassifier(max_depth=4, random_state=42).fit(train, train_y)
        knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9))
        knn.fit(train, train_y)
        self.assertEqual(int((tree.predict(test) == test_y).sum()), 158)
        self.assertEqual(int((knn.predict(test) == test_y).sum()), 160)

        new, quality = build_features.build_features(self.holdout)
        self.assertEqual(len(self.holdout), 400)
        self.assertEqual(new.gesture.value_counts().to_dict(), dict.fromkeys(ft.LABELS, 5))
        self.assertTrue(quality.status.eq("RETAINED").all())
        inputs = new[ft.FEATURES].round(4)
        inputs["speed"] = inputs.speed.abs()
        self.assertEqual(int((tree.predict(inputs) == new.gesture).sum()), 15)
        errors = new.loc[knn.predict(inputs) != new.gesture, "session_id"]
        self.assertEqual(errors.tolist(), [8])

    def test_approach_keeps_direction_and_absolute_speed(self):
        d, t = ft.validate_session(self.history.loc[self.history.session_id == 19])
        row = ft.model_input(d, t)
        self.assertEqual(row.columns.tolist(), ft.FEATURES)
        self.assertAlmostEqual(row.dist_change.iloc[0], -39.6)
        self.assertAlmostEqual(row.speed.iloc[0], 20.8751)

    def test_reject_corrupt_recordings(self):
        group = self.history.iloc[:20].copy()
        for col, bad in [("elapsed_s", np.inf), ("distance_cm", 99),
                         ("gesture", "unknown"), ("sample_index", 3)]:
            with self.subTest(col=col):
                invalid = group.copy()
                invalid.loc[0, col] = bad
                table, quality = build_features.build_features(invalid)
                self.assertTrue(table.empty)
                self.assertEqual(quality.status.tolist(), ["REJECTED"])

    def test_notebook_is_local_and_has_no_saved_errors(self):
        book = json.loads((ft.ROOT / "Notebook_V2.ipynb").read_text(encoding="utf-8"))
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(source, "notebook-cell", "exec")
                self.assertNotIn("gdown", source)
                self.assertNotIn("drive.google.com", source)
                for output in cell["outputs"]:
                    self.assertNotEqual(output["output_type"], "error")


class SensorTests(unittest.TestCase):
    def test_check_input(self):
        device = Mock()
        for raw in [b"Booting", b"", b"nan", b"inf", b"4.9", b"61", bytes([255])]:
            device.readline.return_value = raw
            self.assertIsNone(sensor.read_distance(device))
        device.readline.return_value = b"22.55\r\n"
        self.assertEqual(sensor.read_distance(device), 22.55)

    def test_incomplete_recordings_create_no_csv(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.csv"
            with self.assertRaises(ValueError):
                collect_dataset.save_observation(path, 1, "maintien", [10], [0])
            self.assertFalse(path.exists())
            for sid in [1, 2]:
                collect_dataset.save_observation(path, sid, "maintien", [10]*20, np.arange(20)/10)
            with self.assertRaises(FileExistsError):
                collect_dataset.save_observation(path, 1, "maintien", [10]*20, np.arange(20)/10)
            frame = build_features.load_raw_data(path)
            self.assertEqual(frame.groupby("session_id").size().to_dict(), {1: 20, 2: 20})

    def test_sliding_windows_reset_after_gap(self):
        device = Mock()
        device.readline.side_effect = [b"8"] * 10 + [b"25"] * 25
        times = list(np.arange(10)/10) + list(2 + np.arange(25)/10)
        with patch.object(sensor.time, "monotonic", side_effect=times):
            stream = sensor.stream_windows(device)
            for _ in range(2):
                values, elapsed = next(stream)
                self.assertEqual(values, [25.0] * 20)
                self.assertEqual(elapsed[-1], 1.9)
        self.assertEqual(device.readline.call_count, 35)


if __name__ == "__main__":
    unittest.main()
