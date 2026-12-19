# GESTO CLASS

An ESP32 and an HC-SR04 ultrasonic sensor measure the distance to a moving hand. A Python classifier on the computer uses 20 consecutive readings to recognize when the hand **approaches, moves away, stays still or moves back and forth**.

[Explore the executed notebook (French)](Notebook_V2.ipynb) · [View the data](data/) · [Open the ESP32 sketch](hardware/gesture_project_V2/gesture_project_V2.ino)

<img src="docs/images/prototype.jpg" alt="GESTO CLASS prototype with an ESP32, two LEDs and a forward-facing ultrasonic sensor on a breadboard" width="580">

The project includes all three reference CSVs. After installing the dependencies, you can reproduce the analysis offline without connecting a board.

## Results

The team recorded 800 labelled sessions with 200 examples per gesture. We reserved 160 sessions for the original test and used stratified five-fold cross-validation on the remaining 640 to select the model. We then evaluated both models on 20 newly recorded gestures without refitting them.

| Evaluation | Decision tree (V1) | K-nearest neighbors (V2) |
|---|---:|---:|
| Mean validation macro F1 (five folds) | 98.28% | **99.53%** |
| Original test accuracy | 158/160 · 98.75% | **160/160 · 100%** |
| New recording accuracy | 15/20 · 75% | **19/20 · 95%** |
| New recording macro F1 | 66.67% | **94.95%** |

The selected KNN uses nine neighbors, Euclidean distance and uniform voting. A `StandardScaler` inside the training pipeline learns the scale of each feature separately in each fold.

![Confusion matrices for 20 new recordings. The decision tree confuses all five move-away gestures with back-and-forth motions. KNN makes this error once.](docs/images/new-session-confusion.png)

**Where the models differ.** The first row represents the five new *éloignement* gestures. The tree classified all five as *va-et-vient*. KNN recovered four. The remaining error, session 8, contains a sudden distance spike that may have affected the prediction.

**Scope.** The results above come from recorded measurements. The acquisition and live prediction workflows have also been tested with the ESP32–HC-SR04 setup. The additional set contains five examples per class and no participant IDs. The classifier assigns every valid window a gesture, even in the absence of a deliberate movement.

## Run the project

Use Python 3.12 or 3.13. Start in the repository root. Keep the notebook, `scripts/` and `data/` together.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open [Notebook_V2.ipynb](Notebook_V2.ipynb) and run all cells in order. Section 10 replays a single recorded gesture. Section 11 exports the fitted model and checks the predictions after loading it again. Section 12 evaluates the additional 20 sessions. Generated figures, metrics and the model stay in the ignored `resultats_v2/` directory.

The commands below use `python` from your virtual environment. In Windows PowerShell, you can substitute `.\.venv\Scripts\python.exe` for `python` without activating the environment.

### Replay individual predictions

Run these commands after section 11. Only load a Joblib model you generated locally or otherwise trust.

```bash
python scripts/predict_gesture.py --replay data/raw_measurements_800_sessions.csv --session 19
python scripts/predict_gesture.py --replay data/raw_measurements_20261219_192031.csv --session 8
```

The first command predicts *Rapprochement* correctly. The second reproduces the *Éloignement* / *Va-et-vient* confusion discussed above. Session IDs are local to each recording file.

## Data and features

| Source | Rows | Purpose |
|---|---:|---|
| [Original measurements](data/raw_measurements_800_sessions.csv) | 16,000 | Distance in cm and elapsed time in seconds, 20 readings per session |
| [Reference features](data/gesture_features_model.csv) | 800 | Six features and one label per session |
| [New measurements](data/raw_measurements_20261219_192031.csv) | 400 | Additional evaluation only |

The features are mean, minimum and maximum distance, net change, speed and population variance. The reference feature CSV stores signed velocity. The model uses its absolute value and keeps direction in `dist_change`. The input excludes the session ID and the label.

Rebuild the original table and run the regression tests without a board or a saved model.

```bash
python scripts/build_features.py
python -m unittest discover -s tests -v
```

The feature builder writes a traceable table, a model input CSV and a quality report to `resultats_v2/processed/`. It rejects invalid sensor windows and flags irregular sampling. We kept all 133 flagged sessions in the original dataset so that both models used the same split.

## Optional hardware workflow

The [Arduino sketch](hardware/gesture_project_V2/gesture_project_V2.ino) targets an ESP32. It sends one distance in centimetres per line at 115200 baud, with a nominal sampling period of 100 ms and an accepted range of 5–60 cm. The sketch uses GPIO 5 for TRIG, GPIO 18 for ECHO and GPIO 22 for the green LED.

**Electrical precautions.** Use a common ground and a suitable voltage divider or level shifter between a 5 V HC-SR04 ECHO output and the 3.3 V ESP32 input. The prototype photo is for identification. Verify the electrical connections before powering the circuit. See [Adafruit’s HC-SR04 guide](https://learn.adafruit.com/distance-measurement-ultrasound-hcsr04/connect-the-sensor).

Upload the sketch using the correct board profile. Close the Arduino Serial Monitor, choose the port shown on your computer and run one command at a time. Replace `COM5` with the actual port.

```bash
python scripts/collect_dataset.py --port COM5 --check
python scripts/collect_dataset.py --port COM5
python scripts/predict_gesture.py --port COM5
python scripts/predict_gesture.py --port COM5 --continuous
```

The check reads one window without writing a file. The collector saves complete sessions to `data/recordings/`, which Git ignores. Prediction requires the model exported in section 11. Live prediction supports prompted acquisition and continuous mode, which advances by five readings per window.

## Team

Maram Othmani · Yomna Hlaili · Omar Ayadi · Mohamed Ghassen Krimi

Faculté des Sciences de Tunis · LCE3–IoT3 · IA & Machine Learning · 2026–2027

The notebook records the project's methodology, sources and use of ChatGPT as an assistant.
