"""Shared serial protocol: one distance in centimetres per line, 115200 baud."""
from collections import deque
from contextlib import contextmanager
import time

import numpy as np

if __package__:
    from . import features as ft
else:
    import features as ft


@contextmanager
def connect(port):
    """Import the optional serial driver only when a board is requested."""
    try:
        import serial
    except ImportError as exc:
        raise SystemExit("Install pyserial to use a serial port.") from exc
    try:
        with serial.Serial(port, 115200, timeout=0.5) as device:
            time.sleep(2)  # Allow for ESP32 reset when the port opens.
            device.reset_input_buffer()
            yield device
    except serial.SerialException as exc:
        raise SystemExit(
            f"Serial error on {port}: {exc}\n"
            "Check the selected port and close the Arduino Serial Monitor or other readers."
        ) from exc


def read_distance(device):
    """Ignore startup messages, invalid bytes and out-of-range readings."""
    try:
        distance = float(device.readline().decode("ascii").strip())
    except (UnicodeDecodeError, ValueError):
        return None
    if ft.MIN_CM <= distance <= ft.MAX_CM:
        return distance
    return None


def read_window(device, timeout=6.0):
    """Timestamp samples on arrival, preserving irregular sampling for analysis."""
    values, stamps = [], []
    deadline = time.monotonic() + timeout
    while len(values) < ft.N_SAMPLES:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Incomplete recording ({len(values)}/{ft.N_SAMPLES} samples).")
        d = read_distance(device)
        if d is not None:
            values.append(d)
            stamps.append(time.monotonic())
    elapsed = np.round(np.asarray(stamps) - stamps[0], 3)
    if (np.diff(elapsed) <= 0).any():
        raise ValueError("Repeated timestamps. Check serial buffering and retry.")
    return values, elapsed


def stream_windows(device, hop=5):
    """Emit 20-sample windows with a default stride of five valid samples."""
    if hop < 1:
        raise ValueError("Window stride must be positive.")
    values = deque(maxlen=ft.N_SAMPLES)
    times = deque(maxlen=ft.N_SAMPLES)
    count = 0
    while True:
        d = read_distance(device)
        if d is None:
            continue
        now = time.monotonic()
        if times and now - times[-1] > ft.GAP_WARNING:
            values.clear()
            times.clear()
            count = 0
        values.append(d)
        times.append(now)
        count += 1
        if len(values) == ft.N_SAMPLES and (count - ft.N_SAMPLES) % hop == 0:
            elapsed = np.round(np.asarray(times) - times[0], 3)
            if (np.diff(elapsed) > 0).all() and elapsed[-1] <= 2.2:
                yield list(values), elapsed
