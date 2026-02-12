#!/usr/bin/env python3
"""
Realtime serial-driven temperature analyzer + plotting

Plots (live):
 1) Temperature readings over time
 2) Gradient of temperature (rate-of-change) computed over 5-minute intervals (°C / second)
 3) Rolling mean over 5-minute window with ±3σ bounds

Behavior:
 - Reads sensor blocks from serial (same DATA_PATTERN as your original script)
 - Maintains a fixed-length timestamp/value buffer
 - Uses FuncAnimation to update plots in near-real-time
 - Prints latest energy-like diagnostic when STFT frames would be computed (kept minimal)

You only need to change SERIAL_PORT / BAUD_RATE if your device differs.
"""

import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib

try:
    matplotlib.use("TkAgg")
except Exception:
    pass

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.animation as animation

# Serial import
try:
    import serial
except Exception as e:
    raise RuntimeError("pyserial required: pip install pyserial") from e

# -------------------------
# Serial & parsing config
# -------------------------
SERIAL_PORT = "/dev/ttyUSB0"  # <<< CHANGE to your device
BAUD_RATE = 115200
SERIAL_TIMEOUT = 0.1  # seconds to wait on read

# Regex pattern (Altitude, Temperature, Pressure) - reuse your pattern
DATA_PATTERN = re.compile(
    r".*Altitude:\s*(-?\d+\.\d+)\s*m\s*\(Approx\).*"
    r"Temperature:\s*(-?\d+\.\d+)\s*\*C\s*"
    r"Pressure:\s*(\d+\.\d+)\s*Pa.*",
    re.DOTALL,
)

serial_buffer = ""


# -------------------------
# Config
# -------------------------
@dataclass
class Config:
    sampling_hz: float = 10.0  # set to match your sensor (100ms -> 10 Hz)
    buffer_minutes: int = 60  # keep more history for rolling windows

    plot_refresh_poll_sec: float = 0.1
    plot_window_seconds: int = 1200  # 20 minutes default display window

    @property
    def sampling_interval_sec(self) -> float:
        return 1.0 / self.sampling_hz

    @property
    def buffer_size(self) -> int:
        return int(self.buffer_minutes * 60 * self.sampling_hz)


CONFIG = Config()


# -------------------------
# Buffer (timestamps + temps)
# -------------------------
class TemperatureBuffer:
    def __init__(self, maxlen: int):
        self.buffer = deque(maxlen=maxlen)

    def append(self, timestamp: pd.Timestamp, value: float):
        self.buffer.append((timestamp, value))

    def get_data(self):
        if not self.buffer:
            return pd.DatetimeIndex([]), np.array([])
        timestamps = pd.DatetimeIndex([t for t, _ in self.buffer])
        values = np.array([v for _, v in self.buffer], dtype=float)
        return timestamps, values

    def __len__(self):
        return len(self.buffer)


# -------------------------
# Analyzer: computes the three metrics
# -------------------------
class Analyzer:
    def __init__(self, config: Config = CONFIG):
        self.config = config
        self.buffer = TemperatureBuffer(maxlen=config.buffer_size)

        # window for 5 minutes in samples
        self.window_seconds = 5 * 60
        self.window_samples = max(
            1, int(np.round(self.window_seconds * self.config.sampling_hz))
        )

    def append_sample(self, timestamp: pd.Timestamp, value: float):
        self.buffer.append(timestamp, float(value))

    def compute(self):
        """Return a dict with:
        - timestamps (pd.DatetimeIndex)
        - temps (np.array)
        - gradient (np.array): rate-of-change computed as (temp[t] - temp[t - window]) / window_seconds -> °C/sec
        - rolling_mean (np.array)
        - rolling_std (np.array)
        """
        timestamps, temps = self.buffer.get_data()
        if len(temps) == 0:
            return None

        # Prepare pandas Series for convenience (indexed by timestamps)
        s = pd.Series(temps, index=timestamps)

        # 1) Temperature series (already have)

        # 2) Gradient over a 5-minute interval (°C / second)
        # For each index i >= window_samples: gradient[i] = (temps[i] - temps[i-window_samples]) / window_seconds
        grad = np.full_like(temps, np.nan, dtype=float)
        if len(temps) > self.window_samples:
            # use vectorized difference
            diff = (
                temps[self.window_samples :] - temps[: len(temps) - self.window_samples]
            )
            grad[self.window_samples :] = diff / float(self.window_seconds)

        # 3) Rolling mean and std over the 5-minute window
        # Use pandas rolling (window in number of samples)
        roll_mean = (
            s.rolling(window=self.window_samples, min_periods=1).mean().to_numpy()
        )
        roll_std = (
            s.rolling(window=self.window_samples, min_periods=1).std(ddof=0).to_numpy()
        )

        return {
            "timestamps": timestamps,
            "temps": temps,
            "gradient": grad,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "window_seconds": self.window_seconds,
            "window_samples": self.window_samples,
        }


# -------------------------
# Plotting
# -------------------------
class LivePlot:
    def __init__(self, analyzer: Analyzer):
        self.analyzer = analyzer
        plt.ion()
        self.fig, (self.ax_temp, self.ax_grad, self.ax_mean) = plt.subplots(
            3,
            1,
            figsize=(12, 9),
            sharex=True,
            gridspec_kw={"height_ratios": [1, 1, 1]},
        )
        self.fig.tight_layout(pad=3.0)

        self.plot_window = pd.Timedelta(seconds=CONFIG.plot_window_seconds)

        self.fig.show()
        plt.pause(0.01)

    def update(self, results):
        if results is None:
            self._show_waiting()
            return

        ts = results["timestamps"]
        temps = results["temps"]
        grad = results["gradient"]
        mean = results["roll_mean"]
        std = results["roll_std"]

        latest_time = ts[-1]
        window_start = latest_time - self.plot_window

        # mask for window
        mask = ts >= window_start
        if not mask.any():
            # if nothing in window, still show last samples
            mask = np.ones_like(ts, dtype=bool)

        ts_win = ts[mask]
        temps_win = temps[mask]
        grad_win = grad[mask]
        mean_win = mean[mask]
        std_win = std[mask]

        # Convert timestamps for plotting
        t_nums = mdates.date2num(ts_win.to_pydatetime())

        # --- top: temperature time series ---
        self.ax_temp.clear()
        self.ax_temp.plot(ts_win, temps_win, "-", linewidth=1.5)
        self.ax_temp.scatter([ts_win[-1]], [temps_win[-1]], s=48, zorder=5)
        self.ax_temp.set_ylabel("Temperature (°C)")
        self.ax_temp.set_title("Temperature")
        self.ax_temp.grid(True, alpha=0.2)

        # --- middle: gradient (°C / second) ---
        self.ax_grad.clear()
        # convert to per-minute for more interpretable units optionally: °C / minute
        grad_per_min = grad_win * 60.0
        self.ax_grad.plot(ts_win, grad_per_min, "-", linewidth=1.2)
        self.ax_grad.axhline(0.0, linestyle="--", linewidth=0.8)
        self.ax_grad.set_ylabel("dT/dt (°C / min)")
        self.ax_grad.set_title(
            f'Gradient over {results["window_seconds"]/60:.0f} min interval'
        )
        self.ax_grad.grid(True, alpha=0.2)

        # --- bottom: rolling mean ± 3σ ---
        self.ax_mean.clear()
        upper = mean_win + 3.0 * std_win
        lower = mean_win - 3.0 * std_win
        self.ax_mean.plot(ts_win, mean_win, "-", linewidth=1.4, label="Rolling mean")
        self.ax_mean.fill_between(ts_win, lower, upper, alpha=0.25, label="±3σ")
        self.ax_mean.set_ylabel("Temperature (°C)")
        self.ax_mean.set_title(
            f'Rolling mean ±3σ ({results["window_seconds"]/60:.0f} min window)'
        )
        self.ax_mean.legend()
        self.ax_mean.grid(True, alpha=0.2)

        # x formatting
        self.ax_mean.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        self.ax_mean.set_xlim(window_start, latest_time)

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _show_waiting(self):
        for ax in (self.ax_temp, self.ax_grad, self.ax_mean):
            ax.clear()
            ax.text(0.5, 0.5, "Waiting for samples...", ha="center", va="center")
        self.fig.canvas.draw_idle()


# -------------------------
# Serial helper
# -------------------------


def open_serial():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=SERIAL_TIMEOUT)
        print(f"✅ Connected to {SERIAL_PORT} at {BAUD_RATE} baud.")
        return ser
    except serial.SerialException as e:
        raise RuntimeError(f"Error opening serial port {SERIAL_PORT}: {e}")


def read_and_parse_data_from_serial(ser):
    global serial_buffer
    parsed = []
    try:
        while ser.in_waiting:
            chunk = ser.read(ser.in_waiting).decode("utf-8", errors="ignore")
            serial_buffer += chunk
    except Exception as e:
        print(f"[Serial] read error: {e}")

    while True:
        match = DATA_PATTERN.search(serial_buffer)
        if not match:
            break
        altitude = float(match.group(1))
        temp = float(match.group(2))
        pressure = float(match.group(3))
        parsed.append((temp, pressure, altitude))
        serial_buffer = serial_buffer[match.end() :]

    return parsed


# -------------------------
# Main + animation
# -------------------------


def main():
    analyzer = Analyzer()
    plotter = LivePlot(analyzer)

    try:
        ser = open_serial()
    except Exception as e:
        print(e)
        return None

    def animate(_frame):
        # read serial
        blocks = read_and_parse_data_from_serial(ser)
        if blocks:
            for temp, pressure, altitude in blocks:
                ts = pd.Timestamp.now()
                analyzer.append_sample(ts, temp)

        results = analyzer.compute()
        plotter.update(results)

    anim = animation.FuncAnimation(
        plt.gcf(),
        animate,
        interval=int(CONFIG.plot_refresh_poll_sec * 1000),
        cache_frame_data=False,
    )

    return anim, ser, analyzer


if __name__ == "__main__":
    try:
        result = main()
        if result is None:
            raise SystemExit(0)
        anim, ser, analyzer = result
        plt.show(block=True)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        try:
            if ser and ser.is_open:
                ser.close()
                print("Serial port closed.")
        except Exception:
            pass
        print("Exiting.")
