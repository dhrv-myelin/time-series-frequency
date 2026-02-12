#!/usr/bin/env python3
"""
Serial-driven Spectrogram + Raw Spectral Energy (replaces psutil with sensor serial input)

Behavior:
 - Top: spectrogram (STFT)
 - Middle: raw total spectral energy per STFT frame (no z-score)
 - Bottom: raw temperature time series (sliding fixed-width window)
 - Animation is driven by Matplotlib FuncAnimation and reads serial inside animate()
 - Prints latest energy value to console when new frames appear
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
from scipy import signal

# Serial import (import inside try to give clearer message)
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

# Regex pattern from your sensor script (Altitude, Temperature, Pressure)
DATA_PATTERN = re.compile(
    r".*Altitude:\s*(-?\d+\.\d+)\s*m\s*\(Approx\).*"  # Altitude
    r"Temperature:\s*(-?\d+\.\d+)\s*\*C\s*"  # Temperature
    r"Pressure:\s*(\d+\.\d+)\s*Pa.*",  # Pressure
    re.DOTALL,
)

serial_buffer = ""


# -------------------------
# Analyzer config (adapted)
# -------------------------
@dataclass
class Config:
    sampling_hz: float = 10.0  # set to match your sensor (100ms -> 10 Hz)
    buffer_minutes: int = 10

    stft_nperseg: int = 64
    stft_hop: int = 16
    stft_nfft: int = 128

    plot_refresh_poll_sec: float = 0.05
    plot_window_seconds: int = 120
    max_display_freq: Optional[float] = None

    @property
    def sampling_interval_sec(self) -> float:
        return 1.0 / self.sampling_hz

    @property
    def buffer_size(self) -> int:
        return int(self.buffer_minutes * 60 * self.sampling_hz)

    @property
    def hop_seconds(self) -> float:
        return self.stft_hop / self.sampling_hz


CONFIG = Config()


# -------------------------
# STFT helper
# -------------------------
def calculate_stft(x: np.ndarray, fs: float, nperseg: int, hop_size: int, nfft: int):
    noverlap = max(0, nperseg - hop_size)
    f, t, Zxx = signal.stft(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary=None,
        padded=False,
    )
    return f, t, Zxx


# -------------------------
# Buffer & Analyzer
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


class RealtimeAnalyzer:
    def __init__(self, config: Config = CONFIG):
        self.config = config
        self.buffer = TemperatureBuffer(maxlen=config.buffer_size)
        self.running = False
        self.spike_threshold = 1e6  # set high by default; adjust for your data
        self.baseline_frames = 20
        self.energy_history = deque(maxlen=200)

    def append_sample(self, timestamp: pd.Timestamp, value: float):
        self.buffer.append(timestamp, value)

    def analyze(self):
        timestamps, temps = self.buffer.get_data()
        if len(temps) < self.config.stft_nperseg:
            return None

        f, t_rel, Zxx = calculate_stft(
            temps,
            fs=self.config.sampling_hz,
            nperseg=self.config.stft_nperseg,
            hop_size=self.config.stft_hop,
            nfft=self.config.stft_nfft,
        )
        # absolute times for frames
        t_abs = timestamps[0] + pd.to_timedelta(t_rel, unit="s")

        energy = np.sum(np.abs(Zxx) ** 2, axis=0) if Zxx.size else np.array([])

        # print and detection
        if energy.size > 0:
            latest_energy = energy[-1]
            self.energy_history.append(latest_energy)
            latest_timestamp = t_abs[-1] if len(t_abs) > 0 else pd.Timestamp.now()

            # print latest energy
            print(f"[ENERGY] {latest_timestamp} => {latest_energy:.6g}")

            # optional spike detection (kept but thresholds are conservative)
            if len(self.energy_history) >= self.baseline_frames:
                recent_history = np.array(self.energy_history)
                baseline = recent_history[-self.baseline_frames - 1 : -1]
                baseline_mean = baseline.mean() if baseline.size else 0.0
                if baseline_mean > 0 and latest_energy > baseline_mean * 3:
                    ts = latest_timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    print(
                        f"⚠️  [SPIKE @ {ts}] Energy={latest_energy:.2f} baseline={baseline_mean:.2f}"
                    )

        return {
            "frequencies": f,
            "times": pd.to_datetime(t_abs),
            "stft": Zxx,
            "energy": energy,
            "raw_timestamps": timestamps,
            "raw_temps": temps,
        }


# -------------------------
# Plotting (re-usable from LivePlotter)
# -------------------------
@dataclass
class Config:
    sampling_hz: float = 10.0  # set to match your sensor (100ms -> 10 Hz)
    buffer_minutes: int = 10

    stft_nperseg: int = 64
    stft_hop: int = 16
    stft_nfft: int = 128

    plot_refresh_poll_sec: float = 0.05
    plot_window_seconds: int = 120
    max_display_freq: Optional[float] = None

    @property
    def sampling_interval_sec(self) -> float:
        return 1.0 / self.sampling_hz

    @property
    def buffer_size(self) -> int:
        return int(self.buffer_minutes * 60 * self.sampling_hz)

    @property
    def hop_seconds(self) -> float:
        return self.stft_hop / self.sampling_hz


CONFIG = Config()


# -------------------------
# STFT helper
# -------------------------
def calculate_stft(x: np.ndarray, fs: float, nperseg: int, hop_size: int, nfft: int):
    noverlap = max(0, nperseg - hop_size)
    f, t, Zxx = signal.stft(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary=None,
        padded=False,
    )
    return f, t, Zxx


# -------------------------
# Buffer & Analyzer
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


class RealtimeAnalyzer:
    def __init__(self, config: Config = CONFIG):
        self.config = config
        self.buffer = TemperatureBuffer(maxlen=config.buffer_size)
        self.running = False
        self.spike_threshold = 1e6  # set high by default; adjust for your data
        self.baseline_frames = 20
        self.energy_history = deque(maxlen=200)

    def append_sample(self, timestamp: pd.Timestamp, value: float):
        self.buffer.append(timestamp, value)

    def analyze(self):
        timestamps, temps = self.buffer.get_data()
        if len(temps) < self.config.stft_nperseg:
            return None

        f, t_rel, Zxx = calculate_stft(
            temps,
            fs=self.config.sampling_hz,
            nperseg=self.config.stft_nperseg,
            hop_size=self.config.stft_hop,
            nfft=self.config.stft_nfft,
        )
        # absolute times for frames
        t_abs = timestamps[0] + pd.to_timedelta(t_rel, unit="s")

        energy = np.sum(np.abs(Zxx) ** 2, axis=0) if Zxx.size else np.array([])

        # print and detection
        if energy.size > 0:
            latest_energy = energy[-1]
            self.energy_history.append(latest_energy)
            latest_timestamp = t_abs[-1] if len(t_abs) > 0 else pd.Timestamp.now()

            # print latest energy
            print(f"[ENERGY] {latest_timestamp} => {latest_energy:.6g}")

            # optional spike detection (kept but thresholds are conservative)
            if len(self.energy_history) >= self.baseline_frames:
                recent_history = np.array(self.energy_history)
                baseline = recent_history[-self.baseline_frames - 1 : -1]
                baseline_mean = baseline.mean() if baseline.size else 0.0
                if baseline_mean > 0 and latest_energy > baseline_mean * 3:
                    ts = latest_timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    print(
                        f"⚠️  [SPIKE @ {ts}] Energy={latest_energy:.2f} baseline={baseline_mean:.2f}"
                    )

        return {
            "frequencies": f,
            "times": pd.to_datetime(t_abs),
            "stft": Zxx,
            "energy": energy,
            "raw_timestamps": timestamps,
            "raw_temps": temps,
        }


# -------------------------
# Plotting (re-usable from LivePlotter)
# -------------------------
class PlotManager:
    def __init__(self, analyzer: RealtimeAnalyzer):
        self.analyzer = analyzer
        plt.ion()
        self.fig = plt.figure(figsize=(13, 8))
        gs = self.fig.add_gridspec(3, 1, height_ratios=[1.2, 0.4, 1.0], hspace=0.25)
        self.ax_spec = self.fig.add_subplot(gs[0])
        self.ax_energy = self.fig.add_subplot(gs[1], sharex=self.ax_spec)
        self.ax_raw = self.fig.add_subplot(gs[2], sharex=self.ax_spec)
        self.cbar = None
        self.last_frame_count = 0

        # Precompute fixed number of STFT columns to show in spectrogram image
        hop_seconds = max(1e-6, CONFIG.hop_seconds)
        self.n_cols = max(1, int(np.ceil(CONFIG.plot_window_seconds / hop_seconds)))

        self.fig.show()
        plt.pause(0.01)

    def plot_all(self, results):
        if results is None:
            self.show_waiting()
            return
        # determine latest time from raw timestamps
        raw_ts = results.get("raw_timestamps", pd.DatetimeIndex([]))
        if len(raw_ts) > 0:
            latest_time = raw_ts[-1]
        else:
            latest_time = (
                results["times"][-1]
                if len(results.get("times", []))
                else pd.Timestamp.now()
            )

        window_start = latest_time - pd.Timedelta(seconds=CONFIG.plot_window_seconds)
        self._plot_spectrogram(results, window_start, latest_time)
        self._plot_energy(
            results.get("times", pd.DatetimeIndex([])),
            results.get("energy", np.array([])),
            window_start,
            latest_time,
        )
        self._plot_raw_signal(results, window_start, latest_time)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def show_waiting(self):
        timestamps, temps = self.analyzer.buffer.get_data()
        if len(timestamps) > 0:
            latest_time = timestamps[-1]
        else:
            latest_time = pd.Timestamp.now()
        window_start = latest_time - pd.Timedelta(seconds=CONFIG.plot_window_seconds)

        for ax in (self.ax_spec, self.ax_energy, self.ax_raw):
            ax.clear()
            ax.set_xlim(window_start, latest_time)

        n_samples = len(temps)
        needed = CONFIG.stft_nperseg
        pct = (n_samples / needed) * 100 if needed > 0 else 0

        self.ax_spec.text(
            0.5,
            0.5,
            f"Collecting samples: {n_samples}/{needed} ({pct:.0f}%)\nSpectrogram will begin in ~{max(0, (needed-n_samples)/CONFIG.sampling_hz):.0f}s",
            ha="center",
            va="center",
            fontsize=12,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
        )
        self.ax_spec.set_title("Spectrogram (initializing)")
        if n_samples > 0:
            self.ax_raw.plot(timestamps, temps, "-o", markersize=3)
            self.ax_raw.set_title(f"Raw Temp (current: {temps[-1]:.1f}°C)")
            self.ax_raw.set_ylabel("°C")
            self.ax_raw.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
            self.ax_raw.grid(True)
        self.fig.canvas.draw_idle()

    def _plot_spectrogram(self, results, window_start, window_end):
        """
        Fixed-width spectrogram:
         - Keep image width constant (self.n_cols columns)
         - Right-align newest frames; pad left with tiny values when not enough frames
         - Use imshow with extent to lock x-axis to [window_start, window_end]
        """
        self.ax_spec.clear()
        f = results["frequencies"]
        t_abs = results["times"]
        Zxx = results["stft"]

        # If no STFT frames available, show message and return
        if Zxx.size == 0 or len(t_abs) == 0:
            self.ax_spec.set_xlim(window_start, window_end)
            self.ax_spec.text(0.5, 0.5, "No STFT frames", ha="center", va="center")
            return

        # Frequency mask (keep only non-negative frequencies up to max_freq)
        max_freq = CONFIG.max_display_freq or min(0.5 * CONFIG.sampling_hz, f.max())
        freq_mask = (f >= 0) & (f <= max_freq)
        f_disp = f[freq_mask]
        Zxx_disp_full = Zxx[freq_mask, :]

        if Zxx_disp_full.size == 0:
            self.ax_spec.set_xlim(window_start, window_end)
            self.ax_spec.text(
                0.5, 0.5, "No frequency content", ha="center", va="center"
            )
            return

        # Select frames that fall within the window_start (right-aligned)
        mask = t_abs >= window_start
        if mask.any():
            Zxx_window = Zxx_disp_full[:, mask]
            t_window = t_abs[mask]
        else:
            # If no frames in the window, just take the whole set (will be padded)
            Zxx_window = Zxx_disp_full
            t_window = t_abs

        # Keep only the most recent n_cols frames (right side)
        if Zxx_window.shape[1] > self.n_cols:
            Zxx_sel = Zxx_window[:, -self.n_cols :]
        else:
            # Pad on the left with very small values so image remains fixed width
            n_missing = self.n_cols - Zxx_window.shape[1]
            pad_vals = np.full((Zxx_window.shape[0], n_missing), 1e-12, dtype=complex)
            Zxx_sel = np.concatenate([pad_vals, Zxx_window], axis=1)

        # Convert to power in dB (shape: freqs x n_cols)
        power_db = 10.0 * np.log10(np.abs(Zxx_sel) + 1e-12)

        # Compute numeric extents (matplotlib date numbers) spanning the fixed window
        t_start_num = mdates.date2num(window_start.to_pydatetime())
        t_end_num = mdates.date2num(window_end.to_pydatetime())

        # Frequency extent: from f_disp[0] to f_disp[-1]
        f_low = f_disp[0]
        f_high = f_disp[-1]

        # Display using imshow (freqs x time)
        im = self.ax_spec.imshow(
            power_db,
            extent=[t_start_num, t_end_num, f_low, f_high],
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap="inferno",
        )

        # Axes labels / formatting
        self.ax_spec.set_xlim(window_start, window_end)
        self.ax_spec.set_ylim(0, max_freq)
        self.ax_spec.set_ylabel("Frequency (Hz)")
        self.ax_spec.set_title(f"Spectrogram (last {CONFIG.plot_window_seconds}s)")
        self.ax_spec.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        self.ax_spec.grid(True, alpha=0.2, linestyle="-", linewidth=0.5)

        # Colorbar: create if missing, otherwise update
        if self.cbar is None:
            self.cbar = self.fig.colorbar(im, ax=self.ax_spec, pad=0.01)
            self.cbar.ax.set_ylabel("Power (dB)")
        else:
            self.cbar.update_normal(im)

    def _plot_energy(self, t_abs, energy, window_start, window_end):
        self.ax_energy.clear()
        self.ax_energy.set_xlim(window_start, window_end)

        if energy is None or len(energy) == 0 or len(t_abs) == 0:
            self.ax_energy.text(
                0.5, 0.5, "Waiting for energy frames", ha="center", va="center"
            )
            return

        mask = t_abs >= window_start
        if not mask.any():
            self.ax_energy.text(
                0.5, 0.5, "No energy frames in window", ha="center", va="center"
            )
            return

        t_win = t_abs[mask]
        energy_win = energy[mask] if len(energy) == len(t_abs) else np.array([])

        if energy_win.size == 0:
            self.ax_energy.text(0.5, 0.5, "No energy data", ha="center", va="center")
            return

        t_num = mdates.date2num(t_win.to_pydatetime())
        self.ax_energy.plot(t_num, energy_win, "-", linewidth=1.2, antialiased=True)
        self.ax_energy.set_ylabel("Total spectral energy")
        self.ax_energy.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        self.ax_energy.grid(True, alpha=0.2, linestyle="-", linewidth=0.5)

    def _plot_raw_signal(self, results, window_start, window_end):
        self.ax_raw.clear()
        self.ax_raw.set_xlim(window_start, window_end)

        timestamps = results["raw_timestamps"]
        temps = results["raw_temps"]

        if len(timestamps) == 0:
            self.ax_raw.text(0.5, 0.5, "No raw samples", ha="center", va="center")
            return

        mask = timestamps >= window_start
        ts_win = timestamps[mask]
        temps_win = temps[mask]

        if len(temps_win) == 0:
            self.ax_raw.text(
                0.5, 0.5, "No raw samples in window", ha="center", va="center"
            )
            return

        self.ax_raw.plot(ts_win, temps_win, "-", linewidth=2, antialiased=True)
        self.ax_raw.fill_between(ts_win, temps_win, alpha=0.25)
        self.ax_raw.scatter([ts_win[-1]], [temps_win[-1]], s=80, zorder=5)
        self.ax_raw.set_ylabel("Temperature (°C)")
        self.ax_raw.set_xlabel("Time")
        self.ax_raw.set_title(f"Real-time Temp (current: {temps_win[-1]:.1f}°C)")
        self.ax_raw.grid(True, alpha=0.2, linestyle="-", linewidth=0.5)
        self.ax_raw.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))


# -------------------------
# Serial reading helper
# -------------------------
def open_serial():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=SERIAL_TIMEOUT)
        print(f"✅ Connected to {SERIAL_PORT} at {BAUD_RATE} baud.")
        return ser
    except serial.SerialException as e:
        raise RuntimeError(f"Error opening serial port {SERIAL_PORT}: {e}")


def read_and_parse_data_from_serial(ser):
    """
    Read available serial data and return a list of parsed (temp, pressure, altitude) tuples.
    We return a list because the buffer might contain multiple blocks.
    """
    global serial_buffer
    parsed = []

    # read everything available
    try:
        while ser.in_waiting:
            chunk = ser.read(ser.in_waiting).decode("utf-8", errors="ignore")
            serial_buffer += chunk
    except Exception as e:
        # ignore transient decode/read errors
        print(f"[Serial] read error: {e}")

    # find all complete matches (non-overlapping)
    while True:
        match = DATA_PATTERN.search(serial_buffer)
        if not match:
            break
        altitude = float(match.group(1))
        temp = float(match.group(2))
        pressure = float(match.group(3))

        parsed.append((temp, pressure, altitude))

        # remove matched block
        serial_buffer = serial_buffer[match.end() :]

    return parsed


# -------------------------
# Main App & Animation
# -------------------------
def main():
    analyzer = RealtimeAnalyzer()
    plotter = PlotManager(analyzer)

    # open serial
    try:
        ser = open_serial()
    except Exception as e:
        print(e)
        return None

    analyzer.running = True

    # Animation function: poll serial, append samples, analyze & update plots
    def animate(frame):
        # read any available sensor blocks
        blocks = read_and_parse_data_from_serial(ser)
        if not blocks:
            results = analyzer.analyze()
            if results is None:
                plotter.show_waiting()
            else:
                plotter.plot_all(results)
            return

        for temp, pressure, altitude in blocks:
            ts = pd.Timestamp.now()
            analyzer.append_sample(ts, float(temp))

        results = analyzer.analyze()
        if results is None:
            plotter.show_waiting()
        else:
            plotter.plot_all(results)

    # Create animation and keep a persistent reference.
    # Disable frame-data caching to avoid the unbounded cache warning.
    anim = animation.FuncAnimation(
        plt.gcf(),
        animate,
        interval=100,  # 100 ms (adjust)
        cache_frame_data=False,  # or supply save_count=<int>
    )

    # Return the anim and ser so the caller can keep them alive and close serial afterwards.
    return anim, ser, analyzer


if __name__ == "__main__":
    try:
        result = main()
        if result is None:
            raise SystemExit(0)
        anim, ser, analyzer = result

        # Show the GUI (blocking). The script will continue when the window is closed.
        plt.show(block=True)

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Clean shutdown after the plot window closes or after a KeyboardInterrupt
        analyzer.running = False
        try:
            if ser and ser.is_open:
                ser.close()
                print("Serial port closed.")
        except Exception:
            pass
        print("Exiting.")
