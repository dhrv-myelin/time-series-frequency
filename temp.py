#!/usr/bin/env python3
"""
Real-time CPU Temperature Spectrogram + Raw Spectral Energy Plot

Behavior:
 - Bottom: raw temperature time series (sliding fixed-width window)
 - Top: live spectrogram (STFT)
 - Middle: RAW total spectral energy per STFT frame (no z-score)
 - Frame-driven plotting: UI updates only when STFT produces new frames
 - Prints the latest energy value to the console each time new STFT frame(s) appear

Usage:
    python3 temp_realtime_energy.py

Requirements:
    pip install psutil numpy scipy matplotlib pandas
"""

import time
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib

try:
    matplotlib.use("TkAgg")
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import signal


# -------------------------
# Configuration
# -------------------------
@dataclass
class Config:
    sampling_hz: float = 30.0  # samples per second
    buffer_minutes: int = 10  # raw memory buffer

    stft_nperseg: int = 128  # STFT window length (samples)
    stft_hop: int = 32  # STFT hop (samples)
    stft_nfft: int = 256  # STFT nfft

    plot_refresh_poll_sec: float = 0.05  # poll interval for new frames (s)
    plot_window_seconds: int = 120  # sliding window width (s)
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
# Helpers
# -------------------------
def read_cpu_temp() -> float:
    """Return average CPU temperature (degrees C) via psutil."""
    try:
        import psutil
    except ImportError as e:
        raise RuntimeError("psutil required: pip install psutil") from e

    temps = psutil.sensors_temperatures()
    if not temps:
        raise RuntimeError(
            "No temperature sensors found. Check OS support and permissions."
        )
    for key in ("coretemp", "cpu-thermal", "k10temp", "acpitz"):
        if key in temps:
            entries = temps[key]
            vals = [e.current for e in entries if e.current is not None]
            if vals:
                return float(np.mean(vals))
    for sensor_list in temps.values():
        vals = [e.current for e in sensor_list if e.current is not None]
        if vals:
            return float(np.mean(vals))
    raise RuntimeError("No valid temperature readings found")


def calculate_stft(x: np.ndarray, fs: float, nperseg: int, hop_size: int, nfft: int):
    """Wrapper for scipy STFT matching our parameter names."""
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
        self.lock = threading.Lock()

    def append(self, timestamp: pd.Timestamp, value: float):
        with self.lock:
            self.buffer.append((timestamp, value))

    def get_data(self):
        with self.lock:
            if not self.buffer:
                return pd.DatetimeIndex([]), np.array([])
            timestamps = pd.DatetimeIndex([t for t, _ in self.buffer])
            values = np.array([v for _, v in self.buffer], dtype=float)
        return timestamps, values

    def __len__(self):
        with self.lock:
            return len(self.buffer)


class RealtimeAnalyzer:
    """
    Analyzer computes STFT and returns raw energy per frame.
    """

    def __init__(self, config: Config = CONFIG):
        self.config = config
        self.buffer = TemperatureBuffer(maxlen=config.buffer_size)
        self.running = False
        self.spike_threshold = 1000.0  # Threshold for temperature spike detection
        self.baseline_frames = 20  # Number of frames to use for baseline comparison
        self.energy_history = deque(maxlen=100)  # Keep history of energy values

    def append_sample(self, timestamp: pd.Timestamp, value: float):
        self.buffer.append(timestamp, value)

    def analyze(self):
        timestamps, temps = self.buffer.get_data()
        if len(temps) < self.config.stft_nperseg:
            return None

        # STFT
        f, t_rel, Zxx = calculate_stft(
            temps,
            fs=self.config.sampling_hz,
            nperseg=self.config.stft_nperseg,
            hop_size=self.config.stft_hop,
            nfft=self.config.stft_nfft,
        )
        t_abs = timestamps[0] + pd.to_timedelta(t_rel, unit="s")

        # total spectral energy per frame (linear) - optimized
        energy = np.sum(np.abs(Zxx) ** 2, axis=0) if Zxx.size else np.array([])

        # Print latest energy value and detect spikes
        if energy.size > 0:
            latest_energy = energy[-1]
            self.energy_history.append(latest_energy)
            latest_timestamp = t_abs[-1] if len(t_abs) > 0 else pd.Timestamp.now()

            # print(f"[ENERGY] last={latest_energy:.6g}  frames={len(energy)}")

            # Detect temperature spike based on last N frames
            if len(self.energy_history) >= self.baseline_frames:
                # Use numpy slicing for faster baseline calculation
                recent_history = np.array(self.energy_history)
                baseline = recent_history[-self.baseline_frames - 1 : -1]
                baseline_mean = baseline.mean()

                # Check if current energy is significantly above baseline
                if (
                    latest_energy >= self.spike_threshold
                    and latest_energy > baseline_mean * 1.5
                ):
                    current_temp = temps[-1]
                    timestamp_str = latest_timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[
                        :-3
                    ]
                    print(
                        f"⚠️  [SPIKE DETECTED @ {timestamp_str}] Energy={latest_energy:.2f} (baseline={baseline_mean:.2f}) | Temp={current_temp:.1f}°C"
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
# Sampling thread
# -------------------------
def sampling_thread(analyzer: RealtimeAnalyzer):
    print(
        f"[Sampler] Started - sampling at {CONFIG.sampling_hz} Hz (interval {CONFIG.sampling_interval_sec:.3f}s)"
    )
    while analyzer.running:
        try:
            temp = read_cpu_temp()
            analyzer.append_sample(pd.Timestamp.now(), temp)
        except Exception as e:
            print(f"[Sampler] Error reading temperature: {e}")
        time.sleep(CONFIG.sampling_interval_sec)
    print("[Sampler] Stopped")


# -------------------------
# Live plotting (frame-driven)
# -------------------------
class LivePlotter:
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
        self.fig.show()
        plt.pause(0.1)

    def run(self):
        print("[Plotter] Starting (frame-driven). Waiting for STFT warmup...")
        try:
            while self.analyzer.running:
                results = self.analyzer.analyze()
                if results is None:
                    self._show_waiting_message()
                    time.sleep(CONFIG.plot_refresh_poll_sec)
                    continue

                frame_count = len(results["times"])
                # Update only when there's at least one new STFT frame since last plot
                if frame_count > self.last_frame_count:
                    self.last_frame_count = frame_count
                    self._plot_all(results)
                else:
                    time.sleep(CONFIG.plot_refresh_poll_sec)
        except KeyboardInterrupt:
            print("\n[Plotter] Interrupted by user")
        finally:
            plt.ioff()
            plt.show()

    def _show_waiting_message(self):
        # Use latest available time or current time for window calculation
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
            self.ax_raw.set_title(f"Raw CPU temp (current: {temps[-1]:.1f}°C)")
            self.ax_raw.set_ylabel("°C")
            self.ax_raw.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
            self.ax_raw.grid(True)
        self.fig.canvas.draw_idle()

    def _plot_all(self, results):
        # Get the latest time from the data
        t_abs = results["times"]
        raw_timestamps = results["raw_timestamps"]

        # Use the most recent timestamp as the right edge
        if len(raw_timestamps) > 0:
            latest_time = raw_timestamps[-1]
        elif len(t_abs) > 0:
            latest_time = t_abs[-1]
        else:
            latest_time = pd.Timestamp.now()

        # Window extends backwards from latest time
        window_start = latest_time - pd.Timedelta(seconds=CONFIG.plot_window_seconds)

        self._plot_spectrogram(results, window_start, latest_time)
        self._plot_energy(
            results.get("times", pd.DatetimeIndex([])),
            results.get("energy", np.array([])),
            window_start,
            latest_time,
        )
        self._plot_raw_signal(
            results,
            results.get("times", pd.DatetimeIndex([])),
            window_start,
            latest_time,
        )

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _plot_spectrogram(self, results, window_start, window_end):
        self.ax_spec.clear()
        f = results["frequencies"]
        t_abs = results["times"]
        Zxx = results["stft"]

        if Zxx.size == 0 or len(t_abs) == 0:
            self.ax_spec.set_xlim(window_start, window_end)
            self.ax_spec.text(0.5, 0.5, "No STFT frames", ha="center", va="center")
            return

        # Apply window mask
        mask = t_abs >= window_start
        if not mask.any():
            t_window = t_abs
            Zxx_window = Zxx
        else:
            t_window = t_abs[mask]
            Zxx_window = Zxx[:, mask]

        # Frequency mask
        max_freq = CONFIG.max_display_freq or min(0.5 * CONFIG.sampling_hz, f.max())
        freq_mask = (f >= 0) & (f <= max_freq)
        f_disp = f[freq_mask]
        Zxx_disp = Zxx_window[freq_mask, :]

        if Zxx_disp.size == 0:
            self.ax_spec.set_xlim(window_start, window_end)
            self.ax_spec.text(
                0.5, 0.5, "No frequency content", ha="center", va="center"
            )
            return

        # Convert to dB - optimized
        power_db = 10.0 * np.log10(np.abs(Zxx_disp) + 1e-12)
        t_num = mdates.date2num(t_window.to_pydatetime())

        im = self.ax_spec.pcolormesh(
            t_num,
            f_disp,
            power_db,
            shading="gouraud",
            cmap="inferno",
            rasterized=True,
            antialiased=False,  # Disable antialiasing for speed
        )

        self.ax_spec.set_xlim(window_start, window_end)
        self.ax_spec.set_ylim(0, max_freq)
        self.ax_spec.set_ylabel("Frequency (Hz)")
        self.ax_spec.set_title(f"Spectrogram (last {CONFIG.plot_window_seconds}s)")
        self.ax_spec.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        self.ax_spec.grid(True, alpha=0.2, linestyle="-", linewidth=0.5)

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

        # Optimized plotting - use single call
        t_num = mdates.date2num(t_win.to_pydatetime())
        self.ax_energy.plot(t_num, energy_win, "-", linewidth=1.2, antialiased=True)
        self.ax_energy.set_ylabel("Total spectral energy")
        self.ax_energy.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        self.ax_energy.grid(True, alpha=0.2, linestyle="-", linewidth=0.5)

    def _plot_raw_signal(self, results, frame_times, window_start, window_end):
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

        # Optimized plotting - combine operations
        self.ax_raw.plot(
            ts_win, temps_win, "-", linewidth=2, color="#2E86AB", antialiased=True
        )
        self.ax_raw.fill_between(ts_win, temps_win, alpha=0.25, color="#2E86AB")
        self.ax_raw.scatter(
            [ts_win[-1]],
            [temps_win[-1]],
            color="#FF6B35",
            s=80,
            zorder=5,
            edgecolors="#C73E1D",
            linewidths=1.5,
        )

        self.ax_raw.set_ylabel("Temperature (°C)")
        self.ax_raw.set_xlabel("Time")
        self.ax_raw.set_title(f"Real-time CPU Temp (current: {temps_win[-1]:.1f}°C)")
        self.ax_raw.grid(True, alpha=0.2, linestyle="-", linewidth=0.5)
        self.ax_raw.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))


# -------------------------
# Main
# -------------------------
def main():
    print("=" * 60)
    print("CPU Temperature Spectrogram + Raw Spectral Energy")
    print("=" * 60)
    print(
        f"Sampling rate: {CONFIG.sampling_hz} Hz  STFT window: {CONFIG.stft_nperseg} samples"
    )
    print("=" * 60)

    try:
        t0 = read_cpu_temp()
        print(f"Initial temperature reading: {t0:.1f}°C")
    except Exception as e:
        print("Error reading initial temperature:", e)
        return

    analyzer = RealtimeAnalyzer()
    analyzer.running = True

    sampler = threading.Thread(target=sampling_thread, args=(analyzer,), daemon=True)
    sampler.start()

    plotter = LivePlotter(analyzer)
    try:
        plotter.run()
    finally:
        analyzer.running = False
        sampler.join(timeout=2.0)
        print("[Main] Shutdown complete")


if __name__ == "__main__":
    main()
