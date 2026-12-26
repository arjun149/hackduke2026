#!/usr/bin/env python3
"""Inspect HackDuke glove accelerometer windows in time and frequency."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


AXES = ("ax", "ay", "az")
DEFAULT_FS = 50.0
DEFAULT_WINDOW_SIZE = 128
DEFAULT_TREMOR_BAND = (3.0, 8.0)
ANALYSIS_BAND = (0.5, 15.0)


def load_samples(path: Path) -> np.ndarray:
    """Load CSV or newline-delimited firmware JSON records."""
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    rows.append([float(record[axis]) for axis in AXES])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid accelerometer JSON at line {line_number}: {exc}") from exc
        samples = np.asarray(rows, dtype=float)
    else:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError("CSV needs a header row with ax, ay, az columns")
            fields = {name.strip().lower(): name for name in reader.fieldnames}
            missing = [axis for axis in AXES if axis not in fields]
            if missing:
                raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
            rows = []
            for line_number, row in enumerate(reader, 2):
                try:
                    rows.append([float(row[fields[axis]]) for axis in AXES])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid accelerometer value on CSV line {line_number}") from exc
        samples = np.asarray(rows, dtype=float)

    if samples.ndim != 2 or samples.shape[1:] != (3,) or len(samples) < 8:
        raise ValueError("Input needs at least 8 complete ax, ay, az samples")
    if not np.isfinite(samples).all():
        raise ValueError("Input contains a non-finite accelerometer value")
    return samples


def demo_samples(fs: float, count: int, kind: str) -> np.ndarray:
    """Generate an illustrative steady or rhythmic three-axis signal."""
    # Let the same IIR filter used for recorded streams settle before the
    # displayed window, so a startup transient is not mistaken for motion.
    warmup = int(round(5.0 * fs))
    t = np.arange(warmup + count) / fs
    if kind == "steady":
        return np.column_stack((
            0.06 * np.sin(2 * np.pi * 0.8 * t),
            0.05 * np.sin(2 * np.pi * 1.2 * t + 0.4),
            9.81 + 0.04 * np.sin(2 * np.pi * 0.6 * t),
        ))
    return np.column_stack((
        0.12 * np.sin(2 * np.pi * 4.5 * t),
        0.08 * np.sin(2 * np.pi * 5.5 * t + 0.4),
        9.81 + 0.05 * np.sin(2 * np.pi * 1.0 * t),
    ))


def remove_gravity(samples: np.ndarray, alpha: float = 0.98) -> np.ndarray:
    """Match dashboard.html's streaming IIR gravity estimate."""
    gravity = np.zeros(3, dtype=float)
    filtered = np.empty_like(samples, dtype=float)
    for i, sample in enumerate(samples):
        gravity = alpha * gravity + (1.0 - alpha) * sample
        filtered[i] = sample - gravity
    return filtered


def spectrum(window: np.ndarray, fs: float):
    """Match dashboard/model: Hann window, power-of-two padding, real FFT."""
    nfft = 1 << (len(window) - 1).bit_length()
    hann = np.hanning(len(window))
    weighted = window * hann[:, None]
    transformed = np.fft.rfft(weighted, n=nfft, axis=0)
    power = transformed.real**2 + transformed.imag**2
    frequencies = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return frequencies, power


def load_model_settings(model_path: Path | None):
    settings = {
        "sample_rate": DEFAULT_FS,
        "window_size": DEFAULT_WINDOW_SIZE,
        "tremor_lo": DEFAULT_TREMOR_BAND[0],
        "tremor_hi": DEFAULT_TREMOR_BAND[1],
    }
    if model_path is not None:
        try:
            model = json.loads(model_path.read_text(encoding="utf-8"))
            settings.update({key: model[key] for key in settings if key in model})
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read model settings from {model_path}: {exc}") from exc
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot glove accelerometer samples and their FFT (CSV/JSONL or synthetic demo)."
    )
    parser.add_argument("input", nargs="?", type=Path,
                        help="CSV with ax,ay,az columns or JSONL firmware records")
    parser.add_argument("--demo", choices=("steady", "tremor"), default="tremor",
                        help="synthetic signal to show when input is omitted (default: tremor)")
    parser.add_argument("--model", type=Path, default=Path("tremor_model2.json"),
                        help="JSON model file supplying sample rate, window, and band")
    parser.add_argument("--fs", type=float, help="override model sample rate in Hz")
    parser.add_argument("--window", type=int, help="override model window size in samples")
    parser.add_argument("--save", type=Path, help="save the plot image to this path")
    args = parser.parse_args()

    settings = load_model_settings(args.model if args.model.exists() else None)
    fs = args.fs if args.fs is not None else float(settings["sample_rate"])
    count = args.window if args.window is not None else int(settings["window_size"])
    tremor_lo = float(settings["tremor_lo"])
    tremor_hi = float(settings["tremor_hi"])
    if fs <= 0 or count < 8 or not (0 <= tremor_lo < tremor_hi <= fs / 2):
        parser.error("sample rate/window/model frequency band are not valid together")

    if args.input is None:
        raw = demo_samples(fs, count, args.demo)
        label = f"Synthetic {args.demo} demo"
    else:
        raw = load_samples(args.input)
        label = str(args.input)
        if len(raw) < count:
            parser.error(f"input has {len(raw)} samples but the selected window needs {count}; "
                         "pass a smaller --window or provide a longer recording")

    # Process all available samples to preserve the streaming gravity filter state,
    # then analyze the newest window just like dashboard.html's ring buffer.
    filtered = remove_gravity(raw)
    raw_window = raw[-count:]
    window = filtered[-count:]
    time = np.arange(count) / fs
    frequencies, power = spectrum(window, fs)
    amplitude = np.sqrt(power) * (2.0 / np.hanning(count).sum())
    amplitude[0, :] *= 0.5
    if count % 2 == 0:
        amplitude[-1, :] *= 0.5

    print(f"{label}")
    print(f"Samples analyzed: {count} | rate: {fs:g} Hz | span: {count / fs:.3f} s")
    print(f"FFT bins: {len(frequencies)} | spacing: {fs / (1 << (count - 1).bit_length()):.3f} Hz")
    print(f"Tremor analysis band: {tremor_lo:g}-{tremor_hi:g} Hz")
    print("Axis  AC RMS  dominant Hz (0.5-15)  tremor-band power  band/total power")
    analysis = (frequencies >= ANALYSIS_BAND[0]) & (frequencies <= min(ANALYSIS_BAND[1], fs / 2))
    in_tremor = (frequencies >= tremor_lo) & (frequencies <= tremor_hi)
    for axis, name in enumerate(AXES):
        bins = np.flatnonzero(analysis)
        dominant = bins[np.argmax(power[bins, axis])]
        total_power = float(power[analysis, axis].sum())
        tremor_power = float(power[in_tremor, axis].sum())
        ratio = tremor_power / total_power if total_power > 0 else 0.0
        rms = float(np.sqrt(np.mean(window[:, axis] ** 2)))
        print(f"{name:>3}  {rms:>6.4f}  {frequencies[dominant]:>19.3f}  "
              f"{tremor_power:>17.6g}  {ratio:>15.3f}")

    colors = ("tab:blue", "tab:orange", "tab:green")
    fig, panels = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    for axis, name in enumerate(AXES):
        panels[0].plot(time, raw_window[:, axis], label=name, color=colors[axis])
        panels[1].plot(frequencies, amplitude[:, axis], label=name, color=colors[axis])
    panels[0].set(title="Accelerometer window", xlabel="Time (s)", ylabel="Acceleration (m/s²)")
    panels[1].axvspan(tremor_lo, tremor_hi, color="tab:red", alpha=0.10,
                      label=f"configured band {tremor_lo:g}-{tremor_hi:g} Hz")
    panels[1].set(title="One-sided FFT amplitude (gravity removed, Hann window)",
                  xlabel="Frequency (Hz)", ylabel="Amplitude (m/s²)", xlim=(0, fs / 2))
    for panel in panels:
        panel.grid(True, alpha=0.3)
        panel.legend()
    fig.suptitle("HackDuke accelerometer FFT — descriptive signal view")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=160)
        print(f"Plot saved to {args.save}")
    plt.show()


if __name__ == "__main__":
    main()
