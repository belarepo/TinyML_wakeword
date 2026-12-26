import numpy as np

from scripts.project_paths import ROOT


OUTPUT_DIR = ROOT / "firmware" / "tests" / "test_fft"
OUTPUT_PATH = OUTPUT_DIR / "fft_test_data.h"

FFT_SIZE = 512
FRAME_LENGTH = 480
SAMPLE_RATE = 16000


def export_array(name, values):

    values = np.asarray(values, dtype=np.float32)

    lines = [
        f"static const float {name}[{len(values)}] = {{"
    ]

    for i in range(0, len(values), 6):

        chunk = values[i:i + 6]

        lines.append(
            "    "
            + ", ".join(f"{float(v):.9e}f" for v in chunk)
            + ","
        )

    lines.append("};")
    lines.append("")

    return lines


def main():

    rng = np.random.default_rng(42)

    t = np.arange(FRAME_LENGTH) / SAMPLE_RATE

    signals = {
        "silence": np.zeros(FRAME_LENGTH),
        "impulse": np.eye(1, FRAME_LENGTH, 240)[0],
        "sine": 0.8 * np.sin(2 * np.pi * 1000 * t),
        "mixed": (
            0.5 * np.sin(2 * np.pi * 1000 * t)
            + 0.3 * np.sin(2 * np.pi * 3125 * t)
        ),
        "noise": rng.uniform(-1, 1, FRAME_LENGTH),
    }

    lines = ["#pragma once", ""]

    for name, signal in signals.items():

        frame = (
            signal * np.hanning(FRAME_LENGTH)
        ).astype(np.float32)

        spectrum = np.fft.rfft(frame, n=FFT_SIZE)

        power = (
            np.abs(spectrum) ** 2 / FFT_SIZE
        ).astype(np.float32)

        lines.extend(
            export_array(f"{name}_frame", frame)
        )

        lines.extend(
            export_array(f"{name}_real", spectrum.real)
        )

        lines.extend(
            export_array(f"{name}_imag", spectrum.imag)
        )

        lines.extend(
            export_array(f"{name}_power", power)
        )

        peak = int(np.argmax(power))

        print(
            f"{name:<10} "
            f"Peak bin: {peak:3d} "
            f"Frequency: {peak * SAMPLE_RATE / FFT_SIZE:.2f} Hz"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()