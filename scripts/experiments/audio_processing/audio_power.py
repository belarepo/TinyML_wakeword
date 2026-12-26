from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from scripts.experiments.audio_processing.audio_framing import (
    frame_audio,
    SAMPLE_RATE,
    FRAME_LENGTH
)

from scripts.experiments.audio_processing.audio_windowing import apply_window

from scripts.experiments.audio_processing.audio_fft import (
    compute_fft,
    FFT_SIZE
)


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"


# ==========================================
# Power spectrum
# ==========================================

def compute_power_spectrum(spectrum):

    power = (
        spectrum.real ** 2
        + spectrum.imag ** 2
    ) / FFT_SIZE

    return power.astype(np.float32)


# ==========================================
# Main experiment
# ==========================================

def main():

    sample_file = sorted(
        (DATASET / "train" / "yes").glob("*.wav")
    )[0]

    sample_rate, audio = wavfile.read(sample_file)

    # Normalize PCM16 audio
    audio = audio.astype(np.float32) / 32768.0

    # Framing
    frames = frame_audio(audio)

    # Windowing
    windowed_frames, window = apply_window(frames)

    # FFT
    spectrum = compute_fft(windowed_frames)

    # Magnitude spectrum
    magnitude = np.abs(spectrum)

    # Power spectrum
    power = compute_power_spectrum(spectrum)

    # Frequency axis
    frequencies = np.fft.rfftfreq(
        FFT_SIZE,
        d=1 / SAMPLE_RATE
    )

    # Select highest-energy frame
    energy = np.sum(frames ** 2, axis=1)

    selected_frame = np.argmax(energy)

    selected_magnitude = magnitude[selected_frame]

    selected_power = power[selected_frame]

    # Find strongest non-DC frequency
    peak_bin = np.argmax(selected_power[1:]) + 1

    peak_frequency = frequencies[peak_bin]

    # Print information
    print("Audio file:", sample_file.name)
    print("FFT shape:", spectrum.shape)
    print("FFT data type:", spectrum.dtype)
    print("Power spectrum shape:", power.shape)
    print("Power spectrum data type:", power.dtype)
    print("Selected frame:", selected_frame)

    print("Minimum power:", np.min(power))
    print("Maximum power:", np.max(power))

    print("Strongest frequency bin:", peak_bin)
    print("Strongest frequency:", peak_frequency, "Hz")

    print("Peak magnitude:", selected_magnitude[peak_bin])
    print("Peak power:", selected_power[peak_bin])

    print("FFT memory:", spectrum.nbytes, "bytes")
    print("Power spectrum memory:", power.nbytes, "bytes")

    print("All values nonnegative:", np.all(power >= 0))
    print("All values finite:", np.all(np.isfinite(power)))

    # Visualization
    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10)
    )

    # Magnitude spectrum
    axes[0].plot(
        frequencies,
        selected_magnitude
    )

    axes[0].set_title("Magnitude Spectrum")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude")
    axes[0].set_xlim(0, 8000)

    # Power spectrum
    axes[1].plot(
        frequencies,
        selected_power
    )

    axes[1].set_title("Power Spectrum")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Power")
    axes[1].set_xlim(0, 8000)

    # Zoomed power spectrum
    axes[2].plot(
        frequencies,
        selected_power,
        marker=".",
        markersize=4
    )

    axes[2].axvline(
        peak_frequency,
        color="red",
        linestyle="--",
        label=f"Peak: {peak_frequency:.2f} Hz"
    )

    axes[2].set_title("Zoomed Power Spectrum")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Power")
    axes[2].set_xlim(0, 4500)
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()