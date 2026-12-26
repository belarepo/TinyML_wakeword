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


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"

FFT_SIZE = 512


# ==========================================
# Fast Fourier Transform
# ==========================================

def compute_fft(frames):

    spectrum = np.fft.rfft(
        frames,
        n=FFT_SIZE,
        axis=1
    )

    return spectrum


# ==========================================
# Main experiment
# ==========================================

def main():

    sample_file = sorted(
        (DATASET / "train" / "yes").glob("*.wav")
    )[0]

    sample_rate, audio = wavfile.read(sample_file)

    # Convert PCM16 to normalized float
    audio = audio.astype(np.float32) / 32768.0

    # Framing
    frames = frame_audio(audio)

    # Windowing
    windowed_frames, window = apply_window(frames)

    # FFT
    spectrum = compute_fft(windowed_frames)

    # Calculate magnitude
    magnitude = np.abs(spectrum)

    # Calculate frequency axis
    frequencies = np.fft.rfftfreq(
        FFT_SIZE,
        d=1 / SAMPLE_RATE
    )

    # Select highest-energy frame
    energy = np.sum(frames ** 2, axis=1)

    selected_frame = np.argmax(energy)

    selected_spectrum = magnitude[selected_frame]

    # Find strongest non-DC frequency bin
    peak_bin = np.argmax(selected_spectrum[1:]) + 1

    peak_frequency = frequencies[peak_bin]

    # Print information
    print("Audio file:", sample_file.name)
    print("Sample rate:", sample_rate)
    print("Windowed frames shape:", windowed_frames.shape)
    print("FFT size:", FFT_SIZE)
    print("FFT shape:", spectrum.shape)
    print("FFT data type:", spectrum.dtype)
    print("Magnitude shape:", magnitude.shape)
    print("Frequency bins:", len(frequencies))
    print("Frequency spacing:", frequencies[1], "Hz")
    print("Maximum frequency:", frequencies[-1], "Hz")
    print("Selected frame:", selected_frame)
    print("Strongest frequency bin:", peak_bin)
    print("Strongest frequency:", peak_frequency, "Hz")

    # Time axis
    time = np.arange(FRAME_LENGTH) / SAMPLE_RATE * 1000

    # Visualization
    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10)
    )

    # Windowed signal
    axes[0].plot(
        time,
        windowed_frames[selected_frame]
    )

    axes[0].set_title("Windowed Audio Frame")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Amplitude")

    # FFT magnitude
    axes[1].plot(
        frequencies,
        selected_spectrum
    )

    axes[1].set_title("FFT Magnitude Spectrum")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude")
    axes[1].set_xlim(0, 8000)

    # Low-frequency spectrum
    axes[2].plot(
        frequencies,
        selected_spectrum,
        marker=".",
        markersize=4
    )

    axes[2].axvline(
        peak_frequency,
        color="red",
        linestyle="--",
        label=f"Strongest: {peak_frequency:.2f} Hz"
    )

    axes[2].set_title("Zoomed Frequency Spectrum")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Magnitude")
    axes[2].set_xlim(0, 4500)
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()