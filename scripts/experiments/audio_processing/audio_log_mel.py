from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from scripts.experiments.audio_processing.audio_framing import (
    frame_audio,
    SAMPLE_RATE
)

from scripts.experiments.audio_processing.audio_windowing import apply_window

from scripts.experiments.audio_processing.audio_fft import compute_fft

from scripts.experiments.audio_processing.audio_power import compute_power_spectrum

from scripts.experiments.audio_processing.audio_mel import (
    create_mel_filterbank,
    compute_mel_energies,
    NUM_MEL_FILTERS
)


# ==========================================
# Configuration
# ==========================================

from scripts.project_paths import ROOT

DATASET = ROOT / "dataset" / "processed"

EPSILON = 1e-10


# ==========================================
# Log-Mel transformation
# ==========================================

def compute_log_mel(mel_energies):

    safe_energies = np.maximum(
        mel_energies,
        EPSILON
    )

    log_mel = np.log(safe_energies)

    return log_mel.astype(np.float32)


# ==========================================
# Main experiment
# ==========================================

def main():

    sample_file = sorted(
        (DATASET / "train" / "yes").glob("*.wav")
    )[0]

    sample_rate, audio = wavfile.read(sample_file)

    # Normalize PCM16
    audio = audio.astype(np.float32) / 32768.0

    # Framing
    frames = frame_audio(audio)

    # Windowing
    windowed_frames, window = apply_window(frames)

    # FFT
    spectrum = compute_fft(windowed_frames)

    # Power spectrum
    power = compute_power_spectrum(spectrum)

    # Mel filter bank
    filterbank, hz_points = create_mel_filterbank()

    # Mel energies
    mel_energies = compute_mel_energies(
        power,
        filterbank
    )

    # Log-Mel transformation
    log_mel = compute_log_mel(mel_energies)

    # Select highest-energy frame
    energy = np.sum(frames ** 2, axis=1)

    selected_frame = np.argmax(energy)

    selected_mel = mel_energies[selected_frame]

    selected_log_mel = log_mel[selected_frame]

    # ======================================
    # Print information
    # ======================================

    print("Audio file:", sample_file.name)

    print("Mel energies shape:",
          mel_energies.shape)

    print("Log-Mel shape:",
          log_mel.shape)

    print("Log-Mel dtype:",
          log_mel.dtype)

    print("Epsilon:", EPSILON)

    print("Selected frame:", selected_frame)

    print("Minimum Mel energy:",
          np.min(mel_energies))

    print("Maximum Mel energy:",
          np.max(mel_energies))

    print("Minimum Log-Mel value:",
          np.min(log_mel))

    print("Maximum Log-Mel value:",
          np.max(log_mel))

    print("Mean Log-Mel value:",
          np.mean(log_mel))

    print("Log-Mel standard deviation:",
          np.std(log_mel))

    print("Strongest Mel band:",
          np.argmax(selected_mel))

    print("Strongest Log-Mel band:",
          np.argmax(selected_log_mel))

    print("Clamped values:",
          np.sum(mel_energies < EPSILON))

    print("Log-Mel memory:",
          log_mel.nbytes, "bytes")

    print("All values finite:",
          np.all(np.isfinite(log_mel)))

    # Verify logarithmic transformation
    reconstructed = np.exp(log_mel)

    expected = np.maximum(
        mel_energies,
        EPSILON
    )

    print("Log transformation verified:",
          np.allclose(
              reconstructed,
              expected,
              rtol=1e-5,
              atol=0
          ))

    # ======================================
    # Visualization
    # ======================================

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 12)
    )

    bands = np.arange(NUM_MEL_FILTERS)

    # Linear Mel energies
    axes[0].bar(
        bands,
        selected_mel
    )

    axes[0].set_title(
        "Linear Mel Energies - Selected Frame"
    )

    axes[0].set_xlabel("Mel filter index")
    axes[0].set_ylabel("Energy")

    # Log-Mel energies
    axes[1].plot(
        bands,
        selected_log_mel,
        marker="o",
        markersize=3
    )

    axes[1].set_title(
        "Log-Mel Energies - Selected Frame"
    )

    axes[1].set_xlabel("Mel filter index")
    axes[1].set_ylabel("Log energy")

    # Linear Mel spectrogram
    image1 = axes[2].imshow(
        mel_energies.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma"
    )

    axes[2].set_title("Linear Mel Spectrogram")
    axes[2].set_xlabel("Frame index")
    axes[2].set_ylabel("Mel filter index")

    fig.colorbar(
        image1,
        ax=axes[2],
        label="Energy"
    )

    # Log-Mel spectrogram
    image2 = axes[3].imshow(
        log_mel.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma"
    )

    axes[3].set_title("Log-Mel Spectrogram")
    axes[3].set_xlabel("Frame index")
    axes[3].set_ylabel("Mel filter index")

    fig.colorbar(
        image2,
        ax=axes[3],
        label="Log energy"
    )

    for ax in axes[:2]:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()