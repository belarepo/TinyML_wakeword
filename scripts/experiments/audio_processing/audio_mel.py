from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from scripts.experiments.audio_processing.audio_framing import (
    frame_audio,
    SAMPLE_RATE
)

from scripts.experiments.audio_processing.audio_windowing import apply_window

from scripts.experiments.audio_processing.audio_fft import (
    compute_fft,
    FFT_SIZE
)

from scripts.experiments.audio_processing.audio_power import compute_power_spectrum


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"

NUM_MEL_FILTERS = 40

FMIN = 0
FMAX = SAMPLE_RATE / 2


# ==========================================
# Mel scale conversions
# ==========================================

def hz_to_mel(frequency):

    return 2595.0 * np.log10(
        1.0 + frequency / 700.0
    )


def mel_to_hz(mel):

    return 700.0 * (
        10.0 ** (mel / 2595.0) - 1.0
    )


# ==========================================
# Mel filter bank generation
# ==========================================

def create_mel_filterbank():

    mel_min = hz_to_mel(FMIN)
    mel_max = hz_to_mel(FMAX)

    # 40 filters require 42 boundary points
    mel_points = np.linspace(
        mel_min,
        mel_max,
        NUM_MEL_FILTERS + 2
    )

    hz_points = mel_to_hz(mel_points)

    frequencies = np.fft.rfftfreq(
        FFT_SIZE,
        d=1 / SAMPLE_RATE
    )

    filterbank = np.zeros(
        (NUM_MEL_FILTERS, len(frequencies)),
        dtype=np.float32
    )

    for m in range(NUM_MEL_FILTERS):

        left = hz_points[m]
        center = hz_points[m + 1]
        right = hz_points[m + 2]

        rising = (
            frequencies - left
        ) / (center - left)

        falling = (
            right - frequencies
        ) / (right - center)

        filterbank[m] = np.maximum(
            0.0,
            np.minimum(rising, falling)
        )

    return filterbank, hz_points


# ==========================================
# Apply Mel filter bank
# ==========================================

def compute_mel_energies(power, filterbank):

    mel_energies = power @ filterbank.T

    return mel_energies.astype(np.float32)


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

    # Create Mel filter bank
    filterbank, hz_points = create_mel_filterbank()

    # Compute Mel energies
    mel_energies = compute_mel_energies(
        power,
        filterbank
    )

    # Select highest-energy frame
    energy = np.sum(frames ** 2, axis=1)

    selected_frame = np.argmax(energy)

    selected_power = power[selected_frame]

    selected_mel = mel_energies[selected_frame]

    # Frequency axes
    frequencies = np.fft.rfftfreq(
        FFT_SIZE,
        d=1 / SAMPLE_RATE
    )

    center_frequencies = hz_points[1:-1]

    # Find strongest Mel band
    peak_band = np.argmax(selected_mel)

    # Print information
    print("Audio file:", sample_file.name)
    print("Power spectrum shape:", power.shape)
    print("Number of Mel filters:", NUM_MEL_FILTERS)
    print("Filter bank shape:", filterbank.shape)
    print("Mel energies shape:", mel_energies.shape)
    print("Mel energies dtype:", mel_energies.dtype)

    print("Minimum frequency:", FMIN, "Hz")
    print("Maximum frequency:", FMAX, "Hz")

    print("First filter center:",
          center_frequencies[0], "Hz")

    print("Last filter center:",
          center_frequencies[-1], "Hz")

    print("Selected frame:", selected_frame)

    print("Strongest Mel band:", peak_band)

    print("Strongest band center:",
          center_frequencies[peak_band], "Hz")

    print("Minimum Mel energy:", np.min(mel_energies))
    print("Maximum Mel energy:", np.max(mel_energies))

    print("Power spectrum memory:", power.nbytes, "bytes")

    print("Filter bank memory:",
          filterbank.nbytes, "bytes")

    print("Mel energies memory:",
          mel_energies.nbytes, "bytes")

    print("All filters nonempty:",
          np.all(np.sum(filterbank, axis=1) > 0))

    print("All values nonnegative:",
          np.all(mel_energies >= 0))

    print("All values finite:",
          np.all(np.isfinite(mel_energies)))

    # ======================================
    # Visualization
    # ======================================

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 12)
    )

    # Mel filter bank
    for m in range(NUM_MEL_FILTERS):

        axes[0].plot(
            frequencies,
            filterbank[m]
        )

    axes[0].set_title("Mel Filter Bank")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Weight")
    axes[0].set_xlim(FMIN, FMAX)

    # Power spectrum
    axes[1].plot(
        frequencies,
        selected_power
    )

    axes[1].set_title("Original Power Spectrum")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Power")
    axes[1].set_xlim(FMIN, FMAX)

    # Mel energies of selected frame
    axes[2].bar(
        np.arange(NUM_MEL_FILTERS),
        selected_mel
    )

    axes[2].set_title("Mel-Band Energies")
    axes[2].set_xlabel("Mel filter index")
    axes[2].set_ylabel("Energy")

    # Mel spectrogram of complete recording
    image = axes[3].imshow(
        mel_energies.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma"
    )

    axes[3].set_title("Mel Spectrogram")
    axes[3].set_xlabel("Frame index")
    axes[3].set_ylabel("Mel filter index")

    fig.colorbar(
        image,
        ax=axes[3],
        label="Energy"
    )

    for ax in axes[:3]:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()