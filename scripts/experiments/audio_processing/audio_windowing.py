from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from scripts.experiments.audio_processing.audio_framing import (
    frame_audio,
    FRAME_LENGTH,
    FRAME_STEP,
    SAMPLE_RATE
)


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"


# ==========================================
# Windowing
# ==========================================

def apply_window(frames):

    window = np.hanning(
        FRAME_LENGTH
    ).astype(np.float32)

    windowed_frames = frames * window

    return windowed_frames, window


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

    # Audio framing
    frames = frame_audio(audio)

    # Apply Hann window
    windowed_frames, window = apply_window(frames)

    # Select the highest-energy original frame
    energy = np.sum(frames ** 2, axis=1)

    selected_frame = np.argmax(energy)

    original = frames[selected_frame]

    windowed = windowed_frames[selected_frame]

    # Print information
    print("Audio file:", sample_file.name)
    print("Original frames shape:", frames.shape)
    print("Window shape:", window.shape)
    print("Windowed frames shape:", windowed_frames.shape)
    print("Selected frame:", selected_frame)

    print("Window minimum:", np.min(window))
    print("Window maximum:", np.max(window))

    print("First window coefficient:", window[0])
    print("Last window coefficient:", window[-1])

    print("Original frame energy:", np.sum(original ** 2))
    print("Windowed frame energy:", np.sum(windowed ** 2))

    # Time axis in milliseconds
    time = np.arange(FRAME_LENGTH) / SAMPLE_RATE * 1000

    # Visualization
    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9),
        sharex=True
    )

    axes[0].plot(time, original)
    axes[0].set_title("Original Audio Frame")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(time, window)
    axes[1].set_title("Hann Window")
    axes[1].set_ylabel("Coefficient")

    axes[2].plot(time, windowed)
    axes[2].set_title("Windowed Audio Frame")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_xlabel("Time (milliseconds)")

    # Use identical amplitude scales
    amplitude = max(np.max(np.abs(original)), 1e-6)

    axes[0].set_ylim(-amplitude, amplitude)
    axes[2].set_ylim(-amplitude, amplitude)

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()