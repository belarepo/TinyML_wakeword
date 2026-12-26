from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"

SAMPLE_RATE = 16000

FRAME_DURATION_MS = 30
FRAME_STRIDE_MS = 20

FRAME_LENGTH = int(
    SAMPLE_RATE * FRAME_DURATION_MS / 1000
)

FRAME_STEP = int(
    SAMPLE_RATE * FRAME_STRIDE_MS / 1000
)


# ==========================================
# Audio framing
# ==========================================

def frame_audio(audio):

    num_frames = (
        (len(audio) - FRAME_LENGTH) // FRAME_STEP
    ) + 1

    frames = np.zeros(
        (num_frames, FRAME_LENGTH),
        dtype=np.float32
    )

    for i in range(num_frames):

        start = i * FRAME_STEP
        end = start + FRAME_LENGTH

        frames[i] = audio[start:end]

    return frames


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

    frames = frame_audio(audio)

    print("Audio file:", sample_file.name)
    print("Sample rate:", sample_rate)
    print("Audio shape:", audio.shape)
    print("Frame length:", FRAME_LENGTH)
    print("Frame step:", FRAME_STEP)
    print("Number of frames:", len(frames))
    print("Frames shape:", frames.shape)

    # Find the frame with maximum energy
    energy = np.sum(frames ** 2, axis=1)

    selected_frame = np.argmax(energy)

    start = selected_frame * FRAME_STEP
    end = start + FRAME_LENGTH

    print("Selected frame:", selected_frame)

    # Time axes
    audio_time = np.arange(len(audio)) / sample_rate

    frame_time = (
        np.arange(FRAME_LENGTH) / sample_rate
    ) * 1000

    # Visualization
    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 7)
    )

    axes[0].plot(
        audio_time,
        audio,
        linewidth=0.8
    )

    axes[0].axvspan(
        start / sample_rate,
        end / sample_rate,
        alpha=0.3,
        label="Selected frame"
    )

    axes[0].set_title("Original Audio: Yes")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        frame_time,
        frames[selected_frame],
        linewidth=1
    )

    axes[1].set_title("Selected Audio Frame")
    axes[1].set_xlabel("Time (milliseconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()