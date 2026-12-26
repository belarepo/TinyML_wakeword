from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.io import wavfile
from scipy.fft import dct, idct

from scripts.experiments.audio_processing.audio_framing import frame_audio
from scripts.experiments.audio_processing.audio_windowing import apply_window
from scripts.experiments.audio_processing.audio_fft import compute_fft
from scripts.experiments.audio_processing.audio_power import compute_power_spectrum

from scripts.experiments.audio_processing.audio_mel import (
    create_mel_filterbank,
    compute_mel_energies,
    NUM_MEL_FILTERS
)

from scripts.experiments.audio_processing.audio_log_mel import compute_log_mel


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"

NUM_MFCC = 13


# ==========================================
# Reference DCT implementation
# ==========================================

def compute_dct(log_mel):

    coefficients = dct(
        log_mel,
        type=2,
        axis=1,
        norm="ortho"
    )

    return coefficients.astype(np.float32)


# ==========================================
# Explicit DCT matrix
# ==========================================

def create_dct_matrix(
    num_mel=NUM_MEL_FILTERS,
    num_coefficients=NUM_MFCC
):

    n = np.arange(num_mel)

    k = np.arange(num_coefficients)[:, None]

    matrix = np.cos(
        np.pi / num_mel *
        k * (n + 0.5)
    )

    matrix[0] *= np.sqrt(1.0 / num_mel)

    matrix[1:] *= np.sqrt(2.0 / num_mel)

    return matrix.astype(np.float32)


# ==========================================
# Matrix-based MFCC computation
# ==========================================

def compute_mfcc_matrix(log_mel, dct_matrix):

    mfcc = log_mel @ dct_matrix.T

    return mfcc.astype(np.float32)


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

    mel_energies = compute_mel_energies(
        power,
        filterbank
    )

    # Log-Mel transformation
    log_mel = compute_log_mel(mel_energies)

    # ======================================
    # Reference DCT
    # ======================================

    full_dct = compute_dct(log_mel)

    # Retain first 13 coefficients
    mfcc = full_dct[:, :NUM_MFCC].copy()

    # ======================================
    # Matrix-based DCT
    # ======================================

    dct_matrix = create_dct_matrix()

    mfcc_matrix = compute_mfcc_matrix(
        log_mel,
        dct_matrix
    )

    # ======================================
    # Reconstruction experiment
    # ======================================

    truncated_dct = np.zeros_like(full_dct)

    truncated_dct[:, :NUM_MFCC] = mfcc

    reconstructed = idct(
        truncated_dct,
        type=2,
        axis=1,
        norm="ortho"
    )

    reconstruction_rmse = np.sqrt(
        np.mean((log_mel - reconstructed) ** 2)
    )

    # ======================================
    # Select highest-energy frame
    # ======================================

    energy = np.sum(frames ** 2, axis=1)

    selected_frame = np.argmax(energy)

    # ======================================
    # Numerical verification
    # ======================================

    max_difference = np.max(
        np.abs(mfcc - mfcc_matrix)
    )

    expected_c0 = (
        np.mean(log_mel, axis=1) *
        np.sqrt(NUM_MEL_FILTERS)
    )

    c0_verified = np.allclose(
        mfcc[:, 0],
        expected_c0,
        atol=1e-5,
        rtol=1e-5
    )

    # DCT matrix orthogonality
    identity = np.eye(
        NUM_MFCC,
        dtype=np.float32
    )

    orthogonality_verified = np.allclose(
        dct_matrix @ dct_matrix.T,
        identity,
        atol=1e-5
    )

    # ======================================
    # Print results
    # ======================================

    print("Audio file:", sample_file.name)

    print("Log-Mel shape:", log_mel.shape)

    print("Full DCT shape:", full_dct.shape)

    print("DCT matrix shape:", dct_matrix.shape)

    print("MFCC shape:", mfcc.shape)

    print("MFCC dtype:", mfcc.dtype)

    print("Number of retained coefficients:",
          NUM_MFCC)

    print("Selected frame:", selected_frame)

    print("Minimum MFCC:", np.min(mfcc))

    print("Maximum MFCC:", np.max(mfcc))

    print("Mean C0:", np.mean(mfcc[:, 0]))

    print("Expected mean C0:",
          np.mean(expected_c0))

    print("Selected frame MFCC:")
    print(mfcc[selected_frame])

    print("Maximum implementation difference:",
          max_difference)

    print("Matrix implementation verified:",
          np.allclose(
              mfcc,
              mfcc_matrix,
              atol=1e-5,
              rtol=1e-5
          ))

    print("C0 verified:", c0_verified)

    print("DCT orthogonality verified:",
          orthogonality_verified)

    print("Reconstruction RMSE:",
          reconstruction_rmse)

    print("Log-Mel memory:",
          log_mel.nbytes, "bytes")

    print("DCT matrix memory:",
          dct_matrix.nbytes, "bytes")

    print("MFCC memory:",
          mfcc.nbytes, "bytes")

    print("All values finite:",
          np.all(np.isfinite(mfcc)))

    # ======================================
    # Visualization
    # ======================================

    fig, axes = plt.subplots(
        5, 1,
        figsize=(13, 16),
        layout="constrained"
    )

    # 1. Original Log-Mel spectrum
    axes[0].plot(
        log_mel[selected_frame],
        marker="o",
        markersize=3
    )

    axes[0].set_title("Original Log-Mel Spectrum")
    axes[0].set_xlabel("Mel filter index")
    axes[0].set_ylabel("Log energy")

    # 2. Complete DCT coefficients
    axes[1].bar(
        np.arange(NUM_MEL_FILTERS),
        full_dct[selected_frame],
        color=[
            "tab:green" if i < NUM_MFCC
            else "tab:gray"
            for i in range(NUM_MEL_FILTERS)
        ]
    )

    axes[1].axvline(
        NUM_MFCC - 0.5,
        color="red",
        linestyle="--",
        label="Coefficient cutoff"
    )

    axes[1].set_title("Complete DCT Coefficients")
    axes[1].set_xlabel("Coefficient index")
    axes[1].set_ylabel("Coefficient value")
    axes[1].legend()

    # 3. Retained MFCC coefficients
    axes[2].bar(
        np.arange(NUM_MFCC),
        mfcc[selected_frame]
    )

    axes[2].set_title("Retained MFCC Coefficients")
    axes[2].set_xlabel("MFCC index")
    axes[2].set_ylabel("Coefficient value")
    axes[2].set_xticks(np.arange(NUM_MFCC))

    # 4. Original vs reconstructed Log-Mel
    axes[3].plot(
        log_mel[selected_frame],
        label="Original",
        marker="o",
        markersize=3
    )

    axes[3].plot(
        reconstructed[selected_frame],
        linestyle="--",
        label="Reconstructed from 13 MFCCs"
    )

    axes[3].set_title("DCT Reconstruction")
    axes[3].set_xlabel("Mel filter index")
    axes[3].set_ylabel("Log energy")
    axes[3].legend()

    # 5. Complete MFCC feature matrix
    vmax = np.max(np.abs(mfcc))

    image = axes[4].imshow(
        mfcc.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax
    )

    axes[4].set_title("MFCC Feature Matrix")
    axes[4].set_xlabel("Frame index")
    axes[4].set_ylabel("MFCC index")
    axes[4].set_yticks(np.arange(NUM_MFCC))

    fig.colorbar(
        image,
        ax=axes[4],
        label="Coefficient value"
    )

    for ax in axes[:4]:
        ax.grid(alpha=0.3)

    plt.show()


if __name__ == "__main__":
    main()