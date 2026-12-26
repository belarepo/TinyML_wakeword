from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from scipy.io import wavfile

from scripts.experiments.audio_processing.audio_framing import frame_audio
from scripts.experiments.audio_processing.audio_windowing import apply_window
from scripts.experiments.audio_processing.audio_fft import compute_fft
from scripts.experiments.audio_processing.audio_power import compute_power_spectrum

from scripts.experiments.audio_processing.audio_mel import (
    create_mel_filterbank,
    compute_mel_energies
)

from scripts.experiments.audio_processing.audio_log_mel import compute_log_mel
from scripts.experiments.audio_processing.audio_dct import compute_dct

from scripts.features.mfcc_extractor import (
    MFCCExtractor,
    SAMPLE_RATE,
    NUM_SAMPLES,
    NUM_MFCC
)


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"

BENCHMARK_RUNS = 100


# ==========================================
# Previous reference implementation
# ==========================================

def reference_mfcc(audio):

    audio = audio.astype(
        np.float32
    ) / 32768.0

    frames = frame_audio(audio)

    windowed_frames, _ = apply_window(
        frames
    )

    spectrum = compute_fft(
        windowed_frames
    )

    power = compute_power_spectrum(
        spectrum
    )

    filterbank, _ = create_mel_filterbank()

    mel = compute_mel_energies(
        power,
        filterbank
    )

    log_mel = compute_log_mel(mel)

    coefficients = compute_dct(log_mel)

    return coefficients[:, :NUM_MFCC]


# ==========================================
# Benchmark
# ==========================================

def benchmark(function, runs):

    # Warm-up
    for _ in range(5):

        function()

    times = []

    for _ in range(runs):

        start = perf_counter()

        function()

        end = perf_counter()

        times.append(
            (end - start) * 1000
        )

    return np.array(times)


# ==========================================
# Main experiment
# ==========================================

def main():

    sample_file = sorted(
        (DATASET / "train" / "yes").glob("*.wav")
    )[0]

    sample_rate, audio = wavfile.read(
        sample_file
    )

    # ======================================
    # Initialize extractor
    # ======================================

    start = perf_counter()

    extractor = MFCCExtractor()

    initialization_time = (
        perf_counter() - start
    ) * 1000

    # ======================================
    # Compare implementations
    # ======================================

    reference = reference_mfcc(audio)

    features = extractor.extract(
        audio,
        sample_rate
    )

    difference = np.abs(
        reference - features
    )

    # ======================================
    # Test WAV file interface
    # ======================================

    file_features = extractor.extract_file(
        sample_file
    )

    # ======================================
    # Test silent audio
    # ======================================

    silence = np.zeros(
        NUM_SAMPLES,
        dtype=np.int16
    )

    silence_features = extractor.extract(
        silence
    )

    # ======================================
    # Test sinusoidal audio
    # ======================================

    time = np.arange(
        NUM_SAMPLES
    ) / SAMPLE_RATE

    sine_wave = (
        0.5
        * 32767
        * np.sin(2 * np.pi * 1000 * time)
    ).astype(np.int16)

    sine_features = extractor.extract(
        sine_wave
    )

    # ======================================
    # Test white noise
    # ======================================

    rng = np.random.default_rng(42)

    noise = rng.integers(
        -5000,
        5001,
        size=NUM_SAMPLES,
        dtype=np.int16
    )

    noise_features = extractor.extract(
        noise
    )

    # ======================================
    # Benchmark both implementations
    # ======================================

    reference_times = benchmark(
        lambda: reference_mfcc(audio),
        BENCHMARK_RUNS
    )

    optimized_times = benchmark(
        lambda: extractor.extract(
            audio,
            sample_rate
        ),
        BENCHMARK_RUNS
    )

    speedup = (
        np.median(reference_times)
        / np.median(optimized_times)
    )

    # ======================================
    # Print verification results
    # ======================================

    print("Audio file:", sample_file.name)

    print("Feature shape:", features.shape)

    print("Feature dtype:", features.dtype)

    print("Feature memory:",
          features.nbytes, "bytes")

    print("Constant memory:",
          extractor.constant_memory, "bytes")

    print("Minimum MFCC:", np.min(features))

    print("Maximum MFCC:", np.max(features))

    print("Maximum reference difference:",
          np.max(difference))

    print("Mean reference difference:",
          np.mean(difference))

    print("Reference implementation verified:",
          np.allclose(
              reference,
              features,
              atol=1e-5,
              rtol=1e-5
          ))

    print("File interface verified:",
          np.array_equal(
              features,
              file_features
          ))

    print("Silence test:",
          np.all(np.isfinite(silence_features)))

    print("Silence C0:",
          silence_features[0, 0])

    print("Silence C1-C12 maximum magnitude:",
          np.max(
              np.abs(silence_features[:, 1:])
          ))

    print("Sine wave test:",
          np.all(np.isfinite(sine_features)))

    print("White noise test:",
          np.all(np.isfinite(noise_features)))

    print("All feature values finite:",
          np.all(np.isfinite(features)))

    # ======================================
    # Print performance results
    # ======================================

    print("\n--- Performance ---")

    print("Initialization time:",
          f"{initialization_time:.4f} ms")

    print("Benchmark runs:",
          BENCHMARK_RUNS)

    print("Reference median time:",
          f"{np.median(reference_times):.4f} ms")

    print("Optimized median time:",
          f"{np.median(optimized_times):.4f} ms")

    print("Optimized minimum time:",
          f"{np.min(optimized_times):.4f} ms")

    print("Optimized maximum time:",
          f"{np.max(optimized_times):.4f} ms")

    print("Optimized 95th percentile:",
          f"{np.percentile(optimized_times, 95):.4f} ms")

    print("Speedup:",
          f"{speedup:.2f}x")

    # ======================================
    # Visualization
    # ======================================

    fig, axes = plt.subplots(
        4, 2,
        figsize=(14, 11),
        layout="constrained"
    )

    experiments = [
        ("Spoken word: Yes", audio, features),
        ("Silence", silence, silence_features),
        ("1000 Hz sine wave", sine_wave, sine_features),
        ("White noise", noise, noise_features)
    ]

    # Shared color scale excluding C0
    vmax = max(
        np.max(np.abs(f[:, 1:]))
        for _, _, f in experiments
    )

    time_ms = (
        np.arange(NUM_SAMPLES)
        / SAMPLE_RATE
        * 1000
    )

    for i, (title, signal, mfcc) in enumerate(
        experiments
    ):

        axes[i, 0].plot(
            time_ms,
            signal.astype(np.float32) / 32768.0,
            linewidth=0.7
        )

        axes[i, 0].set_title(title)

        axes[i, 0].set_xlabel("Time (ms)")

        axes[i, 0].set_ylabel("Amplitude")

        axes[i, 0].grid(alpha=0.3)

        image = axes[i, 1].imshow(
            mfcc[:, 1:].T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
            extent=(-0.5, 48.5, 0.5, 12.5)
        )

        axes[i, 1].set_title(
            f"{title} - MFCC C1-C12"
        )

        axes[i, 1].set_xlabel("Frame index")

        axes[i, 1].set_ylabel("MFCC index")

        axes[i, 1].set_yticks(
            [1, 3, 5, 7, 9, 12]
        )

    fig.colorbar(
        image,
        ax=axes[:, 1],
        label="MFCC coefficient"
    )

    plt.show()


if __name__ == "__main__":
    main()