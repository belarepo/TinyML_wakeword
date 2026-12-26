from pathlib import Path

import numpy as np
from scipy.io import wavfile

from scripts.experiments.audio_processing.audio_framing import frame_audio
from scripts.experiments.audio_processing.audio_fft import compute_fft
from scripts.experiments.audio_processing.audio_power import compute_power_spectrum

from scripts.experiments.audio_processing.audio_mel import (
    create_mel_filterbank,
    compute_mel_energies
)

from scripts.experiments.audio_processing.audio_log_mel import compute_log_mel

from scripts.experiments.audio_processing.audio_dct import (
    create_dct_matrix,
    compute_mfcc_matrix
)


# ==========================================
# Configuration
# ==========================================

SAMPLE_RATE = 16000
AUDIO_DURATION = 1

NUM_SAMPLES = 16000

FRAME_LENGTH = 480
FRAME_STEP = 320

NUM_FRAMES = 49

FFT_SIZE = 512

NUM_MEL_FILTERS = 40
NUM_MFCC = 13

FEATURE_SHAPE = (NUM_FRAMES, NUM_MFCC)


# ==========================================
# MFCC feature extractor
# ==========================================

class MFCCExtractor:

    def __init__(self):

        # Precompute Hann window
        self.window = np.hanning(
            FRAME_LENGTH
        ).astype(np.float32)

        # Precompute Mel filter bank
        self.filterbank, self.hz_points = (
            create_mel_filterbank()
        )

        # Precompute DCT matrix
        self.dct_matrix = create_dct_matrix(
            num_mel=NUM_MEL_FILTERS,
            num_coefficients=NUM_MFCC
        )

        # Verify constant dimensions
        assert self.window.shape == (480,)

        assert self.filterbank.shape == (
            40, 257
        )

        assert self.dct_matrix.shape == (
            13, 40
        )

    # ======================================
    # Validate input audio
    # ======================================

    def validate_audio(self, audio, sample_rate):

        if sample_rate != SAMPLE_RATE:

            raise ValueError(
                f"Expected {SAMPLE_RATE} Hz, "
                f"received {sample_rate} Hz"
            )

        if audio.ndim != 1:

            raise ValueError(
                "Audio must be mono"
            )

        if len(audio) != NUM_SAMPLES:

            raise ValueError(
                f"Expected {NUM_SAMPLES} samples, "
                f"received {len(audio)}"
            )

        if audio.dtype != np.int16:

            raise ValueError(
                "Audio must use signed PCM16"
            )

    # ======================================
    # Extract features from audio samples
    # ======================================

    def extract(
        self,
        audio,
        sample_rate=SAMPLE_RATE
    ):

        self.validate_audio(
            audio,
            sample_rate
        )

        # 1. PCM16 normalization
        normalized = (
            audio.astype(np.float32)
            / 32768.0
        )

        # 2. Framing
        frames = frame_audio(normalized)

        # 3. Hann windowing
        windowed_frames = (
            frames * self.window
        )

        # 4. FFT
        spectrum = compute_fft(
            windowed_frames
        )

        # 5. Power spectrum
        power = compute_power_spectrum(
            spectrum
        )

        # 6. Mel filter bank
        mel_energies = compute_mel_energies(
            power,
            self.filterbank
        )

        # 7. Logarithmic compression
        log_mel = compute_log_mel(
            mel_energies
        )

        # 8. Matrix-based DCT
        mfcc = compute_mfcc_matrix(
            log_mel,
            self.dct_matrix
        )

        # Validate output
        if mfcc.shape != FEATURE_SHAPE:

            raise RuntimeError(
                f"Unexpected feature shape: "
                f"{mfcc.shape}"
            )

        if not np.all(np.isfinite(mfcc)):

            raise RuntimeError(
                "Non-finite MFCC values detected"
            )

        return mfcc.astype(
            np.float32,
            copy=False
        )

    # ======================================
    # Extract features from WAV file
    # ======================================

    def extract_file(self, file_path):

        sample_rate, audio = wavfile.read(
            file_path
        )

        return self.extract(
            audio,
            sample_rate
        )

    # ======================================
    # Constant memory requirements
    # ======================================

    @property
    def constant_memory(self):

        return (
            self.window.nbytes
            + self.filterbank.nbytes
            + self.dct_matrix.nbytes
        )