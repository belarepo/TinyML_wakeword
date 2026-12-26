from pathlib import Path
from time import perf_counter
import json

import numpy as np

from scripts.features.mfcc_extractor import (
    MFCCExtractor,
    SAMPLE_RATE,
    NUM_SAMPLES,
    NUM_FRAMES,
    NUM_MFCC,
    FRAME_LENGTH,
    FRAME_STEP,
    FFT_SIZE,
    NUM_MEL_FILTERS
)


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "dataset" / "processed"

OUTPUT_DIR = ROOT / "dataset" / "features"

SPLITS = (
    "train",
    "validation",
    "test"
)

CLASS_TO_ID = {
    "yes": 0,
    "unknown": 1,
    "background": 2
}

EXPECTED_TOTAL = 11472

FEATURE_SHAPE = (
    NUM_FRAMES,
    NUM_MFCC,
    1
)

PROGRESS_INTERVAL = 500


# ==========================================
# Discover dataset files
# ==========================================

def discover_files(split):

    records = []

    for class_name, label in CLASS_TO_ID.items():

        class_dir = (
            INPUT_DIR / split / class_name
        )

        if not class_dir.is_dir():

            raise FileNotFoundError(
                f"Missing directory: {class_dir}"
            )

        files = sorted(
            class_dir.glob("*.wav")
        )

        if not files:

            raise RuntimeError(
                f"No WAV files in {class_dir}"
            )

        for file_path in files:

            records.append(
                (file_path, label)
            )

    return records


# ==========================================
# Extract one dataset partition
# ==========================================

def extract_split(split, records, extractor):

    print(f"\n--- {split.upper()} ---")

    num_records = len(records)

    print("Recordings:", num_records)

    # Preallocate feature tensor
    X = np.empty(
        (num_records, *FEATURE_SHAPE),
        dtype=np.float32
    )

    # Preallocate label array
    y = np.empty(
        num_records,
        dtype=np.int32
    )

    filenames = []

    start = perf_counter()

    # ======================================
    # Process recordings
    # ======================================

    for index, (file_path, label) in enumerate(
        records
    ):

        try:

            mfcc = extractor.extract_file(
                file_path
            )

        except Exception as error:

            raise RuntimeError(
                f"Failed to process: {file_path}"
            ) from error

        # Add channel dimension
        X[index, :, :, 0] = mfcc

        y[index] = label

        filenames.append(
            file_path.relative_to(
                INPUT_DIR
            ).as_posix()
        )

        processed = index + 1

        # Print progress
        if (
            processed % PROGRESS_INTERVAL == 0
            or processed == num_records
        ):

            elapsed = perf_counter() - start

            percentage = (
                processed / num_records * 100
            )

            rate = processed / elapsed

            print(
                f"{processed:5d}/{num_records} "
                f"({percentage:6.2f}%) | "
                f"{rate:.1f} recordings/s"
            )

    extraction_time = perf_counter() - start

    # ======================================
    # Verify extracted features
    # ======================================

    expected_shape = (
        num_records,
        *FEATURE_SHAPE
    )

    if X.shape != expected_shape:

        raise RuntimeError(
            f"Unexpected shape: {X.shape}"
        )

    if not np.all(np.isfinite(X)):

        raise RuntimeError(
            "Non-finite features detected"
        )

    if not np.all(
        np.isin(y, list(CLASS_TO_ID.values()))
    ):

        raise RuntimeError(
            "Invalid class labels detected"
        )

    # ======================================
    # Save partition
    # ======================================

    output_file = OUTPUT_DIR / f"{split}.npz"

    save_start = perf_counter()

    np.savez(
        output_file,
        X=X,
        y=y,
        filenames=np.asarray(
            filenames,
            dtype=str
        )
    )

    save_time = perf_counter() - save_start

    # ======================================
    # Class distribution
    # ======================================

    class_counts = {}

    for class_name, label in CLASS_TO_ID.items():

        class_counts[class_name] = int(
            np.sum(y == label)
        )

    # ======================================
    # Print statistics
    # ======================================

    print("\nFeature shape:", X.shape)

    print("Feature dtype:", X.dtype)

    print("Label shape:", y.shape)

    print("Label dtype:", y.dtype)

    print("Minimum feature:", np.min(X))

    print("Maximum feature:", np.max(X))

    print("Mean feature:", np.mean(X))

    print("Feature standard deviation:",
          np.std(X))

    print("Feature memory:",
          f"{X.nbytes / 1024**2:.2f} MiB")

    print("All values finite:",
          np.all(np.isfinite(X)))

    print("\nClass distribution:")

    for class_name, count in class_counts.items():

        print(f"  {class_name}: {count}")

    print("\nExtraction time:",
          f"{extraction_time:.3f} seconds")

    print("Save time:",
          f"{save_time:.3f} seconds")

    print("Output file:", output_file.name)

    print("Output file size:",
          f"{output_file.stat().st_size / 1024**2:.2f} MiB")

    # Return metadata for this partition
    return {
        "num_recordings": num_records,
        "feature_shape": list(X.shape),
        "feature_dtype": str(X.dtype),
        "label_dtype": str(y.dtype),
        "class_counts": class_counts,
        "feature_bytes": int(X.nbytes),
        "file_bytes": output_file.stat().st_size,
        "extraction_seconds": extraction_time,
        "save_seconds": save_time
    }


# ==========================================
# Main program
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Dataset feature extraction")
    print("==========================")

    # Discover all files before extraction
    datasets = {
        split: discover_files(split)
        for split in SPLITS
    }

    total_recordings = sum(
        len(records)
        for records in datasets.values()
    )

    print("Total recordings:", total_recordings)

    if total_recordings != EXPECTED_TOTAL:

        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} recordings, "
            f"found {total_recordings}"
        )

    # Initialize feature extractor only once
    extractor = MFCCExtractor()

    print("MFCC extractor initialized")

    print("Constant memory:",
          extractor.constant_memory, "bytes")

    print("Feature shape:", FEATURE_SHAPE)

    # ======================================
    # Extract all partitions
    # ======================================

    start = perf_counter()

    split_metadata = {}

    for split in SPLITS:

        split_metadata[split] = extract_split(
            split,
            datasets[split],
            extractor
        )

    total_time = perf_counter() - start

    # ======================================
    # Generate metadata
    # ======================================

    metadata = {
        "dataset": "Google Speech Commands V2",
        "target_word": "yes",

        "class_to_id": CLASS_TO_ID,

        "feature_type": "MFCC",

        "feature_configuration": {
            "sample_rate": SAMPLE_RATE,
            "num_samples": NUM_SAMPLES,
            "audio_duration_seconds": 1,
            "frame_length": FRAME_LENGTH,
            "frame_step": FRAME_STEP,
            "num_frames": NUM_FRAMES,
            "window": "symmetric_hann",
            "fft_size": FFT_SIZE,
            "power_normalization": "1/NFFT",
            "num_mel_filters": NUM_MEL_FILTERS,
            "minimum_frequency": 0,
            "maximum_frequency": SAMPLE_RATE / 2,
            "mel_scale": "HTK",
            "logarithm": "natural",
            "epsilon": 1e-10,
            "dct_type": 2,
            "dct_normalization": "ortho",
            "num_mfcc": NUM_MFCC,
            "include_c0": True,
            "feature_normalization": "none",
            "input_shape": list(FEATURE_SHAPE),
            "dtype": "float32"
        },

        "splits": split_metadata,

        "total_recordings": total_recordings,

        "total_feature_values": (
            total_recordings
            * NUM_FRAMES
            * NUM_MFCC
        ),

        "total_feature_bytes": sum(
            info["feature_bytes"]
            for info in split_metadata.values()
        ),

        "total_extraction_seconds": total_time
    }

    metadata_file = OUTPUT_DIR / "metadata.json"

    with metadata_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # ======================================
    # Final summary
    # ======================================

    print("\n==========================")
    print("FEATURE EXTRACTION COMPLETE")
    print("==========================")

    print("Total recordings:",
          total_recordings)

    print("Total MFCC values:",
          metadata["total_feature_values"])

    print("Total feature memory:",
          f"{metadata['total_feature_bytes'] / 1024**2:.2f} MiB")

    print("Total processing time:",
          f"{total_time:.3f} seconds")

    print("Overall throughput:",
          f"{total_recordings / total_time:.1f} recordings/s")

    print("Metadata file:",
          metadata_file.name)

    print("Output directory:",
          OUTPUT_DIR)


if __name__ == "__main__":
    main()