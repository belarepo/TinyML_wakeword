from pathlib import Path
import csv
import numpy as np
from scipy.io import wavfile


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "dataset" / "raw"
OUTPUT = ROOT / "dataset" / "processed"

SAMPLE_RATE = 16000
AUDIO_LENGTH = 16000
WAKE_WORD = "yes"
SEED = 42

rng = np.random.default_rng(SEED)

SPLITS = ["train", "validation", "test"]
CLASSES = ["yes", "unknown", "background"]

manifest = []


# ==========================================
# Read official dataset partitions
# ==========================================

validation_files = set(
    (RAW / "validation_list.txt")
    .read_text()
    .splitlines()
)

test_files = set(
    (RAW / "testing_list.txt")
    .read_text()
    .splitlines()
)


def get_split(file):

    relative = file.relative_to(RAW).as_posix()

    if relative in test_files:
        return "test"

    if relative in validation_files:
        return "validation"

    return "train"


# ==========================================
# Audio standardization
# ==========================================

def load_audio(file):

    sample_rate, audio = wavfile.read(file)

    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Incorrect sample rate: {file}")

    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio: {file}")

    if audio.dtype != np.int16:
        raise ValueError(f"Expected PCM16 audio: {file}")

    return audio


def standardize_audio(audio):

    length = len(audio)

    # Pad shorter recordings
    if length < AUDIO_LENGTH:

        missing = AUDIO_LENGTH - length

        left = missing // 2
        right = missing - left

        audio = np.pad(
            audio,
            (left, right),
            mode="constant"
        )

    # Crop longer recordings
    elif length > AUDIO_LENGTH:

        start = (length - AUDIO_LENGTH) // 2

        audio = audio[start:start + AUDIO_LENGTH]

    return audio.astype(np.int16)


# ==========================================
# Save processed audio
# ==========================================

def save_audio(
    audio,
    split,
    label,
    filename,
    source,
    offset=0,
    gain=1.0
):

    folder = OUTPUT / split / label
    folder.mkdir(parents=True, exist_ok=True)

    destination = folder / filename

    wavfile.write(
        destination,
        SAMPLE_RATE,
        audio.astype(np.int16)
    )

    manifest.append([
        destination.relative_to(OUTPUT).as_posix(),
        split,
        label,
        str(source),
        offset,
        gain
    ])


# ==========================================
# Organize original speech recordings
# ==========================================

speech = {
    split: {
        "yes": [],
        "unknown": []
    }
    for split in SPLITS
}


for folder in sorted(RAW.iterdir()):

    if not folder.is_dir():
        continue

    if folder.name.startswith("_"):
        continue

    for file in sorted(folder.glob("*.wav")):

        split = get_split(file)

        if folder.name == WAKE_WORD:
            label = "yes"
        else:
            label = "unknown"

        speech[split][label].append(file)


if any(
    not speech[s]["yes"] or not speech[s]["unknown"]
    for s in SPLITS
):
    raise RuntimeError("Dataset is incomplete.")


# ==========================================
# Partition background noise by source file
# ==========================================

noise_files = sorted(
    (RAW / "_background_noise_").glob("*.wav")
)

if len(noise_files) < 3:
    raise RuntimeError("Insufficient noise source files.")

noise_files = list(rng.permutation(noise_files))

noise_sources = {
    "train": noise_files[:-2],
    "validation": [noise_files[-2]],
    "test": [noise_files[-1]]
}


# Prevent mixing with an older processed dataset

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise RuntimeError(
        "Processed directory is not empty. "
        "Move the previous output before rerunning."
    )


# ==========================================
# Process yes and unknown classes
# ==========================================

for split in SPLITS:

    yes_files = speech[split]["yes"]
    unknown_files = speech[split]["unknown"]

    # Match unknown count to yes count
    unknown_count = min(
        len(unknown_files),
        len(yes_files)
    )

    selected_indices = rng.choice(
        len(unknown_files),
        size=unknown_count,
        replace=False
    )

    selected_unknown = [
        unknown_files[i]
        for i in selected_indices
    ]

    for label, files in [
        ("yes", yes_files),
        ("unknown", selected_unknown)
    ]:

        for i, file in enumerate(files):

            audio = load_audio(file)
            audio = standardize_audio(audio)

            save_audio(
                audio,
                split,
                label,
                f"{label}_{i:05d}.wav",
                source=file.relative_to(RAW)
            )

        print(f"{split}/{label}: {len(files)}")


# ==========================================
# Generate background recordings
# ==========================================

for split in SPLITS:

    sources = noise_sources[split]

    print(f"\nBackground sources for {split}:")

    for file in sources:
        print(" ", file.name)

    recordings = [
        (file, load_audio(file))
        for file in sources
    ]

    if split == "train":

        target_count = len(speech[split]["yes"])

        for i in range(target_count):

            # Include some examples of complete silence
            if rng.random() < 0.1:

                segment = np.zeros(
                    AUDIO_LENGTH,
                    dtype=np.int16
                )

                source = "synthetic_silence"
                start = 0
                gain = 0.0

            else:

                file, audio = recordings[
                    rng.integers(len(recordings))
                ]

                start = rng.integers(
                    0,
                    len(audio) - AUDIO_LENGTH + 1
                )

                segment = audio[
                    start:start + AUDIO_LENGTH
                ]

                gain = float(rng.uniform(0.1, 1.0))

                segment = (
                    segment.astype(np.float32) * gain
                ).astype(np.int16)

                source = file.relative_to(RAW)

            save_audio(
                segment,
                split,
                "background",
                f"background_{i:05d}.wav",
                source,
                start,
                gain
            )

    else:

        # Non-overlapping evaluation segments
        i = 0

        for file, audio in recordings:

            for start in range(
                0,
                len(audio) - AUDIO_LENGTH + 1,
                AUDIO_LENGTH
            ):

                segment = audio[
                    start:start + AUDIO_LENGTH
                ]

                save_audio(
                    segment,
                    split,
                    "background",
                    f"background_{i:05d}.wav",
                    file.relative_to(RAW),
                    start
                )

                i += 1


# ==========================================
# Save dataset manifest
# ==========================================

with open(
    OUTPUT / "manifest.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "file",
        "split",
        "label",
        "source",
        "offset_samples",
        "gain"
    ])

    writer.writerows(manifest)


# ==========================================
# Final statistics
# ==========================================

print("\nFINAL DATASET SUMMARY")
print("=" * 50)

total = 0

for split in SPLITS:

    print(f"\n{split.upper()}")

    for label in CLASSES:

        folder = OUTPUT / split / label

        count = len(list(folder.glob("*.wav")))

        print(f"  {label:<15} {count:>6}")

        total += count

print("\nTotal recordings:", total)
print("Dataset preparation completed.")