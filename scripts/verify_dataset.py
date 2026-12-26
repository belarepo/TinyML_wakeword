from pathlib import Path
from scipy.io import wavfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "processed"

files = list(DATASET.rglob("*.wav"))

if not files:
    raise RuntimeError("No processed recordings found.")

errors = 0

for file in files:

    sample_rate, audio = wavfile.read(file)

    valid = (
        sample_rate == 16000
        and audio.shape == (16000,)
        and audio.dtype == np.int16
    )

    if not valid:
        print("Invalid file:", file)
        errors += 1

print("Total files:", len(files))
print("Invalid files:", errors)

if errors == 0:
    print("All recordings passed verification!")