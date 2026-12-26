import numpy as np
from scipy.fft import dct

from scripts.project_paths import ROOT

from scripts.deployment.export_dsp_constants import (
    create_mel_filterbank,
    LOG_EPSILON,
)

from scripts.deployment.export_fft_test import export_array


OUTPUT_DIR = ROOT / "firmware" / "tests" / "test_dct"
OUTPUT_PATH = OUTPUT_DIR / "dct_test_data.h"


def main():

    rng = np.random.default_rng(42)

    filters = create_mel_filterbank()

    signals = {
        "silence": np.zeros(257),
        "constant": np.ones(257),
        "single_bin": np.eye(1, 257, 32)[0],
        "random_input": rng.uniform(0, 0.1, 257),
        "small_input": rng.uniform(0, 1e-12, 257),
    }

    lines = ["#pragma once", ""]

    for name, power in signals.items():

        power = power.astype(np.float32)

        mel = filters @ power

        log_mel = np.log(
            np.maximum(mel, LOG_EPSILON)
        ).astype(np.float32)

        mfcc = dct(
            log_mel,
            type=2,
            norm="ortho",
        )[:13].astype(np.float32)

        assert np.all(np.isfinite(mfcc))

        lines.extend(
            export_array(f"{name}_power", power)
        )

        lines.extend(
            export_array(f"{name}_log_mel", log_mel)
        )

        lines.extend(
            export_array(f"{name}_mfcc", mfcc)
        )

        print(
            f"{name:<16}"
            f"C0: {mfcc[0]:10.5f}  "
            f"Min: {mfcc.min():10.5f}  "
            f"Max: {mfcc.max():10.5f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nOutput:", OUTPUT_PATH)


if __name__ == "__main__":
    main()