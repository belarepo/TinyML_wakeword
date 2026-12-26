import numpy as np

from scripts.project_paths import ROOT

from scripts.deployment.export_dsp_constants import (
    create_mel_filterbank,
    LOG_EPSILON,
)

from scripts.deployment.export_fft_test import export_array


OUTPUT_DIR = ROOT / "firmware" / "tests" / "test_mel"
OUTPUT_PATH = OUTPUT_DIR / "mel_test_data.h"


def main():

    rng = np.random.default_rng(42)

    filters = create_mel_filterbank()

    signals = {
        "silence": np.zeros(257),
        "constant": np.ones(257),
        "single_bin": np.eye(1, 257, 32)[0],
        "random_power": rng.uniform(0, 0.1, 257),
        "small_power": rng.uniform(0, 1e-12, 257),
    }

    lines = ["#pragma once", ""]

    for name, power in signals.items():

        power = power.astype(np.float32)

        mel = filters @ power

        log_mel = np.log(
            np.maximum(mel, LOG_EPSILON)
        ).astype(np.float32)

        assert np.all(np.isfinite(log_mel))

        lines.extend(
            export_array(f"{name}_power", power)
        )

        lines.extend(
            export_array(f"{name}_mel", mel)
        )

        lines.extend(
            export_array(f"{name}_log_mel", log_mel)
        )

        print(
            f"{name:<16}"
            f"Mel max: {mel.max():.8f}  "
            f"Log-Mel max: {log_mel.max():.8f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nOutput:", OUTPUT_PATH)


if __name__ == "__main__":
    main()