import numpy as np

from scripts.project_paths import ROOT, NORMALIZED_DIR


OUTPUT_DIR = ROOT / "firmware" / "libraries" / "WakeWordDSP" / "src"
OUTPUT_PATH = OUTPUT_DIR / "dsp_constants.h"

SAMPLE_RATE = 16000
NUM_SAMPLES = 16000

FRAME_LENGTH = 480
FRAME_STEP = 320
NUM_FRAMES = 49

FFT_SIZE = 512
FFT_BINS = 257

NUM_MEL_FILTERS = 40
NUM_MFCC = 13

LOG_EPSILON = 1e-10


def create_hann_window():

    return np.hanning(FRAME_LENGTH).astype(np.float32)


def hz_to_mel(hz):

    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):

    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank():

    frequencies = np.fft.rfftfreq(
        FFT_SIZE,
        d=1.0 / SAMPLE_RATE,
    )

    mel_points = np.linspace(
        hz_to_mel(0),
        hz_to_mel(SAMPLE_RATE / 2),
        NUM_MEL_FILTERS + 2,
    )

    hz_points = mel_to_hz(mel_points)

    filters = np.zeros(
        (NUM_MEL_FILTERS, FFT_BINS),
        dtype=np.float32,
    )

    for i in range(NUM_MEL_FILTERS):

        left = hz_points[i]
        center = hz_points[i + 1]
        right = hz_points[i + 2]

        rising = (
            frequencies - left
        ) / (center - left)

        falling = (
            right - frequencies
        ) / (right - center)

        filters[i] = np.maximum(
            0.0,
            np.minimum(rising, falling),
        )

    return filters


def create_dct_matrix():

    n = np.arange(NUM_MEL_FILTERS)
    k = np.arange(NUM_MFCC)[:, None]

    matrix = np.cos(
        np.pi / NUM_MEL_FILTERS
        * (n + 0.5)
        * k
    )

    matrix[0] *= np.sqrt(
        1.0 / NUM_MEL_FILTERS
    )

    matrix[1:] *= np.sqrt(
        2.0 / NUM_MEL_FILTERS
    )

    return matrix.astype(np.float32)


def load_normalization():

    path = NORMALIZED_DIR / "normalization.npz"

    with np.load(path, allow_pickle=False) as data:

        scale = data["scale"].astype(np.float32)
        offset = data["offset"].astype(np.float32)

    assert scale.shape == (NUM_MFCC,)
    assert offset.shape == (NUM_MFCC,)

    return scale, offset


def format_float(value):

    return f"{float(value):.9e}f"


def export_array(name, array):

    array = np.asarray(array, dtype=np.float32)

    values = array.flatten()

    dimensions = "".join(
        f"[{size}]" for size in array.shape
    )

    lines = [
        f"alignas(16) static const float "
        f"{name}{dimensions} = {{"
    ]

    def format_recursive(data, indent=4):

        prefix = " " * indent

        if data.ndim == 1:

            result = []

            for start in range(0, len(data), 6):

                chunk = data[start:start + 6]

                result.append(
                    prefix
                    + ", ".join(map(format_float, chunk))
                    + ","
                )

            return result

        result = []

        for row in data:

            result.append(prefix + "{")

            result.extend(
                format_recursive(row, indent + 4)
            )

            result.append(prefix + "},")

        return result

    lines.extend(format_recursive(array))
    lines.append("};")
    lines.append("")

    print(
        f"{name:<22}"
        f"{str(array.shape):<16}"
        f"{values.size:>7,} values"
        f"{array.nbytes:>9,} B"
    )

    return lines

def create_sparse_mel(filters):

    starts = []
    offsets = [0]
    coefficients = []

    for row in filters:

        indices = np.flatnonzero(row)

        assert len(indices) > 0

        start = int(indices[0])
        end = int(indices[-1]) + 1

        assert np.all(row[start:end] != 0)

        starts.append(start)
        coefficients.extend(row[start:end])
        offsets.append(len(coefficients))

    starts = np.asarray(starts, dtype=np.uint16)
    offsets = np.asarray(offsets, dtype=np.uint16)
    coefficients = np.asarray(
        coefficients, dtype=np.float32
    )

    # Reconstruct and verify the original matrix.

    reconstructed = np.zeros_like(filters)

    for m in range(len(starts)):

        start = int(starts[m])
        a = int(offsets[m])
        b = int(offsets[m + 1])

        reconstructed[m, start:start + b - a] = (
            coefficients[a:b]
        )

    assert np.array_equal(filters, reconstructed)

    dense_bytes = filters.nbytes

    sparse_bytes = (
        starts.nbytes
        + offsets.nbytes
        + coefficients.nbytes
    )

    print("\n--- Sparse Mel Optimization ---")
    print("Dense coefficients:", filters.size)
    print("Sparse coefficients:", coefficients.size)
    print("Dense memory:", dense_bytes, "bytes")
    print("Sparse memory:", sparse_bytes, "bytes")

    print(
        f"Memory reduction: "
        f"{1 - sparse_bytes / dense_bytes:.2%}"
    )

    print(
        f"MAC reduction: "
        f"{1 - coefficients.size / filters.size:.2%}"
    )

    print("Exact reconstruction: PASSED\n")

    return starts, offsets, coefficients


def export_uint16_array(name, values):

    lines = [
        f"static const uint16_t "
        f"{name}[{len(values)}] = {{"
    ]

    for i in range(0, len(values), 12):

        chunk = values[i:i + 12]

        lines.append(
            "    "
            + ", ".join(str(int(v)) for v in chunk)
            + ","
        )

    lines.extend(["};", ""])

    return lines

def create_fft_twiddles():

    k = np.arange(FFT_SIZE // 2, dtype=np.float32)

    angles = (
        -2.0 * np.float32(np.pi) * k / FFT_SIZE
    ).astype(np.float32)

    real = np.cos(angles).astype(np.float32)
    imag = np.sin(angles).astype(np.float32)

    assert np.allclose(
        real**2 + imag**2,
        1.0,
        atol=1e-6,
    )

    return real, imag

def main():

    hann = create_hann_window()
    mel = create_mel_filterbank()
    starts, offsets, coefficients = create_sparse_mel(mel)
    dct = create_dct_matrix()

    scale, offset = load_normalization()

    twiddle_real, twiddle_imag = create_fft_twiddles()

    constants = {
    "HANN_WINDOW": hann,
    "MEL_COEFFICIENTS": coefficients,
    "DCT_MATRIX": dct,
    "NORMALIZATION_SCALE": scale,
    "NORMALIZATION_OFFSET": offset,
    "TWIDDLE_REAL": twiddle_real,
    "TWIDDLE_IMAG": twiddle_imag,
    }

    assert hann.shape == (480,)
    assert mel.shape == (40, 257)
    assert dct.shape == (13, 40)

    assert np.allclose(hann, hann[::-1])
    assert np.all(mel >= 0)
    assert np.all(mel <= 1)

    assert np.allclose(
        dct @ dct.T,
        np.eye(NUM_MFCC),
        atol=1e-6,
    )

    for array in constants.values():

        assert np.all(np.isfinite(array))

    lines = [
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        "namespace dsp {",
        "",
        f"constexpr int SAMPLE_RATE = {SAMPLE_RATE};",
        f"constexpr int NUM_SAMPLES = {NUM_SAMPLES};",
        f"constexpr int FRAME_LENGTH = {FRAME_LENGTH};",
        f"constexpr int FRAME_STEP = {FRAME_STEP};",
        f"constexpr int NUM_FRAMES = {NUM_FRAMES};",
        f"constexpr int FFT_SIZE = {FFT_SIZE};",
        f"constexpr int FFT_BINS = {FFT_BINS};",
        f"constexpr int NUM_MEL_FILTERS = {NUM_MEL_FILTERS};",
        f"constexpr int NUM_MFCC = {NUM_MFCC};",
        f"constexpr float LOG_EPSILON = {LOG_EPSILON}f;",
        "",
    ]

    print("DSP Constants Export")
    print("=" * 65)

    for name, array in constants.items():

        lines.extend(export_array(name, array))

    lines.extend(
    export_uint16_array("MEL_STARTS", starts)
    )

    lines.extend(
    export_uint16_array("MEL_OFFSETS", offsets)
    )

    lines.append("}  // namespace dsp")
    lines.append("")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    total_bytes = (
    sum(array.nbytes for array in constants.values())
    + starts.nbytes
    + offsets.nbytes
    )

    print("=" * 65)

    print("Total constant memory:", total_bytes, "bytes")

    print(
        f"Total constant memory: "
        f"{total_bytes / 1024:.2f} KiB"
    )

    print(
        "Header file size:",
        OUTPUT_PATH.stat().st_size,
        "bytes",
    )

    print("Constant sanity checks: PASSED")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
