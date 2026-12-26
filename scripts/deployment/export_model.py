from scripts.project_paths import ROOT, MODELS_DIR


MODEL_PATH = (
    MODELS_DIR
    / "tflite"
    / "S009_R4_seed42"
    / "wakeword_int8.tflite"
)

OUTPUT_DIR = ROOT / "firmware" / "wakeword"

OUTPUT_PATH = OUTPUT_DIR / "model_data.h"


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = MODEL_PATH.read_bytes()

    assert len(data) > 0
    assert data[4:8] == b"TFL3"

    lines = [
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        "alignas(16) const unsigned char g_model[] = {",
    ]

    for i in range(0, len(data), 12):

        chunk = data[i:i + 12]

        values = ", ".join(
            f"0x{byte:02x}" for byte in chunk
        )

        lines.append(f"    {values},")

    lines.extend([
        "};",
        "",
        "const unsigned int g_model_len = sizeof(g_model);",
        "",
    ])

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # Verify exported bytes.

    import re

    exported = OUTPUT_PATH.read_text(
        encoding="utf-8"
    )

    reconstructed = bytes(
        int(value, 16)
        for value in re.findall(
            r"0x([0-9a-f]{2})",
            exported,
        )
    )

    assert reconstructed == data

    print("Model export completed!")
    print("Model size:", len(data), "bytes")
    print("Byte verification: PASSED")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()