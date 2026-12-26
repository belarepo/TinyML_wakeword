import serial
import wave
import time

# Change this to match your ESP32 port
PORT = "COM11"

BAUD_RATE = 115200
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2

OUTPUT_FILE = "recording.wav"


with serial.Serial(PORT, BAUD_RATE, timeout=5) as ser:

    time.sleep(2)
    ser.reset_input_buffer()

    input("Press Enter to start recording...")

    print("Recording...")

    # Send recording command
    ser.write(b'R')

    # Receive recording metadata
    header = ser.readline().decode().strip()

    if not header.startswith("PCM "):
        raise RuntimeError(f"Invalid response: {header}")

    num_samples = int(header.split()[1])
    expected_bytes = num_samples * SAMPLE_WIDTH

    # Receive binary audio data
    audio_data = bytearray()

    while len(audio_data) < expected_bytes:

        remaining = expected_bytes - len(audio_data)

        chunk = ser.read(min(4096, remaining))

        if not chunk:
            raise TimeoutError("Audio transfer interrupted")

        audio_data.extend(chunk)

    # Create WAV file
    with wave.open(OUTPUT_FILE, "wb") as wav:

        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(SAMPLE_RATE)

        wav.writeframes(audio_data)

    print("Recording completed!")
    print(f"Samples: {num_samples}")
    print(f"Duration: {num_samples / SAMPLE_RATE} seconds")
    print(f"Saved to: {OUTPUT_FILE}")