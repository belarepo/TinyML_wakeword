#include <Arduino.h>
#include <math.h>
#include <WakeWordDSP.h>

static int16_t audio[dsp::NUM_SAMPLES];
static float frame[dsp::FRAME_LENGTH];

constexpr float TOLERANCE = 1e-6f;


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("Audio Framing and Windowing Test");
    Serial.println("================================");

    // Deterministic synthetic PCM signal
    for (int i = 0; i < dsp::NUM_SAMPLES; i++) {
        audio[i] = i - 8000;
    }

    float maxFrameError = 0.0f;
    float maxWindowError = 0.0f;

    uint32_t totalFramingTime = 0;
    uint32_t totalWindowTime = 0;

    bool valid = true;

    for (int f = 0; f < dsp::NUM_FRAMES; f++) {

        uint32_t start = micros();

        bool success = dsp::extractFrame(
            audio, f, frame
        );

        totalFramingTime += micros() - start;

        if (!success) {
            valid = false;
            break;
        }

        // Verify framing
        for (int i = 0; i < dsp::FRAME_LENGTH; i++) {

            float expected =
                (f * dsp::FRAME_STEP + i - 8000)
                / 32768.0f;

            float error = fabsf(frame[i] - expected);

            maxFrameError = fmaxf(
                maxFrameError, error
            );
        }

        start = micros();

        dsp::applyHannWindow(frame);

        totalWindowTime += micros() - start;

        // Verify windowing independently
        for (int i = 0; i < dsp::FRAME_LENGTH; i++) {

            float hann = 0.5f - 0.5f * cosf(
                2.0f * PI * i
                / (dsp::FRAME_LENGTH - 1)
            );

            float expected =
                (f * dsp::FRAME_STEP + i - 8000)
                / 32768.0f * hann;

            float error = fabsf(frame[i] - expected);

            maxWindowError = fmaxf(
                maxWindowError, error
            );
        }
    }

    bool boundsPassed =
        !dsp::extractFrame(audio, -1, frame) &&
        !dsp::extractFrame(audio, dsp::NUM_FRAMES, frame);

    Serial.printf("Frames: %d\n", dsp::NUM_FRAMES);

    Serial.printf(
        "Frame length: %d\n", dsp::FRAME_LENGTH
    );

    Serial.printf(
        "Frame stride: %d\n", dsp::FRAME_STEP
    );

    Serial.printf(
        "Maximum framing error: %.9e\n",
        maxFrameError
    );

    Serial.printf(
        "Maximum windowing error: %.9e\n",
        maxWindowError
    );

    Serial.printf(
        "Total framing time: %u us\n",
        totalFramingTime
    );

    Serial.printf(
        "Total windowing time: %u us\n",
        totalWindowTime
    );

    Serial.printf(
        "Audio buffer: %u bytes\n",
        (unsigned)sizeof(audio)
    );

    Serial.printf(
        "Frame buffer: %u bytes\n",
        (unsigned)sizeof(frame)
    );

    Serial.printf(
        "Bounds verification: %s\n",
        boundsPassed ? "PASS" : "FAIL"
    );

    bool passed =
        valid &&
        boundsPassed &&
        maxFrameError <= TOLERANCE &&
        maxWindowError <= TOLERANCE;

    Serial.printf(
        "Final verification: %s\n",
        passed ? "PASS" : "FAIL"
    );
}

void loop() {
    delay(1000);
}