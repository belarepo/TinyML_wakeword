#include <Arduino.h>
#include <WakeWordDSP.h>
#include <string.h>

#include "pipeline_data.h"


constexpr float INPUT_SCALE = 0.056956414f;
constexpr int INPUT_ZERO_POINT = -6;

constexpr int NUM_WINDOWS = 21;

static int16_t audio[dsp::NUM_SAMPLES];

static int8_t reference[dsp::FEATURE_COUNT];
static int8_t incremental[dsp::FEATURE_COUNT];


int16_t getSample(int index) {

    if (index < 16000) {
        return background_audio[index];
    }

    if (index < 32000) {
        return yes_audio[index - 16000];
    }

    return unknown_audio[index - 32000];
}


void loadWindow(int windowIndex) {

    int start = windowIndex * dsp::INFERENCE_STEP;

    for (int i = 0; i < dsp::NUM_SAMPLES; i++) {
        audio[i] = getSample(start + i);
    }
}


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("Incremental MFCC Verification");
    Serial.println("=============================");

    dsp::initializeFFT();
    dsp::resetIncrementalMFCC();

    uint64_t fullTime = 0;
    uint64_t incrementalTime = 0;

    uint32_t initializationTime = 0;

    int totalMismatches = 0;
    int maximumError = 0;
    int passed = 0;

    for (int w = 0; w < NUM_WINDOWS; w++) {

        loadWindow(w);

        uint32_t start = micros();

        bool fullOK = dsp::processAudio(
            audio,
            reference,
            INPUT_SCALE,
            INPUT_ZERO_POINT
        );

        uint32_t fullElapsed = micros() - start;

        start = micros();

        bool incrementalOK = dsp::processAudioIncremental(
            audio,
            incremental,
            INPUT_SCALE,
            INPUT_ZERO_POINT
        );

        uint32_t incrementalElapsed = micros() - start;

        if (!fullOK || !incrementalOK) {
            Serial.println("DSP processing failed!");
            return;
        }

        if (w == 0) {
            initializationTime = incrementalElapsed;
        }
        else {
            fullTime += fullElapsed;
            incrementalTime += incrementalElapsed;
        }

        int mismatches = 0;

        for (int i = 0; i < dsp::FEATURE_COUNT; i++) {

            int error = abs(
                (int)reference[i] - (int)incremental[i]
            );

            if (error != 0) {
                mismatches++;
            }

            if (error > maximumError) {
                maximumError = error;
            }
        }

        totalMismatches += mismatches;

        if (mismatches == 0) {
            passed++;
        }

        Serial.printf(
            "Window %2d | Full: %5u us | "
            "Incremental: %5u us | Errors: %d\n",
            w,
            fullElapsed,
            incrementalElapsed,
            mismatches
        );

        delay(1);
    }

    // Verify recovery after a discontinuity.

    dsp::resetIncrementalMFCC();

    loadWindow(0);

    bool resetPassed =
        dsp::processAudio(
            audio,
            reference,
            INPUT_SCALE,
            INPUT_ZERO_POINT
        ) &&
        dsp::processAudioIncremental(
            audio,
            incremental,
            INPUT_SCALE,
            INPUT_ZERO_POINT
        ) &&
        memcmp(
            reference,
            incremental,
            sizeof(reference)
        ) == 0;

    int steadyWindows = NUM_WINDOWS - 1;

    double avgFull =
        (double)fullTime / steadyWindows;

    double avgIncremental =
        (double)incrementalTime / steadyWindows;

    Serial.println("\n--- VERIFICATION ---");

    Serial.printf(
        "Passed windows: %d/%d\n",
        passed, NUM_WINDOWS
    );

    Serial.printf(
        "Compared coefficients: %d\n",
        NUM_WINDOWS * dsp::FEATURE_COUNT
    );

    Serial.printf(
        "Total mismatches: %d\n",
        totalMismatches
    );

    Serial.printf(
        "Maximum error: %d\n",
        maximumError
    );

    Serial.printf(
        "Cache reset: %s\n",
        resetPassed ? "PASS" : "FAIL"
    );

    Serial.println("\n--- PERFORMANCE ---");

    Serial.printf(
        "Initialization: %.3f ms\n",
        initializationTime / 1000.0f
    );

    Serial.printf(
        "Average full DSP: %.3f ms\n",
        avgFull / 1000.0
    );

    Serial.printf(
        "Average incremental DSP: %.3f ms\n",
        avgIncremental / 1000.0
    );

    Serial.printf(
        "Speedup: %.2fx\n",
        avgFull / avgIncremental
    );

    Serial.printf(
        "Latency reduction: %.2f%%\n",
        100.0 * (1.0 - avgIncremental / avgFull)
    );

    Serial.printf(
        "Feature cache: %u bytes\n",
        (unsigned)dsp::FEATURE_COUNT
    );

    Serial.println("\n--- SUMMARY ---");

    Serial.println(
        passed == NUM_WINDOWS && resetPassed
        ? "PASS"
        : "FAIL"
    );
}


void loop() {
    delay(1000);
}