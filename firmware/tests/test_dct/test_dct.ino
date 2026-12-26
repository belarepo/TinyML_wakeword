#include <Arduino.h>
#include <WakeWordDSP.h>
#include <math.h>

#include "dct_test_data.h"


static float mfcc[dsp::NUM_MFCC];

constexpr float TOLERANCE = 1e-4f;
constexpr int RUNS = 49;


bool runTest(
    const char* name,
    const float* power,
    const float* expectedLogMel,
    const float* expectedMFCC
) {
    float dctError = 0.0f;
    float pipelineError = 0.0f;

    bool valid = true;

    // Independent DCT verification

    dsp::computeDCT(expectedLogMel, mfcc);

    for (int i = 0; i < dsp::NUM_MFCC; i++) {

        valid &= isfinite(mfcc[i]);

        dctError = fmaxf(
            dctError,
            fabsf(mfcc[i] - expectedMFCC[i])
        );
    }

    // Combined Mel + Log + DCT verification

    dsp::extractMFCC(power, mfcc);

    for (int i = 0; i < dsp::NUM_MFCC; i++) {

        valid &= isfinite(mfcc[i]);

        pipelineError = fmaxf(
            pipelineError,
            fabsf(mfcc[i] - expectedMFCC[i])
        );
    }

    bool passed =
        valid &&
        dctError <= TOLERANCE &&
        pipelineError <= TOLERANCE;

    Serial.printf("\nTest: %s\n", name);
    Serial.printf("DCT error: %.9e\n", dctError);

    Serial.printf(
        "Mel-to-MFCC error: %.9e\n",
        pipelineError
    );

    Serial.printf("C0: %.6f\n", mfcc[0]);

    Serial.println(passed ? "PASS" : "FAIL");

    return passed;
}


void benchmark() {

    uint32_t dctTime = 0;
    uint32_t pipelineTime = 0;

    for (int i = 0; i < RUNS; i++) {

        uint32_t start = micros();

        dsp::computeDCT(
            random_input_log_mel,
            mfcc
        );

        dctTime += micros() - start;

        start = micros();

        dsp::extractMFCC(
            random_input_power,
            mfcc
        );

        pipelineTime += micros() - start;
    }

    Serial.println("\n--- PERFORMANCE ---");

    Serial.printf(
        "Average DCT: %.2f us\n",
        (float)dctTime / RUNS
    );

    Serial.printf(
        "Total DCT (49 frames): %.3f ms\n",
        dctTime / 1000.0f
    );

    Serial.printf(
        "Total Mel + Log + DCT: %.3f ms\n",
        pipelineTime / 1000.0f
    );

    Serial.printf(
        "MFCC buffer: %u bytes\n",
        (unsigned)sizeof(mfcc)
    );
}


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("DCT and MFCC Extraction Test");
    Serial.println("============================");

    int passed = 0;

    passed += runTest(
        "Silence",
        silence_power,
        silence_log_mel,
        silence_mfcc
    );

    passed += runTest(
        "Constant",
        constant_power,
        constant_log_mel,
        constant_mfcc
    );

    passed += runTest(
        "Single bin",
        single_bin_power,
        single_bin_log_mel,
        single_bin_mfcc
    );

    passed += runTest(
        "Random input",
        random_input_power,
        random_input_log_mel,
        random_input_mfcc
    );

    passed += runTest(
        "Small input",
        small_input_power,
        small_input_log_mel,
        small_input_mfcc
    );

    benchmark();

    Serial.println("\n--- SUMMARY ---");

    Serial.printf("Passed: %d/5\n", passed);

    Serial.println(
        passed == 5 ? "PASS" : "FAIL"
    );
}


void loop() {
    delay(1000);
}