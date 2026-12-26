#include <Arduino.h>
#include <WakeWordDSP.h>
#include <math.h>

#include "mel_test_data.h"


static float mel[dsp::NUM_MEL_FILTERS];

constexpr float TOLERANCE = 1e-5f;
constexpr int RUNS = 49;


bool runTest(
    const char* name,
    const float* power,
    const float* expectedMel,
    const float* expectedLogMel
) {
    dsp::computeMelEnergies(power, mel);

    float melError = 0.0f;
    float logError = 0.0f;

    bool valid = true;

    for (int i = 0; i < dsp::NUM_MEL_FILTERS; i++) {

        valid &= isfinite(mel[i]);
        valid &= mel[i] >= 0.0f;

        melError = fmaxf(
            melError,
            fabsf(mel[i] - expectedMel[i])
        );
    }

    dsp::computeLogMel(mel);

    for (int i = 0; i < dsp::NUM_MEL_FILTERS; i++) {

        valid &= isfinite(mel[i]);

        logError = fmaxf(
            logError,
            fabsf(mel[i] - expectedLogMel[i])
        );
    }

    bool passed =
        valid &&
        melError <= TOLERANCE &&
        logError <= TOLERANCE;

    Serial.printf("\nTest: %s\n", name);
    Serial.printf("Mel error: %.9e\n", melError);
    Serial.printf("Log-Mel error: %.9e\n", logError);
    Serial.println(passed ? "PASS" : "FAIL");

    return passed;
}


void benchmark() {

    uint32_t melTime = 0;
    uint32_t logTime = 0;

    for (int i = 0; i < RUNS; i++) {

        uint32_t start = micros();

        dsp::computeMelEnergies(
            random_power_power, mel
        );

        melTime += micros() - start;

        start = micros();

        dsp::computeLogMel(mel);

        logTime += micros() - start;
    }

    Serial.println("\n--- PERFORMANCE ---");

    Serial.printf(
        "Average Mel: %.2f us\n",
        (float)melTime / RUNS
    );

    Serial.printf(
        "Average Log-Mel: %.2f us\n",
        (float)logTime / RUNS
    );

    Serial.printf(
        "Total Mel (49 frames): %.3f ms\n",
        melTime / 1000.0f
    );

    Serial.printf(
        "Total Log-Mel (49 frames): %.3f ms\n",
        logTime / 1000.0f
    );

    Serial.printf(
        "Combined time: %.3f ms\n",
        (melTime + logTime) / 1000.0f
    );

    Serial.printf(
        "Mel buffer: %u bytes\n",
        (unsigned)sizeof(mel)
    );
}


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("Mel Filter Bank and Logarithm Test");
    Serial.println("==================================");

    int passed = 0;

    passed += runTest(
        "Silence",
        silence_power,
        silence_mel,
        silence_log_mel
    );

    passed += runTest(
        "Constant",
        constant_power,
        constant_mel,
        constant_log_mel
    );

    passed += runTest(
        "Single bin",
        single_bin_power,
        single_bin_mel,
        single_bin_log_mel
    );

    passed += runTest(
        "Random power",
        random_power_power,
        random_power_mel,
        random_power_log_mel
    );

    passed += runTest(
        "Small power",
        small_power_power,
        small_power_mel,
        small_power_log_mel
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
