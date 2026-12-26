#include <Arduino.h>
#include <WakeWordDSP.h>
#include <math.h>

#include "quantization_test_data.h"


static float mfcc[dsp::NUM_MFCC];

static int8_t quantized[dsp::NUM_MFCC];

constexpr float TOLERANCE = 1e-5f;
constexpr int RUNS = 49;


bool runTest(
    const char* name,
    const float* raw,
    const float* expectedNormalized,
    const int8_t* expectedQuantized
) {
    memcpy(mfcc, raw, sizeof(mfcc));

    dsp::normalizeMFCC(mfcc);

    float maxError = 0.0f;
    bool valid = true;

    for (int i = 0; i < dsp::NUM_MFCC; i++) {

        float error = fabsf(
            mfcc[i] - expectedNormalized[i]
        );

        maxError = fmaxf(maxError, error);

        valid &= isfinite(mfcc[i]);

        valid &= error <= (
            TOLERANCE
            + 1e-6f * fabsf(expectedNormalized[i])
        );
    }

    if (!valid) {
        Serial.printf("%s normalization FAIL\n", name);
        return false;
    }

    dsp::quantizeMFCC(
        mfcc,
        quantized,
        INPUT_SCALE,
        INPUT_ZERO_POINT
    );

    int mismatches = 0;
    int maxQuantError = 0;

    for (int i = 0; i < dsp::NUM_MFCC; i++) {

        int error = abs(
            (int)quantized[i]
            - (int)expectedQuantized[i]
        );

        if (error != 0) {
            mismatches++;
        }

        if (error > maxQuantError) {
            maxQuantError = error;
        }
    }

    bool passed = valid && mismatches == 0;

    Serial.printf("\nTest: %s\n", name);

    Serial.printf(
        "Normalization error: %.9e\n",
        maxError
    );

    Serial.printf(
        "Quantization error: %d\n",
        maxQuantError
    );

    Serial.printf(
        "Exact matches: %d/13\n",
        dsp::NUM_MFCC - mismatches
    );

    Serial.println(passed ? "PASS" : "FAIL");

    return passed;
}


void benchmark() {

    uint32_t normalizationTime = 0;
    uint32_t quantizationTime = 0;

    for (int i = 0; i < RUNS; i++) {

        memcpy(mfcc, random_input_raw, sizeof(mfcc));

        uint32_t start = micros();

        dsp::normalizeMFCC(mfcc);

        normalizationTime += micros() - start;

        start = micros();

        dsp::quantizeMFCC(
            mfcc,
            quantized,
            INPUT_SCALE,
            INPUT_ZERO_POINT
        );

        quantizationTime += micros() - start;
    }

    Serial.println("\n--- PERFORMANCE ---");

    Serial.printf(
        "Normalization (49 frames): %u us\n",
        normalizationTime
    );

    Serial.printf(
        "Quantization (49 frames): %u us\n",
        quantizationTime
    );

    Serial.printf(
        "Combined time: %.3f ms\n",
        (normalizationTime + quantizationTime)
        / 1000.0f
    );

    Serial.printf(
        "FP32 frame buffer: %u bytes\n",
        (unsigned)sizeof(mfcc)
    );

    Serial.printf(
        "INT8 frame buffer: %u bytes\n",
        (unsigned)sizeof(quantized)
    );
}


#define RUN_TEST(name) \
    runTest(#name, name##_raw, \
            name##_normalized, name##_quantized)


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("MFCC Normalization and INT8 Test");
    Serial.println("================================");

    Serial.printf(
        "Input scale: %.9f\n",
        INPUT_SCALE
    );

    Serial.printf(
        "Zero point: %d\n",
        INPUT_ZERO_POINT
    );

    int passed = 0;

    passed += RUN_TEST(zero);
    passed += RUN_TEST(silence);
    passed += RUN_TEST(positive);
    passed += RUN_TEST(negative);
    passed += RUN_TEST(random_input);
    passed += RUN_TEST(yes);
    passed += RUN_TEST(unknown);
    passed += RUN_TEST(background);

    benchmark();

    Serial.println("\n--- SUMMARY ---");

    Serial.printf("Passed: %d/8\n", passed);

    Serial.println(
        passed == 8 ? "PASS" : "FAIL"
    );
}


void loop() {
    delay(1000);
}