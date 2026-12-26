#include <Arduino.h>
#include <math.h>

#include <WakeWordDSP.h>
#include "fft_test_data.h"

static float real[dsp::FFT_SIZE];
static float imag[dsp::FFT_SIZE];
static float power[dsp::FFT_BINS];

constexpr float FFT_TOLERANCE = 1e-4f;
constexpr float POWER_TOLERANCE = 1e-4f;

constexpr int BENCHMARK_RUNS = 49;


bool runTest(
    const char* name,
    const float* frame,
    const float* expectedReal,
    const float* expectedImag,
    const float* expectedPower
) {
    dsp::computeFFT(frame, real, imag);

    dsp::computePowerSpectrum(real, imag, power);

    float maxRealError = 0;
    float maxImagError = 0;
    float maxPowerError = 0;

    int peak = 0;
    int expectedPeak = 0;

    bool finite = true;

    for (int k = 0; k < dsp::FFT_BINS; k++) {

        finite &= isfinite(real[k]);
        finite &= isfinite(imag[k]);
        finite &= isfinite(power[k]);

        maxRealError = fmaxf(
            maxRealError,
            fabsf(real[k] - expectedReal[k])
        );

        maxImagError = fmaxf(
            maxImagError,
            fabsf(imag[k] - expectedImag[k])
        );

        maxPowerError = fmaxf(
            maxPowerError,
            fabsf(power[k] - expectedPower[k])
        );

        if (power[k] > power[peak]) {
            peak = k;
        }

        if (expectedPower[k] >
            expectedPower[expectedPeak]) {

            expectedPeak = k;
        }
    }

    // Allow tied or numerically indistinguishable peaks.
    bool peakPassed =
        expectedPower[expectedPeak]
        - expectedPower[peak] <= POWER_TOLERANCE;

    bool passed =
        finite &&
        maxRealError <= FFT_TOLERANCE &&
        maxImagError <= FFT_TOLERANCE &&
        maxPowerError <= POWER_TOLERANCE &&
        peakPassed;

    Serial.printf("\nTest: %s\n", name);

    Serial.printf(
        "Real error: %.9e\n", maxRealError
    );

    Serial.printf(
        "Imag error: %.9e\n", maxImagError
    );

    Serial.printf(
        "Power error: %.9e\n", maxPowerError
    );

    Serial.printf("Peak bin: %d\n", peak);

    Serial.printf(
        "Peak frequency: %.2f Hz\n",
        peak * 16000.0f / dsp::FFT_SIZE
    );

    Serial.printf(
        "Result: %s\n", passed ? "PASS" : "FAIL"
    );

    return passed;
}


void benchmark() {

    uint32_t fftTime = 0;
    uint32_t powerTime = 0;

    for (int i = 0; i < BENCHMARK_RUNS; i++) {

        uint32_t start = micros();

        dsp::computeFFT(noise_frame, real, imag);

        fftTime += micros() - start;

        start = micros();

        dsp::computePowerSpectrum(real, imag, power);

        powerTime += micros() - start;
    }

    Serial.println("\n--- PERFORMANCE ---");

    Serial.printf(
        "Average FFT: %.2f us\n",
        (float)fftTime / BENCHMARK_RUNS
    );

    Serial.printf(
        "Average power spectrum: %.2f us\n",
        (float)powerTime / BENCHMARK_RUNS
    );

    Serial.printf(
        "Total FFT time (49 frames): %.3f ms\n",
        fftTime / 1000.0f
    );

    Serial.printf(
        "Total power time (49 frames): %.3f ms\n",
        powerTime / 1000.0f
    );

    Serial.printf(
        "Combined time: %.3f ms\n",
        (fftTime + powerTime) / 1000.0f
    );
}


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("FFT and Power Spectrum Test");
    Serial.println("===========================");

    uint32_t start = micros();

    dsp::initializeFFT();

    Serial.printf(
        "FFT initialization: %u us\n",
        micros() - start
    );

    int passed = 0;

    passed += runTest(
        "Silence", silence_frame,
        silence_real, silence_imag, silence_power
    );

    passed += runTest(
        "Impulse", impulse_frame,
        impulse_real, impulse_imag, impulse_power
    );

    passed += runTest(
        "Sine", sine_frame,
        sine_real, sine_imag, sine_power
    );

    passed += runTest(
        "Mixed", mixed_frame,
        mixed_real, mixed_imag, mixed_power
    );

    passed += runTest(
        "Noise", noise_frame,
        noise_real, noise_imag, noise_power
    );

    benchmark();

    Serial.println("\n--- SUMMARY ---");

    Serial.printf("Passed: %d/5\n", passed);

    Serial.printf(
        "Final verification: %s\n",
        passed == 5 ? "PASS" : "FAIL"
    );
}


void loop() {
    delay(1000);
}