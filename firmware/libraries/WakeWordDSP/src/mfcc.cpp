#include "mfcc.h"
#include <math.h>
#include <string.h>

namespace dsp {

constexpr float PI_F = 3.14159265358979323846f;

static float twiddleReal[FFT_SIZE / 2];
static float twiddleImag[FFT_SIZE / 2];

static bool fftInitialized = false;


bool extractFrame(
    const int16_t* audio,
    int frameIndex,
    float* frame
) {
    if (
        audio == nullptr ||
        frame == nullptr ||
        frameIndex < 0 ||
        frameIndex >= NUM_FRAMES
    ) {
        return false;
    }

    const int start = frameIndex * FRAME_STEP;

    for (int i = 0; i < FRAME_LENGTH; i++) {
        frame[i] = audio[start + i] / 32768.0f;
    }

    return true;
}


void applyHannWindow(float* frame) {

    for (int i = 0; i < FRAME_LENGTH; i++) {
        frame[i] *= HANN_WINDOW[i];
    }
}


void initializeFFT() {

    if (fftInitialized) {
        return;
    }

    for (int k = 0; k < FFT_SIZE / 2; k++) {

        float angle =
            -2.0f * PI_F * k / FFT_SIZE;

        twiddleReal[k] = cosf(angle);
        twiddleImag[k] = sinf(angle);
    }

    fftInitialized = true;
}


void computeFFT(
    const float* frame,
    float* real,
    float* imag
) {
    initializeFFT();

    // Copy input and apply zero padding
    for (int i = 0; i < FFT_SIZE; i++) {

        real[i] =
            i < FRAME_LENGTH ? frame[i] : 0.0f;

        imag[i] = 0.0f;
    }

    // Bit-reversal permutation
    for (int i = 1, j = 0; i < FFT_SIZE; i++) {

        int bit = FFT_SIZE >> 1;

        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }

        j ^= bit;

        if (i < j) {

            float temp = real[i];
            real[i] = real[j];
            real[j] = temp;

            temp = imag[i];
            imag[i] = imag[j];
            imag[j] = temp;
        }
    }

    // Radix-2 butterfly operations
    for (int length = 2;
         length <= FFT_SIZE;
         length <<= 1) {

        int half = length / 2;
        int step = FFT_SIZE / length;

        for (int start = 0;
             start < FFT_SIZE;
             start += length) {

            for (int j = 0; j < half; j++) {

                int k = j * step;

                int u = start + j;
                int v = u + half;

                float wr = twiddleReal[k];
                float wi = twiddleImag[k];

                float tr =
                    wr * real[v] - wi * imag[v];

                float ti =
                    wr * imag[v] + wi * real[v];

                real[v] = real[u] - tr;
                imag[v] = imag[u] - ti;

                real[u] += tr;
                imag[u] += ti;
            }
        }
    }
}


void computePowerSpectrum(
    const float* real,
    const float* imag,
    float* power
) {
    for (int k = 0; k < FFT_BINS; k++) {

        power[k] = (
            real[k] * real[k] +
            imag[k] * imag[k]
        ) / FFT_SIZE;
    }
}

void computeMelEnergies(
    const float* power,
    float* mel
) {
    for (int m = 0; m < NUM_MEL_FILTERS; m++) {

        const int start = MEL_STARTS[m];

        const int begin = MEL_OFFSETS[m];
        const int end = MEL_OFFSETS[m + 1];

        const float* spectrum = power + start;

        const float* weights =
            MEL_COEFFICIENTS + begin;

        const int count = end - begin;

        float energy = 0.0f;

        for (int i = 0; i < count; i++) {
            energy += spectrum[i] * weights[i];
        }

        mel[m] = energy;
    }
}


void computeLogMel(float* mel) {

    for (int m = 0; m < NUM_MEL_FILTERS; m++) {

        mel[m] = logf(
            fmaxf(mel[m], LOG_EPSILON)
        );
    }
}

void computeDCT(
    const float* logMel,
    float* mfcc
) {
    for (int k = 0; k < NUM_MFCC; k++) {

        float sum = 0.0f;

        for (int m = 0; m < NUM_MEL_FILTERS; m++) {
            sum += DCT_MATRIX[k][m] * logMel[m];
        }

        mfcc[k] = sum;
    }
}


void extractMFCC(
    const float* power,
    float* mfcc
) {
    float mel[NUM_MEL_FILTERS];

    computeMelEnergies(power, mel);
    computeLogMel(mel);
    computeDCT(mel, mfcc);
}

void normalizeMFCC(float* mfcc) {

    for (int i = 0; i < NUM_MFCC; i++) {

        mfcc[i] =
            mfcc[i] * NORMALIZATION_SCALE[i]
            + NORMALIZATION_OFFSET[i];
    }
}


int8_t quantizeValue(
    float value,
    float scale,
    int zeroPoint
) {
    float q = nearbyintf(value / scale) + zeroPoint;

    if (q > 127.0f) {
        return 127;
    }

    if (q < -128.0f) {
        return -128;
    }

    return static_cast<int8_t>(q);
}


void quantizeMFCC(
    const float* mfcc,
    int8_t* output,
    float scale,
    int zeroPoint
) {
    for (int i = 0; i < NUM_MFCC; i++) {

        output[i] = quantizeValue(
            mfcc[i],
            scale,
            zeroPoint
        );
    }
}

static int8_t featureCache[FEATURE_COUNT];

static bool cacheValid = false;
static float cachedScale = 0.0f;
static int cachedZeroPoint = 0;


static bool processFrames(
    const int16_t* audio,
    int8_t* output,
    float inputScale,
    int inputZeroPoint,
    int firstFrame,
    float* rawMFCC,
    float* normalizedMFCC
) {
    if (
        audio == nullptr ||
        output == nullptr ||
        !isfinite(inputScale) ||
        inputScale <= 0.0f ||
        firstFrame < 0 ||
        firstFrame >= NUM_FRAMES
    ) {
        return false;
    }

    static float frame[FRAME_LENGTH];
    static float real[FFT_SIZE];
    static float imag[FFT_SIZE];
    static float power[FFT_BINS];
    static float mfcc[NUM_MFCC];

    for (int f = firstFrame; f < NUM_FRAMES; f++) {

        if (!extractFrame(audio, f, frame)) {
            return false;
        }

        applyHannWindow(frame);

        computeFFT(frame, real, imag);

        computePowerSpectrum(real, imag, power);

        extractMFCC(power, mfcc);

        int offset = f * NUM_MFCC;

        if (rawMFCC != nullptr) {
            for (int i = 0; i < NUM_MFCC; i++) {
                rawMFCC[offset + i] = mfcc[i];
            }
        }

        normalizeMFCC(mfcc);

        for (int i = 0; i < NUM_MFCC; i++) {

            if (!isfinite(mfcc[i])) {
                return false;
            }

            if (normalizedMFCC != nullptr) {
                normalizedMFCC[offset + i] = mfcc[i];
            }
        }

        quantizeMFCC(
            mfcc,
            output + offset,
            inputScale,
            inputZeroPoint
        );
    }

    return true;
}


bool processAudio(
    const int16_t* audio,
    int8_t* output,
    float inputScale,
    int inputZeroPoint,
    float* rawMFCC,
    float* normalizedMFCC
) {
    return processFrames(
        audio,
        output,
        inputScale,
        inputZeroPoint,
        0,
        rawMFCC,
        normalizedMFCC
    );
}


void resetIncrementalMFCC() {

    cacheValid = false;
}


bool processAudioIncremental(
    const int16_t* audio,
    int8_t* output,
    float inputScale,
    int inputZeroPoint
) {
    if (
        audio == nullptr ||
        output == nullptr ||
        !isfinite(inputScale) ||
        inputScale <= 0.0f
    ) {
        resetIncrementalMFCC();
        return false;
    }

    if (
        cachedScale != inputScale ||
        cachedZeroPoint != inputZeroPoint
    ) {
        cacheValid = false;
    }

    int firstFrame = 0;

    if (cacheValid) {

        // Retain the most recent 44 frames.

        memmove(
            featureCache,
            featureCache + NEW_FRAMES * NUM_MFCC,
            REUSED_FRAMES * NUM_MFCC * sizeof(int8_t)
        );

        firstFrame = REUSED_FRAMES;
    }

    bool success = processFrames(
        audio,
        featureCache,
        inputScale,
        inputZeroPoint,
        firstFrame,
        nullptr,
        nullptr
    );

    if (!success) {
        cacheValid = false;
        return false;
    }

    memcpy(
        output,
        featureCache,
        sizeof(featureCache)
    );

    cachedScale = inputScale;
    cachedZeroPoint = inputZeroPoint;
    cacheValid = true;

    return true;
}

}