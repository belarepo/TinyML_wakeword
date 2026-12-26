#pragma once

#include <stdint.h>
#include "dsp_constants.h"

namespace dsp {

bool extractFrame(
    const int16_t* audio,
    int frameIndex,
    float* frame
);

void applyHannWindow(float* frame);

void initializeFFT();

void computeFFT(
    const float* frame,
    float* real,
    float* imag
);

void computePowerSpectrum(
    const float* real,
    const float* imag,
    float* power
);

void computeMelEnergies(
    const float* power,
    float* mel
);

void computeLogMel(float* mel);

void computeDCT(
    const float* logMel,
    float* mfcc
);

void extractMFCC(
    const float* power,
    float* mfcc
);

void normalizeMFCC(float* mfcc);

int8_t quantizeValue(
    float value,
    float scale,
    int zeroPoint
);

void quantizeMFCC(
    const float* mfcc,
    int8_t* output,
    float scale,
    int zeroPoint
);

bool processAudio(
    const int16_t* audio,
    int8_t* output,
    float inputScale,
    int inputZeroPoint,
    float* rawMFCC = nullptr,
    float* normalizedMFCC = nullptr
);

}