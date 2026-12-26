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

}