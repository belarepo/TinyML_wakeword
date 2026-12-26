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

}