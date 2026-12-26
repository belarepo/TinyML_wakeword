#include "mfcc.h"

namespace dsp {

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

}