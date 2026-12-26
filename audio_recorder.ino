#include <ESP_I2S.h>

#define I2S_SCK 8
#define I2S_WS  9
#define I2S_SD  4

#define SAMPLE_RATE 16000
#define BUFFER_SIZE 256
#define RECORD_SECONDS 3

#define TOTAL_SAMPLES (SAMPLE_RATE * RECORD_SECONDS)

I2SClass I2S;

int32_t rawSamples[BUFFER_SIZE * 2];
int16_t pcmSamples[BUFFER_SIZE];

void setup() {
    Serial.begin(115200);

    I2S.setPins(I2S_SCK, I2S_WS, -1, I2S_SD);

    if (!I2S.begin(
        I2S_MODE_STD,
        SAMPLE_RATE,
        I2S_DATA_BIT_WIDTH_32BIT,
        I2S_SLOT_MODE_STEREO
    )) {
        Serial.println("I2S initialization failed!");

        while (true) {
            delay(1000);
        }
    }
}

void recordAudio() {

    int samplesSent = 0;

    // Inform Python about the recording size
    Serial.print("PCM ");
    Serial.println(TOTAL_SAMPLES);

    while (samplesSent < TOTAL_SAMPLES) {

        size_t bytesRead = I2S.readBytes(
            (char *)rawSamples,
            sizeof(rawSamples)
        );

        int frames = bytesRead / (2 * sizeof(int32_t));

        if (frames == 0) {
            continue;
        }

        int remaining = TOTAL_SAMPLES - samplesSent;

        if (frames > remaining) {
            frames = remaining;
        }

        // Extract the left channel
        for (int i = 0; i < frames; i++) {
            pcmSamples[i] = rawSamples[2 * i] >> 16;
        }

        // Transmit binary PCM data
        size_t totalBytes = frames * sizeof(int16_t);
        size_t written = 0;
        unsigned long lastProgress = millis();

        while (written < totalBytes) {
            size_t n = Serial.write(
                ((uint8_t *)pcmSamples) + written,
                totalBytes - written
            );

            if (n > 0) {
                written += n;
                lastProgress = millis();
            } else {
                if (millis() - lastProgress > 2000) {
                    return;
                }
                delay(1);
            }
        }

        samplesSent += frames;
    }
}

void loop() {

    if (Serial.available()) {

        char command = Serial.read();

        if (command == 'R') {
            recordAudio();
        }

    } else {

        // Drain old microphone data while idle
        I2S.readBytes(
            (char *)rawSamples,
            sizeof(rawSamples)
        );
    }
}