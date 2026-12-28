#include <Arduino.h>
#include <ESP_I2S.h>
#include <WakeWordDSP.h>
#include <Chirale_TensorFlowLite.h>

#include <math.h>
#include <string.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"


// ==========================================
// Hardware configuration
// ==========================================

constexpr int I2S_SCK = 8;
constexpr int I2S_WS  = 9;
constexpr int I2S_SD  = 4;

constexpr int READ_FRAMES = 256;

I2SClass I2S;

// ==========================================
// RGB LED configuration
// ==========================================

constexpr int RGB_LED_PIN = 48;
constexpr uint8_t LED_BRIGHTNESS = 64;
constexpr uint32_t LED_DURATION_MS = 1000;

static bool ledActive = false;
static uint32_t ledStartTime = 0;

// ==========================================
// Detection configuration
// ==========================================

constexpr float CONFIDENCE_THRESHOLD = 0.90f;
constexpr int REQUIRED_DETECTIONS = 2;

constexpr uint32_t COOLDOWN_MS = 1000;

constexpr int INPUT_SIZE = 637;
constexpr int OUTPUT_SIZE = 3;

constexpr size_t TENSOR_ARENA_SIZE = 4096;

constexpr bool DEBUG_OUTPUT = true;


// ==========================================
// Audio buffers
// ==========================================

static int32_t rawSamples[READ_FRAMES * 2];

static int16_t audio[dsp::NUM_SAMPLES];

static bool audioReady = false;


// ==========================================
// TensorFlow Lite Micro
// ==========================================

alignas(16) static uint8_t tensor_arena[
    TENSOR_ARENA_SIZE
];

const tflite::Model* model = nullptr;

tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;


// ==========================================
// Detection state
// ==========================================

static int consecutiveDetections = 0;

static uint32_t lastDetection = 0;

static bool hasDetected = false;

static uint32_t detectionCount = 0;

static uint32_t inferenceCount = 0;


// ==========================================
// Error handling
// ==========================================

void halt(const char* message) {

    Serial.println(message);

    while (true) {
        delay(1000);
    }
}


// ==========================================
// Microphone initialization
// ==========================================

void initializeMicrophone() {

    I2S.setPins(
        I2S_SCK,
        I2S_WS,
        -1,
        I2S_SD
    );

    if (!I2S.begin(
        I2S_MODE_STD,
        dsp::SAMPLE_RATE,
        I2S_DATA_BIT_WIDTH_32BIT,
        I2S_SLOT_MODE_STEREO
    )) {
        halt("I2S initialization failed!");
    }

    Serial.println("Microphone initialized!");
}


// ==========================================
// Model initialization
// ==========================================

void initializeModel() {

    model = tflite::GetModel(g_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        halt("Model schema mismatch!");
    }

    static tflite::MicroMutableOpResolver<4> resolver;

    if (
        resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddMean() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk
    ) {
        halt("Operator registration failed!");
    }

    static tflite::MicroInterpreter instance(
        model,
        resolver,
        tensor_arena,
        TENSOR_ARENA_SIZE
    );

    interpreter = &instance;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        halt("Tensor allocation failed!");
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    if (
        input->type != kTfLiteInt8 ||
        output->type != kTfLiteInt8
    ) {
        halt("Unexpected tensor type!");
    }

    if (
        input->bytes != INPUT_SIZE ||
        output->bytes != OUTPUT_SIZE
    ) {
        halt("Unexpected tensor size!");
    }

    Serial.println("Model initialized!");

    Serial.printf(
        "Model size: %u bytes\n",
        g_model_len
    );

    Serial.printf(
        "Arena used: %u bytes\n",
        (unsigned)interpreter->arena_used_bytes()
    );
}


// ==========================================
// Audio acquisition
// ==========================================

bool readAudio(int16_t* destination, int count) {

    int received = 0;

    while (received < count) {

        int remaining = count - received;

        int requested =
            remaining < READ_FRAMES
            ? remaining
            : READ_FRAMES;

        size_t requestedBytes =
            requested * 2 * sizeof(int32_t);

        size_t bytesRead = I2S.readBytes(
            (char*)rawSamples,
            requestedBytes
        );

        if (
            bytesRead == 0 ||
            bytesRead > requestedBytes ||
            bytesRead % 8 != 0
        ) {
            return false;
        }

        int frames = bytesRead / 8;

        for (int i = 0; i < frames; i++) {

            // Original verified PCM16 conversion

            int32_t sample = rawSamples[2 * i] >> 16;

            sample *= 4;

            destination[received + i] =
            (int16_t)constrain(sample, -32768, 32767);

        }

        received += frames;
    }

    return true;
}


// ==========================================
// Sliding audio window
// ==========================================

bool updateAudioWindow() {

    if (!audioReady) {

        if (!readAudio(audio, dsp::NUM_SAMPLES)) {
            return false;
        }

        dsp::resetIncrementalMFCC();

        audioReady = true;

        return true;
    }

    constexpr int retained =
        dsp::NUM_SAMPLES - dsp::INFERENCE_STEP;

    memmove(
        audio,
        audio + dsp::INFERENCE_STEP,
        retained * sizeof(int16_t)
    );

    return readAudio(
        audio + retained,
        dsp::INFERENCE_STEP
    );
}


// ==========================================
// Softmax classification
// ==========================================

void computeProbabilities(float* probabilities) {

    float maximum = -INFINITY;

    for (int i = 0; i < OUTPUT_SIZE; i++) {

        probabilities[i] = (
            (int)output->data.int8[i]
            - output->params.zero_point
        ) * output->params.scale;

        maximum = fmaxf(
            maximum,
            probabilities[i]
        );
    }

    float sum = 0.0f;

    for (int i = 0; i < OUTPUT_SIZE; i++) {

        probabilities[i] = expf(
            probabilities[i] - maximum
        );

        sum += probabilities[i];
    }

    for (int i = 0; i < OUTPUT_SIZE; i++) {

        probabilities[i] /= sum;
    }
}


// ==========================================
// Wake-word decision
// ==========================================

void activateLED() {

    rgbLedWrite(RGB_LED_PIN, 0, LED_BRIGHTNESS, 0);

    ledStartTime = millis();
    ledActive = true;
}


void updateLED() {

    if (ledActive &&
        millis() - ledStartTime >= LED_DURATION_MS) {

        rgbLedWrite(RGB_LED_PIN, 0, 0, 0);

        ledActive = false;
    }
}

void handleDetection(float confidence) {

    if (confidence >= CONFIDENCE_THRESHOLD) {
        consecutiveDetections++;
    } else {
        consecutiveDetections = 0;
    }

    if (consecutiveDetections >= REQUIRED_DETECTIONS) {

        uint32_t now = millis();

        if (!hasDetected ||
            now - lastDetection >= COOLDOWN_MS) {

            detectionCount++;

            lastDetection = now;
            hasDetected = true;

            activateLED();

            Serial.println();
            Serial.println("******************************");
            Serial.println("     WAKE WORD DETECTED!");
            Serial.println("            YES");
            Serial.println("******************************");

            Serial.printf(
                "Confidence: %.2f%%\n",
                confidence * 100.0f
            );

            Serial.printf(
                "Detection count: %lu\n",
                (unsigned long)detectionCount
            );

            Serial.println("LED: GREEN");
        }

        consecutiveDetections = 0;
    }
}

// ==========================================
// Audio level monitoring
// ==========================================

float calculateRMS() {

    float sum = 0.0f;

    int start =
        dsp::NUM_SAMPLES - dsp::INFERENCE_STEP;

    for (int i = start; i < dsp::NUM_SAMPLES; i++) {

        float sample = audio[i] / 32768.0f;

        sum += sample * sample;
    }

    return sqrtf(sum / dsp::INFERENCE_STEP);
}


// ==========================================
// Setup
// ==========================================

void setup() {

    Serial.begin(115200);
    delay(2000);

    // Initialize RGB LED in OFF state
    rgbLedWrite(RGB_LED_PIN, 0, 0, 0);

    Serial.println();
    Serial.println("ESP32-S3 LIVE WAKE WORD DETECTOR");
    Serial.println("================================");

    initializeModel();

    dsp::initializeFFT();
    dsp::resetIncrementalMFCC();

    initializeMicrophone();

    Serial.printf(
        "Free heap: %u bytes\n",
        (unsigned)ESP.getFreeHeap()
    );

    Serial.printf(
        "Threshold: %.2f\n",
        CONFIDENCE_THRESHOLD
    );

    Serial.println("Listening for YES...");
}


// ==========================================
// Continuous inference
// ==========================================

void loop() {

    updateLED();

    if (!updateAudioWindow()) {

        Serial.println("Audio acquisition failed!");

        audioReady = false;
        consecutiveDetections = 0;

        dsp::resetIncrementalMFCC();

        delay(10);
        return;
    }

    uint32_t start = micros();

    bool success = dsp::processAudioIncremental(
        audio,
        input->data.int8,
        input->params.scale,
        input->params.zero_point
    );

    if (!success) {

        Serial.println("DSP processing failed!");

        audioReady = false;
        consecutiveDetections = 0;

        dsp::resetIncrementalMFCC();

        return;
    }

    if (interpreter->Invoke() != kTfLiteOk) {

        halt("Inference failed!");
    }

    float probabilities[OUTPUT_SIZE];

    computeProbabilities(probabilities);

    uint32_t elapsed = micros() - start;

    inferenceCount++;

    if (DEBUG_OUTPUT) {

        float rms = calculateRMS();

        Serial.printf(
            "YES: %5.1f%% | UNK: %5.1f%% | "
            "BG: %5.1f%% | RMS: %.5f | %.2f ms\n",
            probabilities[0] * 100.0f,
            probabilities[1] * 100.0f,
            probabilities[2] * 100.0f,
            rms,
            elapsed / 1000.0f
        );
    }

    handleDetection(probabilities[0]);
}