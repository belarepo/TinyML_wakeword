#include <Arduino.h>
#include <WakeWordDSP.h>
#include <Chirale_TensorFlowLite.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "pipeline_data.h"
#include "pipeline_model.h"


constexpr int FEATURES = 49 * 13;
constexpr int ARENA_SIZE = 32 * 1024;

alignas(16) static uint8_t arena[ARENA_SIZE];

static float raw[FEATURES];
static float normalized[FEATURES];

tflite::MicroInterpreter* interpreter;

TfLiteTensor* input;
TfLiteTensor* output;

const char* classes[] = {
    "yes", "unknown", "background"
};


void halt(const char* message) {
    Serial.println(message);

    while (true) {
        delay(1000);
    }
}


int argmax(const int8_t* values) {

    int best = 0;

    for (int i = 1; i < 3; i++) {
        if (values[i] > values[best]) {
            best = i;
        }
    }

    return best;
}


void initializeModel() {

    const tflite::Model* model =
        tflite::GetModel(g_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        halt("Schema mismatch");
    }

    static tflite::MicroMutableOpResolver<4> resolver;

    if (
        resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddMean() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk
    ) {
        halt("Operator registration failed");
    }

    static tflite::MicroInterpreter instance(
        model,
        resolver,
        arena,
        ARENA_SIZE
    );

    interpreter = &instance;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        halt("Tensor allocation failed");
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    if (
        input->type != kTfLiteInt8 ||
        output->type != kTfLiteInt8 ||
        input->bytes != FEATURES ||
        output->bytes != 3
    ) {
        halt("Unexpected tensor configuration");
    }

    dsp::initializeFFT();

    Serial.printf(
        "Arena used: %u bytes\n",
        (unsigned)interpreter->arena_used_bytes()
    );
}


bool runTest(
    const char* name,
    const int16_t* audio,
    const float* expectedRaw,
    const float* expectedNormalized,
    const int8_t* expectedInput,
    const int8_t* expectedOutput
) {
    Serial.printf("\n--- %s ---\n", name);

    bool success = dsp::processAudio(
        audio,
        input->data.int8,
        input->params.scale,
        input->params.zero_point,
        raw,
        normalized
    );

    if (!success) {
        Serial.println("DSP failed");
        return false;
    }

    float rawError = 0.0f;
    float normError = 0.0f;

    int inputError = 0;
    int mismatches = 0;

    for (int i = 0; i < FEATURES; i++) {

        if (!isfinite(raw[i]) ||
            !isfinite(normalized[i])) {
            return false;
        }

        rawError = fmaxf(
            rawError,
            fabsf(raw[i] - expectedRaw[i])
        );

        normError = fmaxf(
            normError,
            fabsf(normalized[i] - expectedNormalized[i])
        );

        int error = abs(
            (int)input->data.int8[i]
            - (int)expectedInput[i]
        );

        if (error > inputError) {
            inputError = error;
        }

        if (error != 0) {
            mismatches++;
        }
    }

    if (interpreter->Invoke() != kTfLiteOk) {
        halt("Inference failed");
    }

    int outputError = 0;

    for (int i = 0; i < 3; i++) {

        int error = abs(
            (int)output->data.int8[i]
            - (int)expectedOutput[i]
        );

        if (error > outputError) {
            outputError = error;
        }
    }

    int predicted = argmax(output->data.int8);
    int expected = argmax(expectedOutput);

    float agreement =
        100.0f * (FEATURES - mismatches) / FEATURES;

    Serial.printf(
        "Raw MFCC error: %.9e\n", rawError
    );

    Serial.printf(
        "Normalized error: %.9e\n", normError
    );

    Serial.printf(
        "INT8 agreement: %.4f%%\n", agreement
    );

    Serial.printf(
        "INT8 mismatches: %d/637\n", mismatches
    );

    Serial.printf(
        "Maximum input error: %d\n", inputError
    );

    Serial.printf(
        "Python logits: [%d, %d, %d]\n",
        expectedOutput[0],
        expectedOutput[1],
        expectedOutput[2]
    );

    Serial.printf(
        "ESP32 logits: [%d, %d, %d]\n",
        output->data.int8[0],
        output->data.int8[1],
        output->data.int8[2]
    );

    Serial.printf(
        "Maximum output error: %d\n", outputError
    );

    Serial.printf(
        "Python prediction: %s\n", classes[expected]
    );

    Serial.printf(
        "ESP32 prediction: %s\n", classes[predicted]
    );

    bool passed =
        rawError <= 1e-3f &&
        normError <= 1e-3f &&
        agreement >= 99.9f &&
        inputError <= 1 &&
        outputError <= 1 &&
        predicted == expected;

    Serial.println(passed ? "PASS" : "FAIL");

    return passed;
}


void benchmark() {

    constexpr int RUNS = 20;

    uint64_t dspTime = 0;
    uint64_t inferenceTime = 0;

    uint32_t minimum = UINT32_MAX;
    uint32_t maximum = 0;

    for (int i = 0; i < RUNS; i++) {

        uint32_t start = micros();

        bool success = dsp::processAudio(
            yes_audio,
            input->data.int8,
            input->params.scale,
            input->params.zero_point
        );

        if (!success) {
            halt("Benchmark DSP failed");
        }

        uint32_t middle = micros();

        if (interpreter->Invoke() != kTfLiteOk) {
            halt("Benchmark inference failed");
        }

        uint32_t end = micros();

        dspTime += middle - start;
        inferenceTime += end - middle;

        uint32_t elapsed = end - start;

        if (elapsed < minimum) minimum = elapsed;
        if (elapsed > maximum) maximum = elapsed;

        delay(1);
    }

    Serial.println("\n--- PERFORMANCE ---");

    Serial.printf(
        "Average DSP: %.3f ms\n",
        (double)dspTime / RUNS / 1000.0
    );

    Serial.printf(
        "Average inference: %.3f ms\n",
        (double)inferenceTime / RUNS / 1000.0
    );

    Serial.printf(
        "Average total: %.3f ms\n",
        (double)(dspTime + inferenceTime)
        / RUNS / 1000.0
    );

    Serial.printf(
        "Minimum total: %.3f ms\n",
        minimum / 1000.0f
    );

    Serial.printf(
        "Maximum total: %.3f ms\n",
        maximum / 1000.0f
    );

    Serial.printf(
        "Free heap: %u bytes\n",
        (unsigned)ESP.getFreeHeap()
    );
}


#define RUN_TEST(name) runTest( \
    #name, name##_audio, name##_raw, \
    name##_normalized, name##_quantized, \
    name##_logits)


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("End-to-End Pipeline Verification");
    Serial.println("================================");

    initializeModel();

    int passed = 0;

    passed += RUN_TEST(yes);
    passed += RUN_TEST(unknown);
    passed += RUN_TEST(background);

    benchmark();

    Serial.println("\n--- SUMMARY ---");

    Serial.printf("Passed: %d/3\n", passed);

    Serial.println(
        passed == 3 ? "PASS" : "FAIL"
    );
}


void loop() {
    delay(1000);
}