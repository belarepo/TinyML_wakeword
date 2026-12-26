#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "test_vectors.h"


constexpr size_t TENSOR_ARENA_SIZE = 32 * 1024;

alignas(16) static uint8_t tensor_arena[
    TENSOR_ARENA_SIZE
];

const tflite::Model* model = nullptr;

tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

const char* CLASS_NAMES[] = {
    "yes",
    "unknown",
    "background"
};


void halt(const char* message) {
    Serial.println(message);

    while (true) {
        delay(1000);
    }
}


int argmax(const int8_t* values) {

    int best = 0;

    for (int i = 1; i < OUTPUT_SIZE; i++) {

        if (values[i] > values[best]) {
            best = i;
        }
    }

    return best;
}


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

    static tflite::MicroInterpreter static_interpreter(
        model,
        resolver,
        tensor_arena,
        TENSOR_ARENA_SIZE
    );

    interpreter = &static_interpreter;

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

    Serial.println("Model initialized successfully!");

    Serial.printf("Model size: %u bytes\n", g_model_len);

    Serial.printf(
        "Arena allocated: %u bytes\n",
        (unsigned)TENSOR_ARENA_SIZE
    );

    Serial.printf(
        "Arena used: %u bytes\n",
        (unsigned)interpreter->arena_used_bytes()
    );

    Serial.printf(
        "Input scale: %.9f\n",
        input->params.scale
    );

    Serial.printf(
        "Input zero-point: %d\n",
        input->params.zero_point
    );

    Serial.printf(
        "Output scale: %.9f\n",
        output->params.scale
    );

    Serial.printf(
        "Output zero-point: %d\n",
        output->params.zero_point
    );
}


void runTests() {

    int passed = 0;
    int exact = 0;
    int agreement = 0;

    uint64_t total_time = 0;

    Serial.println("\n--- INFERENCE TESTS ---");

    for (int i = 0; i < NUM_TESTS; i++) {

        const TestVector& test = test_vectors[i];

        memcpy(
            input->data.int8,
            test.input,
            INPUT_SIZE
        );

        uint32_t start = micros();

        TfLiteStatus status = interpreter->Invoke();

        uint32_t elapsed = micros() - start;

        if (status != kTfLiteOk) {
            halt("Inference failed!");
        }

        total_time += elapsed;

        int max_error = 0;

        Serial.printf("\nTest %d\n", i);

        Serial.printf(
            "Actual label: %s\n",
            CLASS_NAMES[test.label]
        );

        Serial.print("Expected: ");

        for (int j = 0; j < OUTPUT_SIZE; j++) {
            Serial.printf("%d ", test.expected[j]);
        }

        Serial.print("\nESP32:    ");

        for (int j = 0; j < OUTPUT_SIZE; j++) {

            int value = output->data.int8[j];

            Serial.printf("%d ", value);

            int error = abs(value - test.expected[j]);

            if (error > max_error) {
                max_error = error;
            }
        }

        int predicted = argmax(output->data.int8);
        int expected = argmax(test.expected);

        bool match = predicted == expected;

        if (match) agreement++;
        if (max_error == 0) exact++;

        bool success = match && max_error <= 1;

        if (success) passed++;

        Serial.printf(
            "\nPrediction: %s\n",
            CLASS_NAMES[predicted]
        );

        Serial.printf("Maximum error: %d\n", max_error);
        Serial.printf("Latency: %u us\n", elapsed);

        Serial.println(success ? "PASS" : "FAIL");
    }

    Serial.println("\n--- SUMMARY ---");

    Serial.printf("Passed: %d/%d\n", passed, NUM_TESTS);

    Serial.printf(
        "Exact output matches: %d/%d\n",
        exact, NUM_TESTS
    );

    Serial.printf(
        "Prediction agreement: %d/%d\n",
        agreement, NUM_TESTS
    );

    Serial.printf(
        "Average inference latency: %.3f ms\n",
        (double)total_time / NUM_TESTS / 1000.0
    );
}


void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial.println("\nESP32-S3 Wake Word Inference");
    Serial.println("============================");

    initializeModel();
    runTests();
}


void loop() {
    delay(1000);
}