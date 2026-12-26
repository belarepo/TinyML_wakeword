
from dataclasses import dataclass, asdict
import json

from scripts.project_paths import RESULTS_DIR


# ==========================================
# Hardware configuration
# ==========================================

@dataclass(frozen=True)
class HardwareConfig:

    target: str = "ESP32-S3"
    microphone: str = "INMP441"

    cpu_frequency_mhz: int = 240
    nominal_sram_bytes: int = 512 * 1024

    requires_psram: bool = False


# ==========================================
# Audio configuration
# ==========================================

@dataclass(frozen=True)
class AudioConfig:

    sample_rate: int = 16000
    duration_ms: int = 1000
    sample_bytes: int = 2

    frame_duration_ms: int = 30
    frame_step_ms: int = 20

    fft_size: int = 512
    num_mel_filters: int = 40
    num_mfcc: int = 13

    @property
    def num_samples(self):

        return (
            self.sample_rate
            * self.duration_ms
            // 1000
        )

    @property
    def frame_length(self):

        return (
            self.sample_rate
            * self.frame_duration_ms
            // 1000
        )

    @property
    def frame_step(self):

        return (
            self.sample_rate
            * self.frame_step_ms
            // 1000
        )

    @property
    def num_frames(self):

        return 1 + (
            self.num_samples
            - self.frame_length
        ) // self.frame_step

    @property
    def input_shape(self):

        return (
            self.num_frames,
            self.num_mfcc,
            1
        )

    @property
    def audio_buffer_bytes(self):

        return (
            self.num_samples
            * self.sample_bytes
        )


# ==========================================
# Classification configuration
# ==========================================

@dataclass(frozen=True)
class ClassificationConfig:

    classes: tuple = (
        "yes",
        "unknown",
        "background"
    )

    wake_word: str = "yes"

    training_dtype: str = "float32"
    deployment_dtype: str = "int8"

    batch_size: int = 1

    @property
    def num_classes(self):

        return len(self.classes)

    @property
    def class_to_id(self):

        return {
            name: index
            for index, name
            in enumerate(self.classes)
        }


# ==========================================
# Timing requirements
# ==========================================

@dataclass(frozen=True)
class TimingBudget:

    inference_interval_ms: int = 100

    preferred_mfcc_ms: int = 25
    maximum_mfcc_ms: int = 40

    preferred_normalization_ms: int = 2
    maximum_normalization_ms: int = 5

    preferred_inference_ms: int = 20
    maximum_inference_ms: int = 40

    preferred_decision_ms: int = 3
    maximum_decision_ms: int = 5

    @property
    def preferred_processing_ms(self):

        return (
            self.preferred_mfcc_ms
            + self.preferred_normalization_ms
            + self.preferred_inference_ms
            + self.preferred_decision_ms
        )

    @property
    def maximum_processing_ms(self):

        return (
            self.maximum_mfcc_ms
            + self.maximum_normalization_ms
            + self.maximum_inference_ms
            + self.maximum_decision_ms
        )

    @property
    def inferences_per_second(self):

        return (
            1000
            / self.inference_interval_ms
        )


# ==========================================
# Application memory budget
# ==========================================

@dataclass(frozen=True)
class MemoryBudget:

    audio_buffer_bytes: int = 40 * 1024

    dsp_working_bytes: int = 16 * 1024

    tensor_arena_bytes: int = 64 * 1024

    application_bytes: int = 32 * 1024

    @property
    def total_bytes(self):

        return (
            self.audio_buffer_bytes
            + self.dsp_working_bytes
            + self.tensor_arena_bytes
            + self.application_bytes
        )


# ==========================================
# Neural network resource requirements
# ==========================================

@dataclass(frozen=True)
class ModelBudget:

    preferred_parameters: int = 10000
    maximum_parameters: int = 25000

    preferred_macs: int = 250000
    maximum_macs: int = 1000000

    preferred_parameter_bytes: int = 16 * 1024
    maximum_parameter_bytes: int = 32 * 1024

    preferred_tflite_bytes: int = 32 * 1024
    maximum_tflite_bytes: int = 64 * 1024

    preferred_activation_bytes: int = 16 * 1024
    maximum_activation_bytes: int = 32 * 1024

    preferred_arena_bytes: int = 32 * 1024
    maximum_arena_bytes: int = 64 * 1024


# ==========================================
# Classification performance requirements
# ==========================================

@dataclass(frozen=True)
class PerformanceBudget:

    minimum_accuracy: float = 0.92
    preferred_accuracy: float = 0.95

    minimum_macro_f1: float = 0.90
    preferred_macro_f1: float = 0.94

    minimum_yes_recall: float = 0.93
    preferred_yes_recall: float = 0.97

    minimum_yes_precision: float = 0.93
    preferred_yes_precision: float = 0.97

    minimum_background_recall: float = 0.85
    preferred_background_recall: float = 0.95

    maximum_fpr: float = 0.05
    preferred_fpr: float = 0.02

    maximum_fnr: float = 0.07
    preferred_fnr: float = 0.03

    maximum_quantization_accuracy_drop: float = 0.02

    preferred_quantization_accuracy_drop: float = 0.01

    target_false_activations_per_hour: float = 1.0


# ==========================================
# Centralized configuration instances
# ==========================================

HARDWARE = HardwareConfig()

AUDIO = AudioConfig()

CLASSIFICATION = ClassificationConfig()

TIMING = TimingBudget()

MEMORY = MemoryBudget()

MODEL = ModelBudget()

PERFORMANCE = PerformanceBudget()


# ==========================================
# Requirements verification
# ==========================================

def verify_requirements():

    from scripts.features.mfcc_extractor import (
        SAMPLE_RATE,
        NUM_SAMPLES,
        FRAME_LENGTH,
        FRAME_STEP,
        FFT_SIZE,
        NUM_MEL_FILTERS,
        NUM_FRAMES,
        NUM_MFCC,
    )

    assert AUDIO.sample_rate == SAMPLE_RATE

    assert AUDIO.num_samples == NUM_SAMPLES

    assert AUDIO.frame_length == FRAME_LENGTH

    assert AUDIO.frame_step == FRAME_STEP

    assert AUDIO.fft_size == FFT_SIZE

    assert AUDIO.num_mel_filters == NUM_MEL_FILTERS

    assert AUDIO.num_frames == NUM_FRAMES

    assert AUDIO.num_mfcc == NUM_MFCC

    assert AUDIO.input_shape == (49, 13, 1)

    assert AUDIO.audio_buffer_bytes == 32000

    assert CLASSIFICATION.num_classes == 3

    assert CLASSIFICATION.class_to_id == {
        "yes": 0,
        "unknown": 1,
        "background": 2
    }

    assert CLASSIFICATION.batch_size == 1

    assert TIMING.inference_interval_ms > 0

    assert (
        TIMING.preferred_processing_ms
        <= TIMING.maximum_processing_ms
        < TIMING.inference_interval_ms
    )

    assert (
        AUDIO.audio_buffer_bytes
        <= MEMORY.audio_buffer_bytes
    )

    assert (
        MEMORY.total_bytes
        <= HARDWARE.nominal_sram_bytes
    )

    assert (
        MODEL.maximum_arena_bytes
        <= MEMORY.tensor_arena_bytes
    )

    # Verify preferred and maximum
    # resource limits.

    values = asdict(MODEL)

    for name, value in values.items():

        if name.startswith("preferred_"):

            maximum_name = name.replace(
                "preferred_",
                "maximum_",
                1
            )

            assert value <= values[maximum_name]

    # Verify classification thresholds.

    for name, value in asdict(
        PERFORMANCE
    ).items():

        if name != "target_false_activations_per_hour":

            assert 0.0 <= value <= 1.0

    assert (
        PERFORMANCE.preferred_accuracy
        >= PERFORMANCE.minimum_accuracy
    )

    assert (
        PERFORMANCE.preferred_macro_f1
        >= PERFORMANCE.minimum_macro_f1
    )

    assert (
        PERFORMANCE.preferred_fpr
        <= PERFORMANCE.maximum_fpr
    )

    assert (
        PERFORMANCE.preferred_fnr
        <= PERFORMANCE.maximum_fnr
    )

    print("MFCC configuration compatibility: passed")

    print("Classification configuration: passed")

    print("Timing budget consistency: passed")

    print("Memory budget consistency: passed")

    print("Model budget consistency: passed")

    print("Performance requirements: passed")


# ==========================================
# Architecture budget evaluation
# ==========================================

def evaluate_model_budget(
    parameters,
    macs,
    parameter_bytes,
    activation_bytes
):

    metrics = {

        "parameters": (
            parameters,
            MODEL.preferred_parameters,
            MODEL.maximum_parameters
        ),

        "macs": (
            macs,
            MODEL.preferred_macs,
            MODEL.maximum_macs
        ),

        "parameter_bytes": (
            parameter_bytes,
            MODEL.preferred_parameter_bytes,
            MODEL.maximum_parameter_bytes
        ),

        "activation_bytes": (
            activation_bytes,
            MODEL.preferred_activation_bytes,
            MODEL.maximum_activation_bytes
        ),
    }

    results = {}

    for name, values in metrics.items():

        actual, preferred, maximum = values

        if actual < 0:

            raise ValueError(
                f"Invalid metric: {name}"
            )

        if actual <= preferred:

            status = "PREFERRED"

        elif actual <= maximum:

            status = "ACCEPTABLE"

        else:

            status = "EXCEEDED"

        results[name] = {

            "actual": actual,

            "preferred": preferred,

            "maximum": maximum,

            "status": status,
        }

    return results


# ==========================================
# Evaluate existing baseline architectures
# ==========================================

def evaluate_baselines():

    baselines = {

        "MLP": {

            "parameters": 20995,

            "macs": 20944,

            "parameter_bytes": 21148,

            "activation_bytes": 669,
        },

        "CNN": {

            "parameters": 5987,

            "macs": 487176,

            "parameter_bytes": 6164,

            "activation_bytes": 7896,
        },

        "DS-CNN": {

            "parameters": 1083,

            "macs": 115072,

            "parameter_bytes": 1260,

            "activation_bytes": 6496,
        },
    }

    results = {}

    for name, metrics in baselines.items():

        print(f"\n{name}")

        evaluation = evaluate_model_budget(
            **metrics
        )

        for metric, result in evaluation.items():

            print(
                f"  {metric:<20}"
                f"{result['actual']:>10,}  "
                f"{result['status']}"
            )

        preferred_count = sum(

            result["status"] == "PREFERRED"

            for result in evaluation.values()
        )

        maximum_passed = all(

            result["status"] != "EXCEEDED"

            for result in evaluation.values()
        )

        macs_per_second = (

            metrics["macs"]

            * TIMING.inferences_per_second
        )

        print(
            "  Preferred budgets:",
            f"{preferred_count}/4"
        )

        print(
            "  Upper limits satisfied:",
            maximum_passed
        )

        print(
            "  MMAC/s:",
            macs_per_second / 1e6
        )

        results[name] = {

            "metrics": evaluation,

            "preferred_budgets_satisfied":
                preferred_count,

            "upper_limits_satisfied":
                maximum_passed,

            "macs_per_second":
                macs_per_second,
        }

    return results


# ==========================================
# Export requirements
# ==========================================

def export_requirements(baselines):

    directory = RESULTS_DIR / "architecture_design"

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    path = directory / "design_requirements.json"

    report = {

        "status": "proposed_design_targets",

        "hardware_measured": False,

        "hardware": asdict(HARDWARE),

        "audio": {

            **asdict(AUDIO),

            "num_samples": AUDIO.num_samples,

            "frame_length": AUDIO.frame_length,

            "frame_step": AUDIO.frame_step,

            "num_frames": AUDIO.num_frames,

            "input_shape": AUDIO.input_shape,

            "audio_buffer_bytes":
                AUDIO.audio_buffer_bytes,
        },

        "classification": {

            **asdict(CLASSIFICATION),

            "class_to_id":
                CLASSIFICATION.class_to_id,
        },

        "timing": {

            **asdict(TIMING),

            "preferred_processing_ms":
                TIMING.preferred_processing_ms,

            "maximum_processing_ms":
                TIMING.maximum_processing_ms,

            "inferences_per_second":
                TIMING.inferences_per_second,
        },

        "memory": {

            **asdict(MEMORY),

            "total_bytes":
                MEMORY.total_bytes,
        },

        "model": asdict(MODEL),

        "performance": asdict(PERFORMANCE),

        "baseline_evaluation": baselines,
    }

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nSaved:", path)


# ==========================================
# Main experiment
# ==========================================

def main():

    print("TinyML Design Requirements")
    print("==========================")

    print("\n--- Requirements Verification ---")

    verify_requirements()

    print("\n--- Audio Configuration ---")

    print("Sample rate:", AUDIO.sample_rate)

    print("Audio samples:", AUDIO.num_samples)

    print("Frame length:", AUDIO.frame_length)

    print("Frame step:", AUDIO.frame_step)

    print("MFCC frames:", AUDIO.num_frames)

    print("Input shape:", AUDIO.input_shape)

    print(
        "PCM16 audio buffer:",
        AUDIO.audio_buffer_bytes,
        "bytes"
    )

    print("\n--- Timing Budget ---")

    print(
        "Inference interval:",
        TIMING.inference_interval_ms,
        "ms"
    )

    print(
        "Inferences per second:",
        TIMING.inferences_per_second
    )

    print(
        "Preferred processing:",
        TIMING.preferred_processing_ms,
        "ms"
    )

    print(
        "Maximum processing:",
        TIMING.maximum_processing_ms,
        "ms"
    )

    print(
        "Preferred scheduling margin:",
        TIMING.inference_interval_ms
        - TIMING.preferred_processing_ms,
        "ms"
    )

    print("\n--- Memory Budget ---")

    print(
        "Application budget:",
        MEMORY.total_bytes,
        "bytes"
    )

    print(
        "Application budget:",
        MEMORY.total_bytes / 1024,
        "KiB"
    )

    print(
        "Maximum tensor arena:",
        MEMORY.tensor_arena_bytes / 1024,
        "KiB"
    )

    print("\n--- Baseline Architecture Evaluation ---")

    baselines = evaluate_baselines()

    export_requirements(baselines)

    print("\nAll design requirement checks passed!")


if __name__ == "__main__":

    main()
