
import numpy as np
import tensorflow as tf

from scripts.project_paths import NORMALIZED_DIR


INPUT_SHAPE = (49, 13, 1)
CLASS_NAMES = ("yes", "unknown", "background")

EXPECTED_COUNTS = {
    "train": 9684,
    "validation": 855,
    "test": 933,
}


def load_split(split):

    if split not in EXPECTED_COUNTS:
        raise ValueError(f"Unknown split: {split}")

    path = NORMALIZED_DIR / f"{split}.npz"

    with np.load(path, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]

    assert X.shape == (
        EXPECTED_COUNTS[split],
        *INPUT_SHAPE,
    )

    assert y.shape == (len(X),)
    assert X.dtype == np.float32
    assert y.dtype == np.int32
    assert np.all(np.isfinite(X))
    assert np.all((y >= 0) & (y < 3))

    return X, y


def create_dataset(
    X,
    y,
    batch_size=32,
    shuffle=False,
    seed=42,
):

    dataset = tf.data.Dataset.from_tensor_slices(
        (X, y)
    )

    if shuffle:

        dataset = dataset.shuffle(
            buffer_size=len(X),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.batch(
        batch_size,
        drop_remainder=False,
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


def load_training_datasets(
    batch_size=32,
    seed=42,
):

    X_train, y_train = load_split("train")

    X_val, y_val = load_split("validation")

    train = create_dataset(
        X_train,
        y_train,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    validation = create_dataset(
        X_val,
        y_val,
        batch_size=batch_size,
        shuffle=False,
    )

    return train, validation


def main():

    for split in ("train", "validation"):

        X, y = load_split(split)

        print(f"\n{split.upper()}")
        print("Features:", X.shape)
        print("Labels:", y.shape)

        counts = np.bincount(y, minlength=3)

        for name, count in zip(CLASS_NAMES, counts):

            print(f"{name}: {count}")

    train, validation = load_training_datasets()

    print("\nTraining batches:", len(train))
    print("Validation batches:", len(validation))

    X, y = next(iter(train))

    print("Batch features:", X.shape)
    print("Batch labels:", y.shape)

    print("\nDataset verification passed!")


if __name__ == "__main__":
    main()
