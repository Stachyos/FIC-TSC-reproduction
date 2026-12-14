"""Dataset content fingerprints shared by training, evaluation and reports."""

import hashlib
import json

import numpy as np


def _array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(json.dumps([list(array.shape), str(array.dtype)]).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def dataset_identity(dataset):
    return dict(
        train_shape=list(dataset.X_train.shape),
        test_shape=list(dataset.X_test.shape),
        classes=dataset.metadata["classes"],
        zip_sha256=dataset.metadata.get("source", {}).get("zip_sha256"),
        train_sha256=_array_digest(dataset.X_train, dataset.y_train),
        test_sha256=_array_digest(dataset.X_test, dataset.y_test),
    )


def same_dataset(left, right):
    """Require the same arrays and class map, even when a manual copy has no ZIP."""
    required = ("train_shape", "test_shape", "classes", "train_sha256", "test_sha256")
    if not all(left.get(key) and left[key] == right.get(key) for key in required):
        return False
    a, b = left.get("zip_sha256"), right.get("zip_sha256")
    return a is None or b is None or a == b
