import os
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf


LIBRARY = Path(__file__).resolve().parents[1] / "zero_out_gpu.so"

if not LIBRARY.is_file():
    pytest.skip(
        "zero_out_gpu.so is absent; run build_gpu_custom_op.py first.",
        allow_module_level=True,
    )

if not tf.config.list_physical_devices("GPU"):
    if os.environ.get("REQUIRE_GPU") == "1":
        pytest.fail("REQUIRE_GPU=1 but TensorFlow detected no CUDA GPU.")
    pytest.skip("No CUDA GPU is available for the ZeroOut GPU test.")

zero_out_module = tf.load_op_library(str(LIBRARY))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([5, 4, 3, 2, 1], [5, 0, 0, 0, 0]),
        ([[1, 2], [3, 4]], [[1, 0], [0, 0]]),
        ([], []),
        ([42], [42]),
    ],
)
def test_zero_out_executes_on_gpu(values, expected):
    input_tensor = tf.convert_to_tensor(values, dtype=tf.int32)

    with tf.device("/GPU:0"):
        actual = zero_out_module.zero_out(input_tensor)

    np.testing.assert_array_equal(
        actual.numpy(), np.asarray(expected, dtype=np.int32)
    )
    assert actual.shape == input_tensor.shape
    assert actual.dtype == tf.int32
    assert "GPU" in actual.device.upper()


def test_zero_out_scalar_executes_on_gpu():
    with tf.device("/GPU:0"):
        actual = zero_out_module.zero_out(tf.constant(7, dtype=tf.int32))

    assert actual.shape == tf.TensorShape([])
    assert actual.numpy().item() == 7
    assert "GPU" in actual.device.upper()
