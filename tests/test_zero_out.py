from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf


LIBRARY = Path(__file__).resolve().parents[1] / "zero_out.so"

if not LIBRARY.is_file():
    pytest.fail(
        "zero_out.so is missing. Run 'python build_custom_op.py' before pytest.",
        pytrace=False,
    )

zero_out_module = tf.load_op_library(str(LIBRARY))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([5, 4, 3, 2, 1], [5, 0, 0, 0, 0]),
        ([[1, 2], [3, 4]], [[1, 0], [0, 0]]),
        ([], []),
    ],
)
def test_zero_out_preserves_first_flat_value(values, expected):
    input_tensor = tf.convert_to_tensor(values, dtype=tf.int32)
    actual = zero_out_module.zero_out(input_tensor)
    np.testing.assert_array_equal(actual.numpy(), np.asarray(expected, dtype=np.int32))
    assert actual.shape == input_tensor.shape
    assert actual.dtype == tf.int32


def test_zero_out_single_element():
    actual = zero_out_module.zero_out(tf.constant([42], dtype=tf.int32))
    np.testing.assert_array_equal(actual.numpy(), np.array([42], dtype=np.int32))


def test_zero_out_scalar():
    actual = zero_out_module.zero_out(tf.constant(7, dtype=tf.int32))
    assert actual.shape == tf.TensorShape([])
    assert actual.numpy().item() == 7
