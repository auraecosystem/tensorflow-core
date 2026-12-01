from pathlib import Path

import tensorflow as tf


def test_zero_out_legacy_entrypoint():
    library = Path(__file__).resolve().with_name("zero_out.so")
    zero_out_module = tf.load_op_library(str(library))
    result = zero_out_module.zero_out(
        tf.constant([5, 4, 3, 2, 1], dtype=tf.int32)
    )
    assert result.numpy().tolist() == [5, 0, 0, 0, 0]
