import numpy as np
import pytest
import tensorflow as tf

from examples.core_api_linear_regression import (
    mean_squared_error_and_gradients,
    stateless_features,
    train_linear_regression,
)


def test_core_api_gradient_tape_computes_expected_gradients():
    features = tf.constant([[1.0], [2.0]], dtype=tf.float32)
    targets = tf.constant([[3.0], [5.0]], dtype=tf.float32)

    loss, gradients = mean_squared_error_and_gradients(
        features,
        targets,
        tf.constant([[1.0]], dtype=tf.float32),
        tf.constant(0.0, dtype=tf.float32),
    )

    np.testing.assert_allclose(loss.numpy(), 6.5, rtol=1e-6)
    np.testing.assert_allclose(gradients[0].numpy(), [[-8.0]], rtol=1e-6)
    np.testing.assert_allclose(gradients[1].numpy(), -5.0, rtol=1e-6)


def test_tf_function_training_learns_linear_relationship():
    features = tf.constant([[0.0], [1.0], [2.0], [3.0]], dtype=tf.float32)
    targets = tf.constant([[1.0], [3.0], [5.0], [7.0]], dtype=tf.float32)

    weights, bias, loss = train_linear_regression(
        features,
        targets,
        steps=300,
        learning_rate=0.05,
    )

    np.testing.assert_allclose(weights.numpy(), [[2.0]], atol=1e-2)
    np.testing.assert_allclose(bias.numpy(), 1.0, atol=1e-2)
    assert float(loss.numpy()) < 1e-4


def test_stateless_random_features_are_reproducible():
    first = stateless_features((3, 2), seed=(4, 9))
    second = stateless_features((3, 2), seed=(4, 9))

    np.testing.assert_array_equal(first.numpy(), second.numpy())
    assert first.shape == (3, 2)
    assert first.dtype == tf.float32


@pytest.mark.parametrize(
    ("steps", "learning_rate"),
    [(0, 0.1), (10, 0.0), (10, -0.1)],
)
def test_training_rejects_invalid_hyperparameters(steps, learning_rate):
    with pytest.raises(ValueError):
        train_linear_regression(
            tf.ones((2, 1)),
            tf.ones((2, 1)),
            steps=steps,
            learning_rate=learning_rate,
        )


@pytest.mark.parametrize(
    ("features", "targets"),
    [
        (tf.ones((2,)), tf.ones((2, 1))),
        (tf.ones((2, 1)), tf.ones((2,))),
        (tf.ones((2, 1)), tf.ones((2, 2))),
    ],
)
def test_training_rejects_invalid_tensor_ranks(features, targets):
    with pytest.raises(ValueError):
        train_linear_regression(features, targets)
