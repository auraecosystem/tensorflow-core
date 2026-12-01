"""A small, executable example of TensorFlow Core APIs.

This module deliberately uses TensorFlow's native tensors, variables, linear
algebra, GradientTape, and tf.function. It does not introduce replacement
implementations of those APIs.
"""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf


def mean_squared_error_and_gradients(
    features: tf.Tensor,
    targets: tf.Tensor,
    weights: tf.Tensor,
    bias: tf.Tensor,
) -> tuple[tf.Tensor, list[tf.Tensor | None]]:
    """Return MSE and gradients for a single-layer linear model."""
    features = tf.convert_to_tensor(features, dtype=tf.float32)
    targets = tf.convert_to_tensor(targets, dtype=tf.float32)
    weights = tf.convert_to_tensor(weights, dtype=tf.float32)
    bias = tf.convert_to_tensor(bias, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch((weights, bias))
        predictions = tf.linalg.matmul(features, weights) + bias
        loss = tf.reduce_mean(tf.square(predictions - targets))

    gradients = tape.gradient(loss, (weights, bias))
    return loss, list(gradients)


def train_linear_regression(
    features: tf.Tensor,
    targets: tf.Tensor,
    *,
    steps: int = 200,
    learning_rate: float = 0.05,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Fit y = Xw + b using Variables, GradientTape, and tf.function."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    features = tf.convert_to_tensor(features, dtype=tf.float32)
    targets = tf.convert_to_tensor(targets, dtype=tf.float32)

    if features.shape.rank != 2:
        raise ValueError("features must be a rank-2 [batch, features] tensor")
    if targets.shape.rank != 2 or targets.shape[-1] != 1:
        raise ValueError("targets must be a rank-2 [batch, 1] tensor")
    if features.shape[-1] is None:
        raise ValueError("the feature dimension must be statically known")

    weights = tf.Variable(
        tf.zeros((int(features.shape[-1]), 1), dtype=tf.float32),
        name="linear_weights",
    )
    bias = tf.Variable(0.0, dtype=tf.float32, name="linear_bias")

    @tf.function
    def train_step() -> tf.Tensor:
        with tf.GradientTape() as tape:
            predictions = tf.linalg.matmul(features, weights) + bias
            loss = tf.reduce_mean(tf.square(predictions - targets))

        weight_gradient, bias_gradient = tape.gradient(loss, (weights, bias))
        weights.assign_sub(learning_rate * weight_gradient)
        bias.assign_sub(learning_rate * bias_gradient)
        return loss

    loss = tf.constant(float("inf"), dtype=tf.float32)
    for _ in range(steps):
        loss = train_step()

    return weights.read_value(), bias.read_value(), loss


def stateless_features(
    shape: Sequence[int],
    *,
    seed: tuple[int, int] = (17, 29),
) -> tf.Tensor:
    """Generate reproducible float32 features using TensorFlow's stateless RNG."""
    return tf.random.stateless_normal(
        shape=shape,
        seed=tf.convert_to_tensor(seed, dtype=tf.int32),
        dtype=tf.float32,
    )


def main() -> None:
    features = tf.constant([[0.0], [1.0], [2.0], [3.0]], dtype=tf.float32)
    targets = tf.constant([[1.0], [3.0], [5.0], [7.0]], dtype=tf.float32)

    weights, bias, loss = train_linear_regression(features, targets)
    print("weights:", weights.numpy())
    print("bias:", bias.numpy())
    print("final_loss:", float(loss.numpy()))


if __name__ == "__main__":
    main()
