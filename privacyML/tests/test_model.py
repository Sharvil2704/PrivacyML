"""Tests for model training and weight extraction."""

import numpy as np
import pytest

from src.model import (
    load_dataset, train_classifier, train_regressor,
    get_weights, evaluate_classifier, evaluate_regressor,
)


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


@pytest.fixture(scope="module")
def classifier(dataset):
    X_train, _, y_train, _, _ = dataset
    return train_classifier(X_train, y_train)


@pytest.fixture(scope="module")
def regressor(dataset):
    X_train, _, y_train, _, _ = dataset
    return train_regressor(X_train, y_train)


class TestDataset:
    def test_shapes(self, dataset):
        X_train, X_test, y_train, y_test, _ = dataset
        assert X_train.shape[1] == 30
        assert X_test.shape[1] == 30
        assert len(y_train) == X_train.shape[0]
        assert len(y_test) == X_test.shape[0]

    def test_scaled(self, dataset):
        X_train, _, _, _, _ = dataset
        # After StandardScaler, mean ≈ 0, std ≈ 1
        assert abs(X_train.mean()) < 0.1
        assert abs(X_train.std() - 1.0) < 0.2

    def test_binary_labels(self, dataset):
        _, _, y_train, y_test, _ = dataset
        assert set(y_train).issubset({0, 1})
        assert set(y_test).issubset({0, 1})


class TestClassifier:
    def test_accuracy_above_threshold(self, dataset, classifier):
        _, X_test, _, y_test, _ = dataset
        metrics = evaluate_classifier(classifier, X_test, y_test)
        assert metrics["accuracy"] >= 0.80, f"Accuracy {metrics['accuracy']:.4f} < 0.80"

    def test_weights_shape(self, classifier, dataset):
        X_train, _, _, _, _ = dataset
        W, b = get_weights(classifier)
        assert W.shape == (X_train.shape[1],)
        assert isinstance(b, float)

    def test_predictions_binary(self, dataset, classifier):
        _, X_test, _, _, _ = dataset
        preds = classifier.predict(X_test)
        assert set(preds).issubset({0, 1})


class TestRegressor:
    def test_r2_positive(self, dataset, regressor):
        _, X_test, _, y_test, _ = dataset
        metrics = evaluate_regressor(regressor, X_test, y_test)
        assert metrics["r2"] > 0, f"R² = {metrics['r2']:.4f} should be positive"

    def test_weights_shape(self, regressor, dataset):
        X_train, _, _, _, _ = dataset
        W, b = get_weights(regressor)
        assert W.shape == (X_train.shape[1],)
        assert isinstance(b, float)

    def test_predictions_continuous(self, dataset, regressor):
        _, X_test, _, _, _ = dataset
        preds = regressor.predict(X_test)
        # Regression predictions should be continuous, not just 0/1
        unique_vals = len(set(np.round(preds, 4)))
        assert unique_vals > 2
