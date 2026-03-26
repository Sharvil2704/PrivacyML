"""Model training and weight extraction for both classification and regression."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score


def load_dataset(test_size=0.25, random_state=42):
    """Load Breast Cancer Wisconsin dataset, scale features, split.

    Returns (X_train, X_test, y_train, y_test, scaler)
    - 569 samples, 30 features
    - Binary: 0 = malignant, 1 = benign
    """
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler


def train_classifier(X_train, y_train):
    """Train logistic regression for binary classification."""
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_regressor(X_train, y_train):
    """Train linear regression on binary labels (regression framing)."""
    model = LinearRegression()
    model.fit(X_train, y_train.astype(float))
    return model


def get_weights(model):
    """Extract weight vector and bias from a trained model.

    Returns (W, b) where W is shape (n_features,) and b is a scalar.
    """
    W = model.coef_.flatten().astype(np.float64)
    b = float(model.intercept_) if np.isscalar(model.intercept_) else float(model.intercept_[0])
    return W, b


def evaluate_classifier(model, X_test, y_test):
    """Evaluate classification model, return dict of metrics."""
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def evaluate_regressor(model, X_test, y_test):
    """Evaluate regression model, return dict of metrics."""
    y_pred = model.predict(X_test)
    return {
        "mse": mean_squared_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
    }
