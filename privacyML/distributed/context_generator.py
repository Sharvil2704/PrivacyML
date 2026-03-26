"""Serialize CKKS contexts and export model weights for distributed deployment.

Generates:
  - full_context.bin:   Client context with secret key (~1.9 MB)
  - public_context.bin: Server context without secret key (~171 MB)
  - model_weights.json: Weights + bias for ConfigMap
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.crypto_context import create_ckks_context
from src.model import load_dataset, train_classifier, get_weights


def generate_contexts(output_dir):
    """Create and serialize CKKS contexts for client and server."""
    os.makedirs(output_dir, exist_ok=True)

    print("Creating CKKS context (poly_modulus_degree=16384)...")
    ctx = create_ckks_context()

    # Full context with secret key — for client (decrypt)
    full_path = os.path.join(output_dir, "full_context.bin")
    full_bytes = ctx.serialize(save_secret_key=True)
    with open(full_path, "wb") as f:
        f.write(full_bytes)
    print(f"  Full context (client):   {len(full_bytes):,} bytes -> {full_path}")

    # Public context without secret key — for server (compute only)
    public_path = os.path.join(output_dir, "public_context.bin")
    ctx.make_context_public()
    public_bytes = ctx.serialize()
    with open(public_path, "wb") as f:
        f.write(public_bytes)
    print(f"  Public context (server): {len(public_bytes):,} bytes -> {public_path}")

    return full_path, public_path


def export_model_weights(output_dir):
    """Train model and export weights as JSON for ConfigMap."""
    os.makedirs(output_dir, exist_ok=True)

    print("Training classifier on Breast Cancer dataset...")
    X_train, X_test, y_train, y_test, _ = load_dataset()
    clf = train_classifier(X_train, y_train)
    weights, bias = get_weights(clf)

    accuracy = clf.score(X_test, y_test)
    print(f"  Accuracy: {accuracy:.4f}")

    weights_path = os.path.join(output_dir, "model_weights.json")
    payload = {
        "weights": weights.tolist(),
        "bias": bias,
    }
    with open(weights_path, "w") as f:
        json.dump(payload, f)
    print(f"  Weights ({len(weights)} features + bias) -> {weights_path}")

    return weights_path


def main():
    output_dir = os.path.join(os.path.dirname(__file__), "docker", "context")
    generate_contexts(output_dir)
    export_model_weights(output_dir)
    print("\nDone. Contexts and weights ready for Docker build.")


if __name__ == "__main__":
    main()
