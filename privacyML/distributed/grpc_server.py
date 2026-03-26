"""gRPC inference server wrapping CKKSServer for distributed deployment.

Loads the public CKKS context (no secret key) from a baked-in file and model
weights from environment variables. Exposes Predict and HealthCheck RPCs.

Usage:
    MODEL_WEIGHTS='[0.1, ...]' MODEL_BIAS='0.5' python3 -m distributed.grpc_server
"""

import json
import os
import sys
import time
from concurrent import futures

import grpc
import numpy as np
import tenseal as ts

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from distributed.generated import inference_pb2, inference_pb2_grpc
from src.server import CKKSServer

MAX_MESSAGE_SIZE = 64 * 1024 * 1024  # 64 MB (packed batch: 30 feature CTs)


class InferenceServicer(inference_pb2_grpc.InferenceServiceServicer):
    """gRPC servicer that performs CKKS inference."""

    def __init__(self, ctx, server):
        self.ctx = ctx
        self.server = server

    def Predict(self, request, context):
        start = time.perf_counter()

        # Deserialize encrypted input from bytes
        enc_x = ts.ckks_vector_from(self.ctx, request.encrypted_input)

        # Run inference: dot(W, enc_x) + bias
        enc_result = self.server.inference(enc_x)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return inference_pb2.PredictResponse(
            encrypted_output=enc_result.serialize(),
            server_inference_ms=elapsed_ms,
            request_id=request.request_id,
        )

    def BatchPredict(self, request, context):
        # Slot-packed mode: batch_id starts with "PACKED:"
        # encrypted_inputs = [enc_feat_0, ..., enc_feat_F] (one CT per feature)
        # Each CT has K sample values packed in slots.
        # Server computes: result[k] = Σ(feature_j[k] * weight_j) + bias
        if request.batch_id.startswith("PACKED:"):
            return self._packed_inference(request)

        batch_start = time.perf_counter()
        encrypted_outputs = []
        per_query_ms = []

        for enc_input_bytes in request.encrypted_inputs:
            q_start = time.perf_counter()
            enc_x = ts.ckks_vector_from(self.ctx, enc_input_bytes)
            enc_result = self.server.inference(enc_x)
            per_query_ms.append((time.perf_counter() - q_start) * 1000)
            encrypted_outputs.append(enc_result.serialize())

        batch_wall_ms = (time.perf_counter() - batch_start) * 1000

        return inference_pb2.BatchPredictResponse(
            encrypted_outputs=encrypted_outputs,
            server_inference_ms=per_query_ms,
            batch_wall_ms=batch_wall_ms,
            batch_id=request.batch_id,
        )

    def _packed_inference(self, request):
        """Slot-packed batch inference from ckks_system learnings.

        Instead of N separate dot products, does F scalar-multiplies + (F-1) adds,
        processing up to 8192 queries in a single pass.
        """
        start = time.perf_counter()
        weights = self.server.weights
        bias = float(self.server.bias)
        n_features = len(request.encrypted_inputs)

        # Deserialize feature vectors
        enc_features = [
            ts.ckks_vector_from(self.ctx, enc_bytes)
            for enc_bytes in request.encrypted_inputs
        ]

        # Weighted sum: result = Σ(enc_feature_j * weight_j) + bias
        result = enc_features[0] * float(weights[0])
        for j in range(1, n_features):
            result += enc_features[j] * float(weights[j])
        result += bias

        wall_ms = (time.perf_counter() - start) * 1000

        return inference_pb2.BatchPredictResponse(
            encrypted_outputs=[result.serialize()],
            server_inference_ms=[wall_ms],
            batch_wall_ms=wall_ms,
            batch_id=request.batch_id,
        )

    def HealthCheck(self, request, context):
        return inference_pb2.HealthCheckResponse(
            status=inference_pb2.HealthCheckResponse.SERVING,
        )


def load_context(path):
    """Load a serialized TenSEAL context from disk."""
    with open(path, "rb") as f:
        data = f.read()
    ctx = ts.context_from(data)
    print(f"Loaded CKKS context from {path} ({len(data):,} bytes)")
    return ctx


def load_weights():
    """Load model weights and bias from environment variables."""
    weights_json = os.environ.get("MODEL_WEIGHTS")
    bias_str = os.environ.get("MODEL_BIAS")

    if weights_json is None or bias_str is None:
        # Try loading from a JSON file as fallback
        weights_path = os.environ.get("MODEL_WEIGHTS_FILE", "/app/context/model_weights.json")
        if os.path.exists(weights_path):
            with open(weights_path) as f:
                data = json.load(f)
            weights = np.array(data["weights"])
            bias = data["bias"]
            print(f"Loaded weights from {weights_path}: {len(weights)} features, bias={bias:.4f}")
            return weights, bias
        raise RuntimeError(
            "MODEL_WEIGHTS and MODEL_BIAS env vars not set, "
            f"and {weights_path} not found"
        )

    weights = np.array(json.loads(weights_json))
    bias = float(bias_str)
    print(f"Loaded weights from env: {len(weights)} features, bias={bias:.4f}")
    return weights, bias


def serve():
    context_path = os.environ.get("CONTEXT_PATH", "/app/context/public_context.bin")
    port = os.environ.get("GRPC_PORT", "50051")

    ctx = load_context(context_path)
    weights, bias = load_weights()
    server_model = CKKSServer(weights, bias)

    servicer = InferenceServicer(ctx, server_model)

    grpc_server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=4),
        options=[
            ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
            ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
        ],
    )
    inference_pb2_grpc.add_InferenceServiceServicer_to_server(servicer, grpc_server)
    grpc_server.add_insecure_port(f"[::]:{port}")
    grpc_server.start()
    print(f"Inference server listening on port {port}")

    try:
        grpc_server.wait_for_termination()
    except KeyboardInterrupt:
        grpc_server.stop(grace=5)
        print("Server stopped.")


if __name__ == "__main__":
    serve()
