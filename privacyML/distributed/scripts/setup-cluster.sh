#!/usr/bin/env bash
# Full automation: Kind cluster + Cilium Big TCP + build images + deploy workloads.
#
# Usage: bash distributed/scripts/setup-cluster.sh
#
# Prerequisites:
#   - Docker Desktop running
#   - Python 3.13 with tenseal, scikit-learn, grpcio-tools installed
#   - Internet access (for Cilium Helm chart)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST_DIR="$PROJECT_ROOT/distributed"
CLUSTER_NAME="privacyml"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log()   { echo -e "${GREEN}[+]${NC} $*"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*"; }
error() { echo -e "${RED}[x]${NC} $*" >&2; exit 1; }

# -------------------------------------------------------------------
# Step 0: Check prerequisites
# -------------------------------------------------------------------
log "Checking prerequisites..."

command -v docker >/dev/null 2>&1 || error "docker not found. Install Docker Desktop."
command -v python3 >/dev/null 2>&1 || error "python3 not found."

docker info >/dev/null 2>&1 || error "Docker daemon not running. Start Docker Desktop."

# Install kind if missing
if ! command -v kind >/dev/null 2>&1; then
    warn "kind not found. Installing via brew..."
    brew install kind
fi

# Install kubectl if missing
if ! command -v kubectl >/dev/null 2>&1; then
    warn "kubectl not found. Installing via brew..."
    brew install kubectl
fi

# Install helm if missing
if ! command -v helm >/dev/null 2>&1; then
    warn "helm not found. Installing via brew..."
    brew install helm
fi

# Install Cilium CLI if missing
if ! command -v cilium >/dev/null 2>&1; then
    warn "cilium CLI not found. Installing..."
    CILIUM_CLI_VERSION=$(curl -s https://raw.githubusercontent.com/cilium/cilium-cli/main/stable.txt)
    CLI_ARCH=amd64
    if [[ "$(uname -m)" == "arm64" ]]; then CLI_ARCH=arm64; fi
    curl -L --fail --remote-name-all \
        "https://github.com/cilium/cilium-cli/releases/download/${CILIUM_CLI_VERSION}/cilium-darwin-${CLI_ARCH}.tar.gz{,.sha256sum}"
    shasum -a 256 -c "cilium-darwin-${CLI_ARCH}.tar.gz.sha256sum"
    sudo tar xzvfC "cilium-darwin-${CLI_ARCH}.tar.gz" /usr/local/bin
    rm -f "cilium-darwin-${CLI_ARCH}.tar.gz" "cilium-darwin-${CLI_ARCH}.tar.gz.sha256sum"
fi

log "All prerequisites satisfied."

# -------------------------------------------------------------------
# Step 1: Generate CKKS contexts and model weights
# -------------------------------------------------------------------
CONTEXT_DIR="$DIST_DIR/docker/context"

if [[ -f "$CONTEXT_DIR/public_context.bin" && -f "$CONTEXT_DIR/full_context.bin" ]]; then
    log "Contexts already exist, skipping generation."
else
    log "Generating CKKS contexts and model weights..."
    cd "$PROJECT_ROOT"
    python3 -m distributed.context_generator
fi

# -------------------------------------------------------------------
# Step 2: Generate protobuf Python code
# -------------------------------------------------------------------
GENERATED_DIR="$DIST_DIR/generated"

if [[ -f "$GENERATED_DIR/inference_pb2.py" && -f "$GENERATED_DIR/inference_pb2_grpc.py" ]]; then
    log "Protobuf code already generated, skipping."
else
    log "Generating protobuf Python code..."
    cd "$PROJECT_ROOT"
    python3 -m grpc_tools.protoc \
        -I distributed/proto \
        --python_out=distributed/generated \
        --grpc_python_out=distributed/generated \
        distributed/proto/inference.proto
    # Fix relative import
    sed -i '' 's/^import inference_pb2/from . import inference_pb2/' \
        distributed/generated/inference_pb2_grpc.py
fi

# -------------------------------------------------------------------
# Step 3: Create Kind cluster
# -------------------------------------------------------------------
if kind get clusters 2>/dev/null | grep -q "^${CLUSTER_NAME}$"; then
    warn "Kind cluster '${CLUSTER_NAME}' already exists. Reusing."
else
    log "Creating Kind cluster with 5 nodes (CNI disabled, kube-proxy disabled)..."
    kind create cluster \
        --name "$CLUSTER_NAME" \
        --config "$DIST_DIR/k8s/kind-config.yaml"
fi

# Ensure kubectl context is set
kubectl cluster-info --context "kind-${CLUSTER_NAME}" >/dev/null 2>&1 || \
    error "Cannot connect to Kind cluster."

# -------------------------------------------------------------------
# Step 4: Install Cilium with Big TCP
# -------------------------------------------------------------------
if kubectl get daemonset -n kube-system cilium >/dev/null 2>&1; then
    warn "Cilium already installed. Skipping."
else
    log "Adding Cilium Helm repo..."
    helm repo add cilium https://helm.cilium.io/ 2>/dev/null || true
    helm repo update

    log "Installing Cilium with Big TCP enabled..."
    helm install cilium cilium/cilium \
        --namespace kube-system \
        --values "$DIST_DIR/k8s/cilium-values.yaml" \
        --wait --timeout 5m
fi

log "Waiting for Cilium to be ready..."
cilium status --wait --wait-duration 3m || warn "Cilium status check timed out, continuing..."

# -------------------------------------------------------------------
# Step 4b: Install metrics-server (required for HPA in Kind)
# -------------------------------------------------------------------
if kubectl get deployment metrics-server -n kube-system >/dev/null 2>&1; then
    warn "metrics-server already installed. Skipping."
else
    log "Installing metrics-server (with --kubelet-insecure-tls for Kind)..."
    kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml

    # Patch metrics-server to accept Kind's self-signed kubelet certs
    kubectl patch deployment metrics-server -n kube-system \
        --type='json' \
        -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

    log "Waiting for metrics-server to be ready..."
    kubectl rollout status deployment/metrics-server -n kube-system --timeout=120s
fi

# -------------------------------------------------------------------
# Step 5: Build Docker images
# -------------------------------------------------------------------
log "Building server image (this may take a few minutes — baking 171 MB context)..."
docker build \
    -t privacyml-server:latest \
    -f "$DIST_DIR/docker/Dockerfile.server" \
    "$PROJECT_ROOT"

log "Building client image..."
docker build \
    -t privacyml-client:latest \
    -f "$DIST_DIR/docker/Dockerfile.client" \
    "$PROJECT_ROOT"

# -------------------------------------------------------------------
# Step 6: Load images into Kind cluster
# -------------------------------------------------------------------
log "Loading images into Kind cluster..."
kind load docker-image privacyml-server:latest --name "$CLUSTER_NAME"
kind load docker-image privacyml-client:latest --name "$CLUSTER_NAME"

# -------------------------------------------------------------------
# Step 7: Create model-weights ConfigMap
# -------------------------------------------------------------------
if kubectl get configmap model-weights >/dev/null 2>&1; then
    warn "ConfigMap 'model-weights' already exists. Replacing..."
    kubectl delete configmap model-weights
fi

log "Creating model-weights ConfigMap..."
kubectl create configmap model-weights \
    --from-file=model_weights.json="$CONTEXT_DIR/model_weights.json"

# -------------------------------------------------------------------
# Step 8: Deploy Redis
# -------------------------------------------------------------------
log "Deploying Redis..."
kubectl apply -f "$DIST_DIR/k8s/redis-deployment.yaml"
kubectl apply -f "$DIST_DIR/k8s/redis-service.yaml"

log "Waiting for Redis to be ready..."
kubectl rollout status deployment/redis --timeout=60s

# -------------------------------------------------------------------
# Step 9: Deploy inference StatefulSet
# -------------------------------------------------------------------
log "Deploying inference StatefulSet (2 replicas, HPA scales to 8)..."
kubectl apply -f "$DIST_DIR/k8s/inference-service.yaml"
kubectl apply -f "$DIST_DIR/k8s/inference-deployment.yaml"

log "Waiting for inference pods to be ready (this may take 30-60s for context loading)..."
kubectl rollout status statefulset/inference --timeout=120s

log "Applying HPA for inference StatefulSet..."
kubectl apply -f "$DIST_DIR/k8s/hpa.yaml"

# -------------------------------------------------------------------
# Step 10: Print status and instructions
# -------------------------------------------------------------------
echo ""
log "Cluster is ready!"
echo ""
echo "  Pods:"
kubectl get pods -o wide
echo ""
echo "  Services:"
kubectl get svc
echo ""
echo "  HPA:"
kubectl get hpa
echo ""
echo "  Cilium status:"
cilium status --brief 2>/dev/null || true
echo ""
echo "  ──────────────────────────────────────────────"
echo "  To run the benchmark:"
echo ""
echo "    kubectl apply -f $DIST_DIR/k8s/client-job.yaml"
echo "    kubectl logs -f job/privacyml-benchmark"
echo ""
echo "  To re-run (delete old job first):"
echo ""
echo "    kubectl delete job privacyml-benchmark 2>/dev/null; \\"
echo "    kubectl apply -f $DIST_DIR/k8s/client-job.yaml && \\"
echo "    kubectl logs -f job/privacyml-benchmark"
echo ""
echo "  To tear down:"
echo ""
echo "    kind delete cluster --name $CLUSTER_NAME"
echo "  ──────────────────────────────────────────────"
