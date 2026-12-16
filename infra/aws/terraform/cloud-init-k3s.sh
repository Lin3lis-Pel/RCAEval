#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y curl unzip jq ca-certificates gnupg git docker.io
systemctl enable --now docker
usermod -aG docker ubuntu || true

# Install Grafana k6 CLI for live API routing & HPA autoscaling benchmarks.
if ! command -v k6 >/dev/null 2>&1; then
  K6_VER="v0.55.0"
  curl -fsSL "https://github.com/grafana/k6/releases/download/${K6_VER}/k6-${K6_VER}-linux-amd64.tar.gz" -o /tmp/k6.tar.gz
  tar -xzf /tmp/k6.tar.gz -C /tmp
  mv "/tmp/k6-${K6_VER}-linux-amd64/k6" /usr/local/bin/k6
  rm -rf /tmp/k6*
fi

# Install AWS CLI v2 for IAM-backed ECR image pull credentials.
if ! command -v aws >/dev/null 2>&1; then
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
  unzip -q /tmp/awscliv2.zip -d /tmp
  /tmp/aws/install
  rm -rf /tmp/aws /tmp/awscliv2.zip
fi

# Install CNCF Sandbox k3s (real Kubernetes, $0 control plane); disable bundled Traefik so
# CNCF Envoy Gateway can serve Gateway API routes cleanly. Use IMDSv2 token for public IP.
IMDS_TOKEN="$(curl -sX PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60" || true)"
PUBLIC_IP="$(curl -fsSL -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/public-ipv4 || true)"
SAN_FLAG=""
if [ -n "${PUBLIC_IP}" ]; then
  SAN_FLAG="--tls-san ${PUBLIC_IP}"
fi
curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="server --disable traefik --write-kubeconfig-mode 644 ${SAN_FLAG}" sh -

export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
until kubectl get nodes >/dev/null 2>&1; do sleep 3; done

# Install CNCF Graduated Helm v3.
if ! command -v helm >/dev/null 2>&1; then
  curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
fi

# Install CNCF Graduated KEDA (Kafka-lag autoscaling).
helm repo add kedacore https://kedacore.github.io/charts
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add argo https://argoproj.github.io/argo-helm
helm repo update

helm upgrade --install keda kedacore/keda \
  --namespace keda --create-namespace --wait

# Install CNCF Graduated Envoy Gateway (Kubernetes Gateway API).
# k3s >= 1.37 pre-installs Gateway API v1.7+ CRDs protected by safe-upgrades ValidatingAdmissionPolicy,
# and Envoy Gateway CRDs exceed Helm's 1 MB release secret limit, so server-side apply Envoy CRDs directly.
helm template eg-crds oci://docker.io/envoyproxy/gateway-crds-helm \
  --set crds.gatewayAPI.enabled=false \
  --set crds.envoyGateway.enabled=true \
  | kubectl apply --server-side -f -
helm upgrade --install eg oci://docker.io/envoyproxy/gateway-helm \
  --namespace envoy-gateway-system --create-namespace --skip-crds --wait --timeout 5m

# Install Prometheus + Grafana (exposed on NodePort 30090 for live HPA & latency monitoring).
helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace \
  --set grafana.service.type=NodePort \
  --set grafana.service.nodePort=30090 \
  --set grafana.adminPassword=aegis-admin \
  --set alertmanager.enabled=false \
  --wait

# Install CNCF Graduated Argo CD (GitOps controller).
kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
helm upgrade --install argocd argo/argo-cd \
  --namespace argocd \
  --set server.service.type=NodePort \
  --set server.service.nodePortHttp=30095 \
  --set configs.params."server\.insecure"=true \
  --wait

echo "AEGIS_K3S_CNCF_READY=true" | tee /var/log/aegis-bootstrap.done
