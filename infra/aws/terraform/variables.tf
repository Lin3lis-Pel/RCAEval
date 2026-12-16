variable "aws_region" {
  description = "AWS region for AegisRCA deployment."
  type        = string
  default     = "eu-north-1"
}

variable "cluster_name" {
  description = "Prefix for AegisRCA Kubernetes node, IAM role, and security group."
  type        = string
  default     = "aegis-rca-k3s"
}

variable "instance_type" {
  description = "Free-Plan-eligible EC2 instance type (m7i-flex.large = 2 vCPU / 8 GB RAM, runs full CNCF k3s stack)."
  type        = string
  default     = "m7i-flex.large"
}

variable "ssh_public_key" {
  description = "SSH public key material authorized for ubuntu user."
  type        = string
}

variable "allowed_ssh_cidr" {
  description = "CIDR allowed for SSH (22) and kube-apiserver (6443). Restrict to your IP/32."
  type        = string
  default     = "0.0.0.0/0"
}
