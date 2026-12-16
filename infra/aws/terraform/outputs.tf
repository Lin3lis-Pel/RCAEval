output "instance_id" {
  description = "EC2 instance ID running the AegisRCA k3s cluster."
  value       = aws_instance.k3s_node.id
}

output "public_ip" {
  description = "Public IPv4 address of the AegisRCA Kubernetes node."
  value       = aws_instance.k3s_node.public_ip
}

output "ecr_repositories" {
  description = "Amazon ECR repository URLs for API, UI, and Streaming images."
  value       = { for k, v in aws_ecr_repository.services : k => v.repository_url }
}

output "dashboard_url" {
  description = "Direct NodePort URL for the AegisRCA SRE Dashboard UI."
  value       = "http://${aws_instance.k3s_node.public_ip}:30080"
}

output "grafana_url" {
  description = "Direct NodePort URL for Grafana Observability dashboards."
  value       = "http://${aws_instance.k3s_node.public_ip}:30090"
}
