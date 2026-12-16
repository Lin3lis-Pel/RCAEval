<#
.SYNOPSIS
    Idempotently tears down ONLY AegisRCA Phase 7 AWS resources in eu-north-1.
    Never touches unrelated EC2 instances or repositories.
#>
param(
    [string]$Region = "eu-north-1",
    [string]$ClusterName = "aegis-rca-k3s"
)

$ErrorActionPreference = "Continue"

Write-Host "1. Terminating EC2 instances tagged Name=$ClusterName ..."
$instanceIds = aws ec2 describe-instances --region $Region `
    --filters "Name=tag:Name,Values=$ClusterName" "Name=instance-state-name,Values=pending,running,stopping,stopped" `
    --query "Reservations[].Instances[].InstanceId" --output text
if ($instanceIds) {
    aws ec2 terminate-instances --region $Region --instance-ids $instanceIds.Split() | Out-Null
    Write-Host "   Waiting for termination ($instanceIds)..."
    aws ec2 wait instance-terminated --region $Region --instance-ids $instanceIds.Split()
}

Write-Host "2. Deleting ECR repositories (aegis-rca-api, aegis-rca-ui, aegis-rca-streaming) ..."
foreach ($repo in @("aegis-rca-api", "aegis-rca-ui", "aegis-rca-streaming")) {
    aws ecr delete-repository --region $Region --repository-name $repo --force 2>$null | Out-Null
}

Write-Host "3. Deleting Security Group ($ClusterName-sg) and Key Pair ($ClusterName-key) ..."
$sgId = aws ec2 describe-security-groups --region $Region --group-names "$ClusterName-sg" --query "SecurityGroups[0].GroupId" --output text 2>$null
if ($sgId -and $sgId -ne "None") {
    aws ec2 delete-security-group --region $Region --group-id $sgId | Out-Null
}
aws ec2 delete-key-pair --region $Region --key-name "$ClusterName-key" 2>$null | Out-Null

Write-Host "4. Removing IAM Instance Profile and Role ($ClusterName-node-role) ..."
aws iam remove-role-from-instance-profile --instance-profile-name "$ClusterName-node-profile" --role-name "$ClusterName-node-role" 2>$null | Out-Null
aws iam delete-instance-profile --instance-profile-name "$ClusterName-node-profile" 2>$null | Out-Null
aws iam detach-role-policy --role-name "$ClusterName-node-role" --policy-arn "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly" 2>$null | Out-Null
aws iam delete-role --role-name "$ClusterName-node-role" 2>$null | Out-Null

Write-Host "Done! All AegisRCA Phase 7 AWS resources in $Region have been cleaned up."
