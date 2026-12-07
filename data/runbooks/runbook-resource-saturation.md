---
doc_id: runbook-resource-saturation
doc_type: runbook
system: all
fault_category: resource
title: SRE Runbook — CPU, Memory, and Disk I/O Saturation
---

# Resource Saturation (`cpu`, `mem`, `disk`)

## Detection Signals
* **CPU Hog (`cpu`):** Target container `<service>_cpu` jumps sharply above pre-fault baseline (`z-score > 4`), followed by downstream `latency-50` / `latency-90` inflation and gRPC/HTTP timeouts in upstream callers.
* **Memory Leak / Pressure (`mem`):** Target `<service>_mem` climbs steeply toward container limits, triggering GC pauses, latency spikes, or `OOMKilled` restarts.
* **Disk I/O Saturation (`disk`):** Target `<service>_diskio` spikes sharply with elevated tail latency (`latency-90`) on persistence or logging paths.

## Remediation Steps
1. Verify the earliest service exhibiting resource saturation before upstream latency cascaded.
2. Check recent deployments, horizontal pod autoscaler (HPA) ceilings, and container CPU/memory limits.
3. Mitigate immediately by scaling replicas horizontally or recycling saturated pods; capture CPU/heap profile (`pprof`/JFR) before termination for root-cause fix.
4. For disk I/O faults, throttle noisy debug logging, check PVC IOPS quotas, and isolate stateful workloads.
