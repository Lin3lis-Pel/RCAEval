---
doc_id: runbook-network-faults
doc_type: runbook
system: all
fault_category: network
title: SRE Runbook — Network Delay, Packet Loss, and Socket Exhaustion
---

# Network & Transport Faults (`delay`, `loss`, `socket`)

## Detection Signals
* **Network Delay (`delay`):** Marked increase in `<service>_latency-50` and `<service>_latency-90` and distributed trace span `duration_ms` without proportional CPU or memory spikes on the target pod. Upstream callers report `DeadlineExceeded` (gRPC code 4) or HTTP read timeouts.
* **Packet Loss (`loss`):** Retries, TCP retransmissions, intermittent `Unavailable` (gRPC code 14) or `SocketTimeoutException` logs, elevated `<service>_error` and tail latency (`latency-90`).
* **Socket Exhaustion (`socket`):** Rapid surge in `<service>_socket` metric alongside `connection refused`, `too many open files`, or connection-pool exhaustion errors in container logs.

## Remediation Steps
1. Compare leaf span duration against CPU/memory metrics to separate network latency from compute saturation.
2. Inspect CNI/service-mesh policies, node network interface errors, and kernel `conntrack` / ephemeral port limits.
3. Enforce bounded HTTP/gRPC client timeouts, connection pooling, and jittered retries with circuit breakers.
4. Drain or reschedule pods off degraded nodes if packet loss persists at the host NIC layer.
