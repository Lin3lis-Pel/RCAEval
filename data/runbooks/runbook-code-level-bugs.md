---
doc_id: runbook-code-level-bugs
doc_type: runbook
system: all
fault_category: code
title: SRE Runbook — Application Code-Level Faults (RE3 f1-f5)
---

# Code-Level Application Bugs (`f1`, `f2`, `f3`, `f4`, `f5`)

## Detection Signals
* Unlike infrastructure faults, code-level bugs often occur with **normal CPU, memory, and disk utilization**.
* Primary indicators are:
  * Non-zero gRPC `statusCode` (e.g., `12 UNIMPLEMENTED`, `14 UNAVAILABLE`, `2 UNKNOWN`, `4 DEADLINE_EXCEEDED`) or HTTP `5xx` error bursts in traces.
  * Distinct error log templates and exception stack traces localized to a single container (`container_name`), including `NullPointerException`, serialization errors, bad dependency calls, or unexpected handler failures.
  * Elevated `<service>_error` rate or `<service>_latency-90` isolated to a specific `operationName` / endpoint.

## Remediation Steps
1. Correlate failing trace spans (`parentSpanID -> spanID`) with the deepest container emitting novel Drain3 error templates.
2. Inspect stack traces and operation names to isolate the faulty handler or release commit.
3. Execute an immediate canary rollback or feature-flag kill switch to restore SLOs.
4. Add regression tests covering the failing request path and error-handling boundary before re-deploying.
