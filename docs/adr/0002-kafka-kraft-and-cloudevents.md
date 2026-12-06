# ADR-0002: Apache Kafka (KRaft Mode) and CloudEvents v1.0 Alerts

* **Status:** Accepted
* **Date:** 2026-12-06

## Context
To simulate realistic production incident detection on the 20% held-out `RCAEval` split, telemetry (`metrics`, `logs`, `traces`) must be decoupled from downstream storage, anomaly detection, and agent investigation. Alert payloads should also follow a cloud-native event contract rather than ad-hoc JSON.

## Decision
1. Run **Apache Kafka in KRaft mode** (`apache/kafka:3.9.0`) locally via Docker Compose, eliminating ZooKeeper operational overhead while keeping standard Kafka client semantics.
2. Separate streams into four topics: `telemetry.metrics`, `telemetry.logs`, `telemetry.traces`, and `incidents.alerts`.
3. Wrap messages published to `incidents.alerts` in the CNCF **CloudEvents v1.0** JSON specification (`specversion`, `id`, `source`, `type`, `time`, `datacontenttype`, `data`).

## Consequences
* **Positive:** Single-container Kafka broker locally with predictable RAM limits; straightforward migration path to GCP Managed Service for Apache Kafka (or GCP Pub/Sub behind a thin broker interface); CloudEvents payloads interoperate cleanly with CNCF event tooling.
* **Tradeoff:** Slightly heavier local startup time (~10-15s) than Redis Streams, mitigated by explicit Docker healthchecks and memory caps.
