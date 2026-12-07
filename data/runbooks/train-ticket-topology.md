---
doc_id: topo-train-ticket
doc_type: topology
system: tt
fault_category: all
title: Train Ticket Microservice Service Topology
---

# Train Ticket (`tt`) Dependency Graph

Train Ticket is a Spring Boot / REST microservice railway booking system with dedicated MongoDB/MySQL backing stores:

* `ts-ui-dashboard` -> `ts-auth-service`, `ts-travel-service`, `ts-travel2-service`, `ts-preserve-service`, `ts-order-service`, `ts-cancel-service`, `ts-admin-basic-info-service`, `ts-admin-order-service`, `ts-admin-route-service`, `ts-admin-travel-service`, `ts-admin-user-service`
* `ts-preserve-service` -> `ts-security-service`, `ts-user-service`, `ts-contacts-service`, `ts-travel-service`, `ts-seat-service`, `ts-order-service`, `ts-food-service`, `ts-consign-service`, `ts-assurance-service`, `ts-station-service`
* `ts-travel-service` -> `ts-route-service`, `ts-train-service`, `ts-basic-service`, `ts-seat-service`, `ts-order-service`, `ts-ticketinfo-service`
* `ts-basic-service` -> `ts-station-service`, `ts-train-service`, `ts-route-service`, `ts-price-service`
* `ts-inside-payment-service` -> `ts-order-service`, `ts-payment-service`
* Stateful stores follow `<service>-mongo` / `<service>-mysql` naming (e.g., `ts-auth-mongo`, `ts-order-mongo`, `ts-food-mysql`).

## Triage Heuristics
* Train Ticket trace `statusCode` is frequently null; rely on span `duration_ms` spikes, `latency-90` / `error` metrics, and Spring Boot `ERROR` / stack-trace log templates in `ts-*` containers.
* Distinguish root-cause leaf services (such as `ts-route-service`, `ts-auth-service`, `ts-station-service`) from upstream aggregators (`ts-preserve-service`, `ts-travel-service`, `ts-ui-dashboard`).
