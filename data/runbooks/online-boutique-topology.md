---
doc_id: topo-online-boutique
doc_type: topology
system: ob
fault_category: all
title: Online Boutique Microservice Service Topology
---

# Online Boutique (`ob`) Dependency Graph

Online Boutique is a gRPC-based e-commerce microservice application behind `frontend`:

* `frontend` -> `adservice`, `cartservice`, `checkoutservice`, `currencyservice`, `productcatalogservice`, `recommendationservice`, `shippingservice`
* `checkoutservice` -> `cartservice`, `currencyservice`, `emailservice`, `paymentservice`, `productcatalogservice`, `shippingservice`
* `recommendationservice` -> `productcatalogservice`
* `cartservice` -> `redis`

## Triage Heuristics
* Latency or gRPC `DEADLINE_EXCEEDED` (code 4) / `UNAVAILABLE` (code 14) on `frontend` or `checkoutservice` frequently reflects a downstream fault in `cartservice`, `currencyservice`, `paymentservice`, `productcatalogservice`, `shippingservice`, or `emailservice`.
* Always walk child spans (`parentSpanID -> spanID`) toward the deepest leaf service showing elevated duration, CPU/memory/socket saturation, or error log templates.
