# AegisRCA Load & Scalability Testing (`k6` + `Locust`)

We split scalability testing into two cost-controlled layers so we can prove real Kubernetes HPA/KEDA autoscaling and API routing performance without paying LLM fees for thousands of synthetic HTTP requests.

## Layer 1 — High-RPS API, Routing & Kubernetes HPA Autoscaling (`$0` LLM Cost)
Deploy the API with `GATEWAY_MODE=deterministic_stub` and `STUB_LATENCY_MS=120`. Every request still runs real FastAPI routing, LangGraph orchestration, MCP tool calls, PostgreSQL reads/writes, SSE frames, and Prometheus metrics while keeping OpenRouter spend at `$0.00`.

### Option A: Grafana k6 (via Docker — zero local install)
```powershell
docker run --rm -i -e BASE_URL="http://<AWS_IP>:30080/api" grafana/k6 run - < evals/loadtest/k6_scale_test.js
```

### Option B: Locust (Python Web UI at `http://localhost:8089`)
```powershell
uv run --with locust locust -f evals/loadtest/locustfile.py --host "http://<AWS_IP>:30080/api"
```

Watch Kubernetes HPA autoscale live during the test:
```bash
kubectl -n aegis-rca get hpa,pods -w
```

## Layer 2 — Bounded Live-LLM Concurrency Test (`~$0.05` total)
Switch `GATEWAY_MODE=live` with `MAX_COST_USD=0.25` and run a bounded 5-VU k6 burst (`k6 run --vus 5 --duration 30s`) to verify OpenRouter `429` retry/backoff, fallback chains, per-incident cost isolation, and PostgreSQL checkpoint locking under real concurrent investigations.
