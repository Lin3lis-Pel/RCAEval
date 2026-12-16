"""Locust multi-step SRE workflow load test for AegisRCA API, SSE, and HITL endpoints.

Run locally against Docker Compose or live AWS Kubernetes Ingress/NodePort:
    locust -f evals/loadtest/locustfile.py --host http://<AWS_PUBLIC_IP>:30080/api
"""

from __future__ import annotations

import random
import time

from locust import HttpUser, between, task


class AegisSREUser(HttpUser):
    """Simulates SRE operators browsing incidents, benchmarks, HITL queue, and triggering RCA."""

    wait_time = between(0.2, 0.8)

    @task(4)
    def check_health_and_incidents(self) -> None:
        self.client.get("/health", name="/health")
        self.client.get("/incidents?limit=20", name="/incidents")

    @task(2)
    def view_proposals_and_benchmarks(self) -> None:
        self.client.get("/proposals?limit=25", name="/proposals")
        self.client.get("/benchmarks", name="/benchmarks")

    @task(1)
    def trigger_investigation_and_review(self) -> None:
        incident_id = f"locust-{int(time.time() * 1000)}-{random.randint(100, 999)}"
        payload = {
            "case_id": "re2ob_checkoutservice_delay_3",
            "system": "ob",
            "affected_services": ["frontend", "checkoutservice"],
            "trigger_signals": ["latency_p95_spike"],
            "severity": "high",
            "auto_dry_run": False,
        }
        with self.client.post(
            f"/incidents/{incident_id}/investigate",
            json=payload,
            name="/incidents/:id/investigate",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:120]}")
                return
            data = resp.json()
            proposal = data.get("proposal")
            if proposal and proposal.get("status") == "pending_approval":
                pid = proposal["proposal_id"]
                self.client.post(
                    f"/proposals/{pid}/decision",
                    json={
                        "decision": "approve",
                        "actor": "locust-sre",
                        "note": "Automated load-test approval",
                    },
                    name="/proposals/:id/decision",
                )
