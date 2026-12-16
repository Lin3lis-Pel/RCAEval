import http from "k6/http";
import { check, sleep } from "k6";
import { Rate, Trend } from "k6/metrics";

const BASE_URL = (__ENV.BASE_URL || "http://localhost:8080/api").replace(/\/$/, "");
const ENABLE_INVESTIGATE = (__ENV.ENABLE_INVESTIGATE || "true") === "true";

const errorRate = new Rate("aegis_http_errors");
const investigateDuration = new Trend("aegis_investigate_duration_ms", true);

export const options = {
  stages: [
    { duration: "20s", target: 10 },
    { duration: "40s", target: 35 },
    { duration: "40s", target: 60 },
    { duration: "20s", target: 0 },
  ],
  thresholds: {
    aegis_http_errors: ["rate<0.02"],
    http_req_duration: ["p(95)<3000"],
  },
};

const PAYLOADS = [
  {
    case_id: "re2ob_checkoutservice_delay_3",
    system: "ob",
    affected_services: ["frontend", "checkoutservice"],
    trigger_signals: ["frontend_latency_p95_spike"],
    severity: "high",
    auto_dry_run: false,
  },
  {
    case_id: "re3ob_adservice_f3_2",
    system: "ob",
    affected_services: ["frontend", "adservice"],
    trigger_signals: ["grpc_unimplemented"],
    severity: "high",
    auto_dry_run: false,
  },
];

export default function () {
  const healthRes = http.get(`${BASE_URL}/health`);
  const okHealth = check(healthRes, { "health 200": (r) => r.status === 200 });
  errorRate.add(!okHealth);

  const listRes = http.get(`${BASE_URL}/incidents?limit=20`);
  const okList = check(listRes, { "incidents 200": (r) => r.status === 200 });
  errorRate.add(!okList);

  const benchRes = http.get(`${BASE_URL}/benchmarks`);
  const okBench = check(benchRes, { "benchmarks 200": (r) => r.status === 200 });
  errorRate.add(!okBench);

  // Trigger a bounded % of full agent investigations (run with GATEWAY_MODE=deterministic_stub
  // for $0 high-RPS HPA scale testing, or lower VUs for live OpenRouter concurrency testing).
  if (ENABLE_INVESTIGATE && Math.random() < 0.25) {
    const id = `k6-${__VU}-${__ITER}-${Date.now()}`;
    const body = JSON.stringify(PAYLOADS[(__VU + __ITER) % PAYLOADS.length]);
    const invRes = http.post(`${BASE_URL}/incidents/${id}/investigate`, body, {
      headers: { "Content-Type": "application/json" },
      timeout: "30s",
    });
    const okInv = check(invRes, { "investigate 200": (r) => r.status === 200 });
    errorRate.add(!okInv);
    investigateDuration.add(invRes.timings.duration);
  }

  sleep(0.3);
}
