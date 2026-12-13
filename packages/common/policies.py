"""Shared fault-classification and remediation alignment policies.

Centralized in `packages/common` so both `services/mcp_server` (signal correlation and
hypothesis self-evaluation) and `services/api` (deterministic verifier and policy gate)
share one single source of truth without cross-service imports or policy drift.
"""

from __future__ import annotations

FAULT_FAMILY_MAP: dict[str, str] = {
    "cpu": "resource",
    "mem": "resource",
    "memory": "resource",
    "disk": "resource",
    "delay": "network",
    "loss": "network",
    "socket": "network",
    "f1": "code",
    "f2": "code",
    "f3": "code",
    "f4": "code",
    "f5": "code",
}

FAULT_TO_ACTION_NAMES: dict[str, tuple[str, ...]] = {
    "cpu": ("scale_replicas", "restart_service"),
    "mem": ("scale_replicas", "restart_service"),
    "memory": ("scale_replicas", "restart_service"),
    "disk": ("scale_replicas", "restart_service"),
    "delay": ("apply_circuit_breaker", "restart_service"),
    "loss": ("apply_circuit_breaker", "restart_service"),
    "socket": ("apply_circuit_breaker", "restart_service"),
    "f1": ("rollback_release",),
    "f2": ("rollback_release",),
    "f3": ("rollback_release",),
    "f4": ("rollback_release",),
    "f5": ("rollback_release",),
}

FAMILY_DEFAULT_ACTIONS: dict[str, tuple[str, ...]] = {
    "code": ("rollback_release",),
    "resource": ("scale_replicas", "restart_service"),
    "network": ("apply_circuit_breaker", "restart_service"),
}

GRPC_CODE_LABELS: dict[int, str] = {
    2: "UNKNOWN (code_bug)",
    3: "INVALID_ARGUMENT (code_bug)",
    4: "DEADLINE_EXCEEDED (timeout/network_or_saturation)",
    12: "UNIMPLEMENTED (code_bug)",
    13: "INTERNAL (code_bug)",
    14: "UNAVAILABLE (network_loss_or_crash)",
}

CODE_GRPC_CODES: frozenset[int] = frozenset({2, 3, 12, 13})
NETWORK_GRPC_CODES: frozenset[int] = frozenset({4, 14})
