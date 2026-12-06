param(
    [Parameter(Position = 0)]
    [ValidateSet("check", "lint", "format", "typecheck", "test", "integration", "up", "up-obs", "down")]
    [string]$Task = "check"
)

$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param([scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

switch ($Task) {
    "lint" {
        Invoke-Checked { uv run --no-sync ruff check . }
        Invoke-Checked { uv run --no-sync ruff format --check . }
    }
    "format" {
        Invoke-Checked { uv run --no-sync ruff check --fix . }
        Invoke-Checked { uv run --no-sync ruff format . }
    }
    "typecheck" {
        Invoke-Checked { uv run --no-sync mypy packages services }
    }
    "test" {
        Invoke-Checked { uv run --no-sync pytest tests/unit --cov=packages --cov=services --cov-report=term-missing }
    }
    "integration" {
        Invoke-Checked { uv run --no-sync pytest tests/integration -m integration }
    }
    "check" {
        Invoke-Checked { uv run --no-sync ruff check . }
        Invoke-Checked { uv run --no-sync ruff format --check . }
        Invoke-Checked { uv run --no-sync mypy packages services }
        Invoke-Checked { uv run --no-sync pytest tests/unit --cov=packages --cov=services --cov-report=term-missing }
    }
    "up" {
        Invoke-Checked { docker compose up -d }
    }
    "up-obs" {
        Invoke-Checked { docker compose --profile observability up -d }
    }
    "down" {
        Invoke-Checked { docker compose --profile observability down }
    }
}
