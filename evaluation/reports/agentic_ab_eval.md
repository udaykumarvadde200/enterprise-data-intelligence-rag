# Agentic RAG A/B Evaluation

- Generated: `2026-12-12T11:50:06.452523+00:00`
- Sample size: `8`

| Mode | Passed | Pass Rate | Retries Triggered | Retry Recoveries | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Single-Pass (`AGENTIC_RAG_ENABLED=false`) | 4/8 | 50.0% | 0 | 0 | 1226.7 |
| Agentic CRAG (`AGENTIC_RAG_ENABLED=true`) | 7/8 | 87.5% | 6 | 5 | 2200.85 |
