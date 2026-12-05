# Agentic RAG A/B Evaluation

- Generated: `2026-12-05T15:57:04.358573+00:00`
- Sample size: `8`

| Mode | Passed | Pass Rate | Retries Triggered | Retry Recoveries | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Single-Pass (`AGENTIC_RAG_ENABLED=false`) | 3/8 | 37.5% | 0 | 0 | 1872.08 |
| Agentic CRAG (`AGENTIC_RAG_ENABLED=true`) | 8/8 | 100.0% | 6 | 6 | 2098.22 |
