# Experiment A — Controlled Generator/Verifier Comparison (`qa_train`, `n=45`)

- **Frozen contexts source:** `evaluation/experiments/exp_003_trace_train_n45/per_question_results.jsonl`
- **Controls:** `num_predict=512`, `num_ctx=4096`, `request_timeout=60`, `random_seed=42`, frozen judge `qwen2.5:7b` (`threshold=0.5`)
- **Methodological note:** `qwen2.5:3b` shares a model family with the `qwen2.5:7b` judge; interpret Config C generator scores accordingly. `qa_test` was NOT touched.

## Aggregate Summary

| Config | Gen / Verifier | Corr (All / NA) | Faith (All / NA) | Rel (All / NA) | CitP (All / NA) | CitR (All / NA) | Abstention (95% CI) | Gen Mean / p95 ms | Judge Err |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| A | `llama3.2:3b` / `llama3.2:3b` | 0.469 / 0.754 | 0.868 / 0.787 | 0.565 / 0.908 | 0.365 / 0.587 | 0.489 / 0.786 | 17/45 (0.378, [0.251, 0.524]) | 4499 / 11042 | 0 |
| B | `llama3.2:3b` / `qwen2.5:3b` | 0.564 / 0.819 | 0.895 / 0.847 | 0.624 / 0.905 | 0.479 / 0.696 | 0.578 / 0.839 | 14/45 (0.311, [0.195, 0.457]) | 4172 / 10733 | 0 |
| C | `qwen2.5:3b` / `qwen2.5:3b` | 0.360 / 0.623 | 0.969 / 0.944 | 0.524 / 0.907 | 0.407 / 0.705 | 0.422 / 0.731 | 19/45 (0.422, [0.290, 0.567]) | 3030 / 11489 | 4 |

# A vs B — Verifier Upgrade Impact

- **Baseline:** `A_llama_llama`
- **Improved:** `B_llama_qwen`

| Metric | Baseline | Improved | Abs. Change | Rel. % | 95% Paired CI | n | Status |
|---|---:|---:|---:|---:|---|---:|---|
| `answer_correctness` | 0.469 | 0.564 | +0.096 | +20.4% | [-0.044, +0.247] | 45 | `inconclusive` |
| `faithfulness` | 0.868 | 0.895 | +0.027 | +3.1% | [-0.043, +0.095] | 45 | `inconclusive` |
| `answer_relevancy` | 0.565 | 0.624 | +0.059 | +10.4% | [-0.097, +0.220] | 45 | `inconclusive` |
| `citation_precision` | 0.365 | 0.479 | +0.114 | +31.2% | [-0.017, +0.253] | 45 | `inconclusive` |
| `citation_recall` | 0.489 | 0.578 | +0.089 | +18.2% | [-0.089, +0.267] | 45 | `inconclusive` |
| `claim_citation_coverage` | 0.622 | 0.689 | +0.067 | +10.7% | [-0.111, +0.267] | 45 | `inconclusive` |
| `total_ms` | 4499.081 | 4172.124 | -326.957 | -7.3% | [-1119.184, +488.328] | 45 | `inconclusive` |

# B vs C — Generator Upgrade Impact

- **Baseline:** `B_llama_qwen`
- **Improved:** `C_qwen_qwen`

| Metric | Baseline | Improved | Abs. Change | Rel. % | 95% Paired CI | n | Status |
|---|---:|---:|---:|---:|---|---:|---|
| `answer_correctness` | 0.564 | 0.360 | -0.204 | -36.2% | [-0.340, -0.064] | 45 | `regressed` |
| `faithfulness` | 0.923 | 0.969 | +0.046 | +5.0% | [-0.015, +0.112] | 42 | `inconclusive` |
| `answer_relevancy` | 0.624 | 0.524 | -0.100 | -16.0% | [-0.263, +0.071] | 45 | `inconclusive` |
| `citation_precision` | 0.479 | 0.407 | -0.072 | -15.0% | [-0.237, +0.091] | 45 | `inconclusive` |
| `citation_recall` | 0.578 | 0.422 | -0.156 | -26.9% | [-0.356, +0.044] | 45 | `inconclusive` |
| `claim_citation_coverage` | 0.689 | 0.578 | -0.111 | -16.1% | [-0.289, +0.067] | 45 | `inconclusive` |
| `total_ms` | 4172.124 | 3029.647 | -1142.477 | -27.4% | [-1970.003, -363.238] | 45 | `regressed` |

# A vs C — Combined System Impact

- **Baseline:** `A_llama_llama`
- **Improved:** `C_qwen_qwen`

| Metric | Baseline | Improved | Abs. Change | Rel. % | 95% Paired CI | n | Status |
|---|---:|---:|---:|---:|---|---:|---|
| `answer_correctness` | 0.469 | 0.360 | -0.109 | -23.2% | [-0.244, +0.029] | 45 | `inconclusive` |
| `faithfulness` | 0.894 | 0.969 | +0.076 | +8.5% | [-0.003, +0.156] | 42 | `inconclusive` |
| `answer_relevancy` | 0.565 | 0.524 | -0.041 | -7.2% | [-0.214, +0.130] | 45 | `inconclusive` |
| `citation_precision` | 0.365 | 0.407 | +0.042 | +11.6% | [-0.120, +0.207] | 45 | `inconclusive` |
| `citation_recall` | 0.489 | 0.422 | -0.067 | -13.6% | [-0.244, +0.133] | 45 | `inconclusive` |
| `claim_citation_coverage` | 0.622 | 0.578 | -0.044 | -7.1% | [-0.222, +0.133] | 45 | `inconclusive` |
| `total_ms` | 4499.081 | 3029.647 | -1469.434 | -32.7% | [-2562.800, -450.156] | 45 | `regressed` |

## Per-Question Comparison Table (`n=45`)

| QID | A Abst | B Abst | C Abst | A Corr | B Corr | C Corr | A Faith | B Faith | C Faith |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `train_1` | `True` | `True` | `True` | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_2` | `False` | `True` | `False` | 0.80 | 0.00 | 0.80 | 0.40 | 1.00 | 1.00 |
| `train_3` | `True` | `False` | `True` | 0.00 | 0.80 | 0.00 | 1.00 | 0.75 | 1.00 |
| `train_4` | `True` | `True` | `True` | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_5` | `True` | `True` | `False` | 0.00 | 0.00 | 0.90 | 1.00 | 1.00 | 0.67 |
| `train_6` | `False` | `True` | `True` | 0.70 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_7` | `False` | `False` | `True` | 0.80 | 0.80 | 0.00 | 0.44 | 0.60 | 1.00 |
| `train_8` | `True` | `False` | `True` | 0.00 | 0.70 | 0.00 | 1.00 | 0.67 | 1.00 |
| `train_9` | `True` | `True` | `True` | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_10` | `False` | `True` | `False` | 0.70 | 0.00 | 0.20 | 0.25 | 1.00 | 1.00 |
| `train_11` | `False` | `True` | `False` | 0.20 | 0.00 | 0.20 | 0.50 | 1.00 | 1.00 |
| `train_12` | `False` | `False` | `False` | 0.90 | 0.90 | 0.20 | 0.50 | 0.50 | err |
| `train_13` | `False` | `False` | `False` | 0.80 | 0.80 | 0.90 | 1.00 | 1.00 | 1.00 |
| `train_14` | `False` | `True` | `True` | 0.70 | 0.00 | 0.00 | 0.80 | 1.00 | 1.00 |
| `train_15` | `False` | `False` | `False` | 0.90 | 0.90 | 0.80 | 1.00 | 1.00 | 1.00 |
| `train_16` | `False` | `False` | `False` | 0.80 | 0.80 | 0.70 | 1.00 | 1.00 | 1.00 |
| `train_17` | `True` | `False` | `False` | 0.00 | 1.00 | 0.90 | 1.00 | 1.00 | 1.00 |
| `train_18` | `True` | `False` | `False` | 0.00 | 0.70 | 0.30 | 1.00 | 0.67 | 1.00 |
| `train_19` | `False` | `False` | `True` | 0.80 | 0.80 | 0.00 | 0.81 | 0.67 | 1.00 |
| `train_20` | `False` | `False` | `False` | 0.90 | 0.90 | 0.90 | 1.00 | 1.00 | 1.00 |
| `train_21` | `False` | `False` | `False` | 0.80 | 0.80 | 0.70 | 1.00 | 1.00 | 1.00 |
| `train_22` | `True` | `True` | `False` | 0.00 | 0.00 | 0.20 | 1.00 | 1.00 | err |
| `train_23` | `True` | `False` | `True` | 0.00 | 0.90 | 0.00 | 1.00 | 0.25 | 1.00 |
| `train_24` | `False` | `False` | `False` | 0.70 | 0.70 | 0.20 | 1.00 | 1.00 | 1.00 |
| `train_25` | `False` | `False` | `False` | 0.90 | 0.80 | 0.70 | 1.00 | 1.00 | 1.00 |
| `train_26` | `False` | `False` | `False` | 1.00 | 1.00 | 0.90 | 1.00 | 1.00 | 1.00 |
| `train_27` | `False` | `True` | `True` | 0.70 | 0.00 | 0.00 | 0.38 | 1.00 | 1.00 |
| `train_28` | `True` | `False` | `True` | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_29` | `False` | `False` | `False` | 0.80 | 0.80 | 0.80 | 1.00 | 1.00 | 1.00 |
| `train_30` | `False` | `False` | `True` | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_31` | `False` | `False` | `True` | 0.40 | 0.30 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_32` | `True` | `False` | `True` | 0.00 | 0.90 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_33` | `False` | `False` | `False` | 0.20 | 0.20 | 0.20 | 0.00 | 0.00 | err |
| `train_34` | `False` | `False` | `False` | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 |
| `train_35` | `True` | `False` | `False` | 0.00 | 0.90 | 0.20 | 1.00 | 1.00 | 1.00 |
| `train_36` | `False` | `True` | `False` | 0.90 | 0.00 | 0.70 | 0.62 | 1.00 | 0.80 |
| `train_37` | `True` | `False` | `False` | 0.00 | 0.80 | 0.90 | 1.00 | 1.00 | 1.00 |
| `train_38` | `False` | `False` | `False` | 0.80 | 0.80 | 0.70 | 1.00 | 1.00 | 1.00 |
| `train_39` | `False` | `False` | `True` | 0.90 | 0.90 | 0.00 | 0.33 | 0.33 | 1.00 |
| `train_40` | `False` | `False` | `False` | 0.80 | 0.70 | 0.70 | 1.00 | 1.00 | 1.00 |
| `train_41` | `True` | `True` | `True` | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_42` | `True` | `False` | `False` | 0.00 | 0.80 | 0.80 | 1.00 | 0.83 | 0.25 |
| `train_43` | `True` | `False` | `False` | 0.00 | 1.00 | 0.90 | 1.00 | 1.00 | 1.00 |
| `train_44` | `False` | `True` | `True` | 0.20 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `train_45` | `False` | `False` | `True` | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
