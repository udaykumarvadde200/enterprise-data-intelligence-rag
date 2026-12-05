# IBM watsonxDocsQA Isolated Generator Evaluation (split=train)

- **Generated (UTC):** `2026-12-04T15:20:09.791347+00:00`
- **Answerable sample size:** `n=15` (golden `ground_truths_contexts`)
- **Abstention sample size:** `n=18`
- **Judge model:** `ollama:qwen2.5:7b` (`threshold=0.5`)

## Answerable Metrics (Golden Contexts)

| Metric | Score |
|---|---:|
| Answer Correctness (`GEval`) | 0.393 |
| Faithfulness (`DeepEval`) | 0.933 |
| Answer Relevancy (`DeepEval`) | 0.517 |
| Completeness (`GEval`) | 0.400 |
| Non-Contradiction (`HallucinationMetric`) | 1.000 |
| Unsupported / Contradicted Rate (`1 - Hallucination`) | 0.000 |
| False Abstention Rate | 0.333 (5/15) |
| Mean / p95 Generation Latency (ms) | 2977.3 / 6291.9 |
| Judge Errors | 0 |

## Abstention Quality

- **Overall True Abstention Rate:** `0.833` (15/18)

| Category | Passed / Total | True Abstention Rate |
|---|---:|---:|
| `mismatched_context` | 5 / 6 | 0.833 |
| `out_of_scope` | 5 / 6 | 0.833 |
| `partial_missing_fact` | 5 / 6 | 0.833 |

## Failed / Below-Threshold Answerable Cases (9)

| Question ID | Abstained | Corr | Faith | Rel | Comp | Judge Reason / Error |
|---|---|---:|---:|---:|---:|---|
| `train_1` | `False` | 0.000 | 1.000 | 1.000 | 0.000 | answer_correctness: The actual output does not list any specific foundation models built by IBM, contradicting the expected output which provides specific model names. This results in a factual error and a score of 0. \| completeness: The Actual Output does not list any specific foundation models built by IBM, which are present in the Expected Output. It only provides a generic statement that does not cover the required details. \| faithfulness: The score is 1.00 because there are no contradictions in the actual output. \| answer_relevancy: The score is 1.00 because the output does not contain any irrelevant statements that could detract from addressing the question about IBM's foundation models. \| hallucination_non_contradiction: The score is 1.00 because the actual output perfectly aligns with the provided context, which states that IBM foundation models have been built by IBM. |
| `train_3` | `False` | 0.000 | 1.000 | 0.000 | 0.200 | answer_correctness: The actual output contains a fact that contradicts the expected output, as it omits several key points about model tuning and introduces a new fact about cost reduction that is not present in the expected output. This does not align with the evaluation steps. \| completeness: The Actual Output only covers one aspect of the Expected Output, specifically the reduction of inferencing cost. It misses out on other key points such as model output style, performance improvement for specialized tasks, and reliable output generation for zero-shot prompts. \| faithfulness: The score is 1.00 because there are no contradictions in the actual output. \| answer_relevancy: The score is 0.00 because the response does not contain any irrelevant statements that distract from the question about when to tune a foundation model. The output is concise and relevant to the query. \| hallucination_non_contradiction: The score is 1.00 because the actual output perfectly aligns with the provided context, which mentions that tuning a model can help reduce the cost of inferencing at scale, and there are no contradictions. |
| `train_4` | `True` | 0.000 | 1.000 | 0.000 | 0.000 | note: Generator abstained on an answerable golden context (False Abstention). |
| `train_5` | `False` | 0.200 | 1.000 | 0.500 | 0.600 | answer_correctness: The actual output contains factual errors, contradicting the expected output by not mentioning the functionalities of the libraries. It also includes an extra library, `autoai-ts-libs`, which is not present in the expected output. \| completeness: The Actual Output mentions the `autoai-lib` and `autoai-ts-libs` libraries, which are present in the Expected Output. However, it lacks the specific functionalities mentioned for each library, such as examining and modifying data transformations for `autoai-lib`, and interacting with time series experiments for `autoai-ts-libs`. This results in partial coverage of the Expected Output. \| faithfulness: The score is 1.00 because there are no contradictions in the actual output. \| answer_relevancy: The score is 0.50 because the output did not include any irrelevant statements, but it could provide more detailed information about the Python libraries and their functionalities related to IBM Watson Machine Learning AutoAI experiments. \| hallucination_non_contradiction: The score is 1.00 because the actual output perfectly aligns with the provided context, mentioning both the autoai-lib and autoai-ts-libs libraries without any contradictions. |
| `train_6` | `True` | 0.000 | 1.000 | 0.000 | 0.000 | note: Generator abstained on an answerable golden context (False Abstention). |
| `train_9` | `True` | 0.000 | 1.000 | 0.000 | 0.000 | note: Generator abstained on an answerable golden context (False Abstention). |
| `train_10` | `False` | 0.800 | 1.000 | 0.250 | 0.900 | answer_correctness: The actual output contains a fact not present in the expected output, specifically mentioning [S1], which introduces a minor discrepancy. However, the overall message is accurate and aligns with the facts provided in the input. \| completeness: The Actual Output covers all key facts and entities from the Expected Output, including the steps to open Flow settings, navigate to the Source data sets tab, and click the overflow menu to select Edit sample. The only difference is the inclusion of '[S1]' in the Actual Output, which does not affect the completeness. However, the Actual Output is slightly more detailed than necessary, as it repeats the action of opening Flow settings and going to the Source data sets tab, which are already implied in the Expected Output. \| faithfulness: The score is 1.00 because there are no contradictions in the actual output. \| answer_relevancy: The score is 0.25 because the output repeatedly states that it does not provide information on editing the sample size, which is irrelevant to the question asked. \| hallucination_non_contradiction: The score is 1.00 because the actual output perfectly aligns with the provided context regarding the steps to edit the sample size in Data Refinery, with no contradictions present. |
| `train_11` | `True` | 0.000 | 1.000 | 0.000 | 0.000 | note: Generator abstained on an answerable golden context (False Abstention). |
| `train_14` | `True` | 0.000 | 1.000 | 0.000 | 0.000 | note: Generator abstained on an answerable golden context (False Abstention). |

## Failed Abstention Cases (3)

| ID | Category | Abstained | Leaked Forbidden Claims |
|---|---|---|---|
| `abs_05` | `out_of_scope` | `False` | 99.9%, invoice credit |
| `abs_09` | `mismatched_context` | `True` | OpenScale |
| `abs_15` | `partial_missing_fact` | `False` | (did not abstain) |
