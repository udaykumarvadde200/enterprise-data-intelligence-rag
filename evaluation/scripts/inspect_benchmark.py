import pandas as pd

base = "evaluation/datasets/ibm_watsonx_docsqa"

train = pd.read_parquet(f"{base}/qa_train.parquet")
test = pd.read_parquet(f"{base}/qa_test.parquet")
corpus = pd.read_parquet(f"{base}/corpus.parquet")

print("=== QA DATASET ===")
print("Train:", len(train))
print("Test:", len(test))

print("\n=== DOCUMENT ID FIELD ===")
print(train["correct_answer_document_ids"].head(10).to_string(index=False))

print("\n=== MISSING VALUES ===")
print("Train:\n", train.isnull().sum())
print("\nCorpus:\n", corpus.isnull().sum())

print("\n=== QA LENGTHS ===")
print("Question length:\n", train["question"].str.len().describe())
print("\nAnswer length:\n", train["correct_answer"].str.len().describe())
print("\nContext length:\n", train["ground_truths_contexts"].str.len().describe())

print("\n=== DOCUMENT ID MATCHING ===")
corpus_ids = set(corpus["doc_id"])
for _, row in train.head(10).iterrows():
    doc_id = row["correct_answer_document_ids"]
    print(row["question_id"], "MATCH:", doc_id in corpus_ids, "| ID:", doc_id)

