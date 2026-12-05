from datasets import load_dataset
from pathlib import Path

output_dir = Path("evaluation/datasets/ibm_watsonx_docsqa")
output_dir.mkdir(parents=True, exist_ok=True)

print("Downloading corpus...", flush=True)

corpus = load_dataset(
    "ibm-research/watsonxDocsQA",
    "corpus",
    split="train"
)

print("Downloading QA training split...", flush=True)

qa_train = load_dataset(
    "ibm-research/watsonxDocsQA",
    "question_answers",
    split="train"
)

print("Downloading QA test split...", flush=True)

qa_test = load_dataset(
    "ibm-research/watsonxDocsQA",
    "question_answers",
    split="test"
)

corpus.to_parquet(output_dir / "corpus.parquet")
qa_train.to_parquet(output_dir / "qa_train.parquet")
qa_test.to_parquet(output_dir / "qa_test.parquet")

print("\nCorpus columns:", corpus.column_names)
print("Corpus count:", len(corpus))

print("\nQA columns:", qa_train.column_names)
print("QA train count:", len(qa_train))
print("QA test count:", len(qa_test))

print("\nCorpus sample:")
print(corpus[0])

print("\nQA sample:")
print(qa_train[0])

print("\nDownload completed!")
