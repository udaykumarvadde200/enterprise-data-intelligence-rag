import pandas as pd
from pathlib import Path

folder = Path("evaluation/datasets/ibm_watsonx_docsqa")

for name in ["corpus", "qa_train", "qa_test"]:
    df = pd.read_parquet(folder / f"{name}.parquet")
    df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{name}.csv created — {len(df)} rows")

