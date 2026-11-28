"""Pretrained sentence embeddings for job_title (alternative to the one-hot title columns).

Every distinct job title is passed once through a pretrained sentence-embedding model
(all-MiniLM-L6-v2, 384 values per title). The model is used as it is: nothing is fitted on
our data, so development and 2025 titles are treated in the same way and a title that never
appeared in development still gets a vector.

Output: data/processed/job_title_embeddings.csv (one row per distinct title).
Run after preprocess.py:  python src/title_embeddings.py
"""
import pandas as pd

import preprocess as pp

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OUT = pp.PROCESSED / "job_title_embeddings.csv"


def build_lookup():
    """One unit-length embedding vector per distinct job title in the cleaned snapshot."""
    #imported here so the loaders below work without the embedding library installed
    from sentence_transformers import SentenceTransformer
    clean, _ = pp.clean_rows(pp.load_snapshot())
    titles = sorted(clean["job_title"].unique())
    vectors = SentenceTransformer(MODEL_NAME).encode(titles, normalize_embeddings=True)
    columns = [f"title_emb_{i:03d}" for i in range(vectors.shape[1])]
    return pd.DataFrame(vectors, index=pd.Index(titles, name="job_title"), columns=columns)


def load_lookup():
    return pd.read_csv(OUT, index_col="job_title", keep_default_na=False)


def load_with_embeddings(task="regression", split="dev"):
    """A final dataset with the one-hot job_title columns replaced by the 384 embedding columns."""
    data = pd.read_csv(pp.PROCESSED / f"{task}_{split}.csv")
    clean, _ = pp.clean_rows(pp.load_snapshot())
    dev, test = pp.split_by_year(clean)                      #same row order as the exported files
    titles = (dev if split == "dev" else test)["job_title"]
    onehot_title = [c for c in data.columns if c.startswith("job_title__")]
    emb = load_lookup().loc[titles].reset_index(drop=True)
    position = data.columns.get_loc(onehot_title[0])
    rest = data.drop(columns=onehot_title)
    return pd.concat([rest.iloc[:, :position], emb, rest.iloc[:, position:]], axis=1)


def main():
    lookup = build_lookup()
    lookup.round(6).to_csv(OUT)
    print(f"Saved {lookup.shape[0]} titles x {lookup.shape[1]} values to {OUT.name}")


if __name__ == "__main__":
    main()
