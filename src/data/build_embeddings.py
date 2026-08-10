"""
Script: runs the whole dataset through CLIP and saves embeddings to disk.
Run from the project root: python -m src.data.build_embeddings
"""

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import ARTIFACTS_DIR, EMBEDDINGS_PATH, EMBEDDING_IDS_PATH, IMAGES_DIR
from src.data.dataset import load_and_filter_dataframe
from src.models.embedder import load_clip_model, get_image_embedding


def build_embeddings():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = load_and_filter_dataframe()
    print(f"Total images to process: {len(df)}")

    clip_model, clip_preprocess = load_clip_model(device)

    embeddings = []
    valid_ids = []

    for img_id in tqdm(df["id"].values, desc="Generating embeddings"):
        img_path = IMAGES_DIR / f"{img_id}.jpg"
        try:
            emb = get_image_embedding(img_path, clip_model, clip_preprocess, device)
            embeddings.append(emb)
            valid_ids.append(img_id)
        except Exception as e:
            print(f"Skipping {img_id}: {e}")

    embeddings = np.array(embeddings)
    print(f"Final embeddings array shape: {embeddings.shape}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)

    pd.DataFrame({"id": valid_ids}).to_csv(EMBEDDING_IDS_PATH, index=False)

    print(f"Saved: {EMBEDDINGS_PATH}")
    print(f"Saved: {EMBEDDING_IDS_PATH}")


if __name__ == "__main__":
    build_embeddings()
