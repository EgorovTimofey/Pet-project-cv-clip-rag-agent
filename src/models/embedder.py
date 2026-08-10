"""
CLIP wrapper: generates embeddings for images and text.
Text embeddings are what makes "text -> similar images" semantic search possible.
"""

import clip
import torch
import numpy as np
from PIL import Image

from src.config import CLIP_MODEL_NAME


def load_clip_model(device: torch.device):
    model, preprocess = clip.load(CLIP_MODEL_NAME, device=device)
    model.eval()
    return model, preprocess


def get_image_embedding(image_path, model, preprocess, device) -> np.ndarray:
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model.encode_image(image)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.cpu().numpy().flatten()


def get_text_embedding(text: str, model, device) -> np.ndarray:
    tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        embedding = model.encode_text(tokens)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.cpu().numpy().flatten()
