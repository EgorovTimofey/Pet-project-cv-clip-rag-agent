"""
Central place for all project paths and settings.
Other modules import values from here instead of hardcoding paths.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
# Project root — computed automatically instead of a hardcoded absolute path,
# so the code works the same for anyone who clones the repo
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = DATA_DIR / "artifacts"

STYLES_CSV_PATH = RAW_DATA_DIR / "styles.csv"
IMAGES_DIR = RAW_DATA_DIR / "images"

CLASSIFIER_WEIGHTS_PATH = ARTIFACTS_DIR / "resnet50_fashion_classifier.pt"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "clip_embeddings.npy"
EMBEDDING_IDS_PATH = ARTIFACTS_DIR / "embedding_ids.csv"

# Model parameters
IMAGE_SIZE = 224
MIN_SAMPLES_PER_CATEGORY = 20  # the category filtering threshold from step 2.1

CLIP_MODEL_NAME = "ViT-B/32"

# ImageNet normalization stats (for ResNet50)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Database settings — SQLite instead of PostgreSQL+pgvector.
# No server/Docker/network layer needed; still real SQL (CREATE TABLE,
# structured WHERE-clause filtering, indexes). Swapping back to
# Postgres later only touches src/db and src/search — the agent/tools/app
# layers are storage-agnostic.
SQLITE_DB_PATH = DATA_DIR / "fashion_agent.db"

# Local OpenAI-compatible LLM server (LM Studio on CPU for a laptop demo;
# vLLM on a GPU box would use the same shape, different port/URL).
LLM_BASE_URL = "http://localhost:1234/v1"  # LM Studio default
LLM_MODEL_NAME = "qwen2.5-1.5b-instruct"   # must match the exact name shown in LM Studio's Local Server tab
LLM_API_KEY = "not-needed"  # local servers ignore this, but the client requires a value