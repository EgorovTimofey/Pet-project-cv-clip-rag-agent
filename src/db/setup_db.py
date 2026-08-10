"""
One-shot setup: creates the schema and loads data. Run once after
build_embeddings.py has produced the embeddings.
Run from project root: python -m src.db.setup_db
"""

from src.db.sqlite_store import create_schema, load_into_db

if __name__ == "__main__":
    create_schema()
    load_into_db()
