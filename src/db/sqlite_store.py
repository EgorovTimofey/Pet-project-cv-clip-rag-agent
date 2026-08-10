"""
SQLite-based metadata store: schema creation + data loading.

Standing in for PostgreSQL+pgvector in this MVP. SQLite ships with Python
(no server process, no Docker, no network drivers) and still gives real
SQL — CREATE TABLE, structured WHERE-clause filtering, indexes. The one
thing it doesn't do natively is vector similarity search, which is why
that part lives separately in src/search/vector_search.py as a numpy-based
cosine similarity index loaded from the CLIP embeddings file. The agent's
SQL tool queries this database; its vector-search tool queries that index;
together they cover the same ground pgvector would have in one table.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    SQLITE_DB_PATH,
    STYLES_CSV_PATH,
    EMBEDDINGS_PATH,
    EMBEDDING_IDS_PATH,
)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    article_type TEXT,
    base_colour TEXT,
    gender TEXT,
    season TEXT,
    master_category TEXT
);
"""

CREATE_INDEXES_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_article_type ON products(article_type);",
    "CREATE INDEX IF NOT EXISTS idx_base_colour ON products(base_colour);",
    "CREATE INDEX IF NOT EXISTS idx_gender ON products(gender);",
    "CREATE INDEX IF NOT EXISTS idx_season ON products(season);",
    "CREATE INDEX IF NOT EXISTS idx_master_category ON products(master_category);",
]


def get_connection() -> sqlite3.Connection:
    Path(SQLITE_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def create_schema() -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(CREATE_TABLE_SQL)
    for stmt in CREATE_INDEXES_SQL:
        cur.execute(stmt)
    conn.commit()
    conn.close()
    print("Schema created successfully")


def load_metadata_with_embeddings() -> pd.DataFrame:
    """
    Joins full product metadata with generated embeddings, keeping only
    products that actually have an embedding (inner join on id).
    """
    styles_df = pd.read_csv(
        STYLES_CSV_PATH,
        on_bad_lines="skip",
        usecols=["id", "articleType", "baseColour", "gender", "season", "masterCategory"],
    )

    embeddings = np.load(EMBEDDINGS_PATH)
    embedding_ids_df = pd.read_csv(EMBEDDING_IDS_PATH)
    embedding_ids_df["embedding"] = list(embeddings)

    merged = styles_df.merge(embedding_ids_df, on="id", how="inner")
    return merged


def load_into_db() -> None:
    """
    Loads metadata (not embeddings — those go to the vector index, see
    src/search/vector_search.py) into the SQLite products table.
    """
    df = load_metadata_with_embeddings()
    print(f"Loading {len(df)} products into SQLite")

    conn = get_connection()
    cur = conn.cursor()

    rows = [
        (
            int(row["id"]),
            row["articleType"],
            row["baseColour"],
            row["gender"],
            row["season"],
            row["masterCategory"],
        )
        for _, row in df.iterrows()
    ]

    cur.executemany(
        """
        INSERT INTO products (id, article_type, base_colour, gender, season, master_category)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            article_type = excluded.article_type,
            base_colour = excluded.base_colour,
            gender = excluded.gender,
            season = excluded.season,
            master_category = excluded.master_category
        """,
        rows,
    )

    conn.commit()
    conn.close()
    print("Done")


def filter_products(
    article_type: str | None = None,
    base_colour: str | None = None,
    gender: str | None = None,
    season: str | None = None,
    master_category: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """
    Structured SQL filter over product metadata. Any argument left as None
    is not filtered on. This is what the agent's SQL tool calls.
    """
    conditions = []
    params: list = []

    for column, value in [
        ("article_type", article_type),
        ("base_colour", base_colour),
        ("gender", gender),
        ("season", season),
        ("master_category", master_category),
    ]:
        if value:
            conditions.append(f"{column} LIKE ?")
            params.append(f"%{value}%")

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    query = f"SELECT * FROM products {where_clause} LIMIT ?"
    params.append(limit)

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(query, params)
    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return rows


if __name__ == "__main__":
    create_schema()
