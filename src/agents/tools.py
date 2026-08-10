"""
LangChain tools the agent can call:
  - filter_products: structured SQL filtering over product metadata
  - search_similar_products: semantic search via CLIP text embedding + cosine similarity

Kept as plain functions decorated with @tool — LangChain reads each
function's docstring and type hints to build the schema it shows the LLM,
so the docstrings below aren't just comments, they're part of the tool's
interface.
"""

from typing import Optional

from langchain_core.tools import tool

from src.db.sqlite_store import filter_products as _filter_products
from src.search.vector_search import get_vector_store


@tool
def filter_products(
    article_type: Optional[str] = None,
    base_colour: Optional[str] = None,
    gender: Optional[str] = None,
    season: Optional[str] = None,
    master_category: Optional[str] = None,
) -> str:
    """
    Search the product catalog by structured attributes. Use this when the
    user's request mentions concrete filters: a category (e.g. "jackets",
    "shoes"), a colour, a gender (Men/Women/Unisex), a season, or a
    top-level category (Apparel/Footwear/Accessories). Leave any argument
    unset if the user didn't mention it — do not guess values.
    """
    results = _filter_products(
        article_type=article_type,
        base_colour=base_colour,
        gender=gender,
        season=season,
        master_category=master_category,
        limit=10,
    )
    if not results:
        return "No products matched those filters."
    lines = [
        f"id={r['id']}: {r['article_type']}, {r['base_colour']}, {r['gender']}, {r['season']}"
        for r in results
    ]
    return "\n".join(lines)


@tool
def search_similar_products(query_text: str) -> str:
    """
    Semantic visual search: finds products whose appearance matches a
    free-text description (e.g. "black leather jacket", "summer floral
    dress"), using CLIP text-image similarity rather than exact keyword
    matching. Use this when the user describes a look or style rather
    than a specific structured filter, or when filter_products returned
    nothing useful.
    """
    from src.models.embedder import load_clip_model, get_text_embedding
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_clip_model(device)
    query_embedding = get_text_embedding(query_text, model, device)

    store = get_vector_store()
    results = store.search(query_embedding, top_k=5)

    lines = [f"id={r['id']}: similarity={r['similarity']:.3f}" for r in results]
    return "\n".join(lines)


AGENT_TOOLS = [filter_products, search_similar_products]
