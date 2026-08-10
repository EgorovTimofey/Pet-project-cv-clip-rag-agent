"""
Builds the LangChain agent that ties the LLM (served locally via an
OpenAI-compatible endpoint — vLLM on a GPU box, or Ollama on CPU for a
laptop demo) together with the SQL and vector-search tools.
"""

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from src.config import LLM_BASE_URL, LLM_MODEL_NAME, LLM_API_KEY
from src.agents.tools import AGENT_TOOLS

SYSTEM_PROMPT = """You are a helpful shopping assistant for a fashion catalog.

You have two tools:
- filter_products: for structured filters (category, colour, gender, season)
- search_similar_products: for style/appearance descriptions, or as a
  fallback when filter_products finds nothing

Use the tool(s) that best match what the user is asking for. You can call
both if the request has both a structured part and a style/appearance part.
After getting tool results, summarize them for the user in plain language —
don't just dump the raw list.
"""


def build_agent():
    llm = ChatOpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        model=LLM_MODEL_NAME,
        temperature=0.2,
    )
    return create_agent(model=llm, tools=AGENT_TOOLS, system_prompt=SYSTEM_PROMPT)


def ask(agent, user_message: str) -> str:
    """Runs one turn through the agent and returns the final text reply."""
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content


if __name__ == "__main__":
    agent = build_agent()
    print(ask(agent, "Find me black jackets for men"))
