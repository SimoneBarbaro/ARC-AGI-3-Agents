import os

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI


def get_llm() -> BaseChatModel:
    """
    Get an LLM instance based on the LLM enum.
    """
    return ChatOpenAI(
        model=os.environ.get("REASONING_MODEL"),
        base_url=os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("OPENAI_API_KEY"),
    )