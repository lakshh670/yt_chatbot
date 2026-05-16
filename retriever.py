from __future__ import annotations

from langchain_classic.retrievers import MultiQueryRetriever

def get_retriever(vector_store, source_url: str):
    return vector_store.as_retriever(
        search_kwargs={
            "k": 1,
            "filter": {"source": source_url},
        }
    )
