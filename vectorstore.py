from __future__ import annotations

import os

from langchain_chroma import Chroma

from loader import load_youtube_transcript
from splitter import split_documents


PERSIST_DIRECTORY = "vector_store"
COLLECTION_NAME = "youtube_chatbot"


def _store_has_data(persist_directory: str) -> bool:
    if not os.path.isdir(persist_directory):
        return False
    return any(os.scandir(persist_directory))


def get_or_create_vectorstore(url: str, embeddings):
    if not url:
        raise ValueError("A YouTube URL is required before processing.")

    if _store_has_data(PERSIST_DIRECTORY):
        vector_store = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )

        collection = vector_store.get()
        metadatas = collection.get("metadatas", [])
        sources = {metadata.get("source") for metadata in metadatas if metadata}

        if url in sources:
            return vector_store, False

    documents = load_youtube_transcript(url)
    chunks = split_documents(documents)

    if _store_has_data(PERSIST_DIRECTORY):
        vector_store = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )
        vector_store.add_documents(chunks)
    else:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=PERSIST_DIRECTORY,
        )

    return vector_store, True