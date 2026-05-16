from __future__ import annotations

from langchain_classic.memory import ConversationBufferMemory
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline

from retriever import get_retriever


LLM_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def get_local_llm() -> HuggingFacePipeline:
    generator = pipeline(
        task="text-generation",
        model=LLM_MODEL_NAME,
        tokenizer=LLM_MODEL_NAME,
        max_new_tokens=120,
        temperature=0.3,
        do_sample=True,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=generator)


def get_memory() -> ConversationBufferMemory:
    return ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",
        output_key="answer",
        return_messages=False,
    )


def format_documents(documents) -> str:
    if not documents:
        return ""

    parts = []
    for doc in documents:
        meta = doc.metadata or {}
        parts.append(
            f"Title: {meta.get('title', 'YouTube Video')}\n"
            f"Source: {meta.get('source', 'Unknown source')}\n"
            f"Chunk Index: {meta.get('chunk_index', 'N/A')}\n"
            f"Content: {doc.page_content}"
        )
    return "\n\n".join(parts)


def extract_sources(documents) -> list[dict]:
    sources = []
    seen = set()

    for doc in documents:
        meta = doc.metadata or {}
        item = {
            "title": meta.get("title", "YouTube Video"),
            "source": meta.get("source", "Unknown source"),
            "chunk_index": meta.get("chunk_index", "N/A"),
        }
        key = (item["source"], item["chunk_index"])
        if key not in seen:
            seen.add(key)
            sources.append(item)

    return sources


def build_rag_chain(vector_store, llm, memory: ConversationBufferMemory, source_url: str):
    retriever = get_retriever(vector_store, source_url)
    return {
        "retriever": retriever,
        "llm": llm,
        "memory": memory,
    }


def run_chat(chain, memory: ConversationBufferMemory, question: str) -> dict:
    print("DEBUG: starting retrieval")
    docs = chain["retriever"].invoke(question)
    print(f"DEBUG: retrieved {len(docs)} docs")

    context = format_documents(docs)
    chat_history = memory.load_memory_variables({}).get("chat_history", "")

    prompt = f"""
<|system|>
You are a helpful RAG assistant.
Answer ONLY from the provided context.
If the answer is not in the context, say "I don't know".
Be concise and accurate.
</s>
<|user|>
Conversation history:
{chat_history}

Context:
{context}

Question:
{question}
</s>
<|assistant|>
""".strip()

    print("DEBUG: starting generation")
    answer = chain["llm"].invoke(prompt)
    print("DEBUG: generation complete")

    final_answer = str(answer).strip()
    sources = extract_sources(docs)

    memory.save_context({"question": question}, {"answer": final_answer})

    return {
        "answer": final_answer or "I don't know",
        "sources": sources,
    }
