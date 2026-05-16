from __future__ import annotations

import streamlit as st

from chain import build_rag_chain, get_local_llm, get_memory, run_chat
from embeddings import EMBEDDING_MODEL_NAME, get_embeddings
from vectorstore import get_or_create_vectorstore


st.set_page_config(page_title="YouTube RAG Chatbot (Free Version)", page_icon="🎥", layout="wide")


@st.cache_resource(show_spinner=False)
def load_embeddings():
    return get_embeddings()


@st.cache_resource(show_spinner=False)
def load_llm():
    return get_local_llm()


@st.cache_resource(show_spinner=False)
def load_vector_store(url: str):
    embeddings = load_embeddings()
    return get_or_create_vectorstore(url, embeddings)


def initialize_session_state():
    defaults = {
        "messages": [],
        "memory": get_memory(),
        "rag_chain": None,
        "processed_url": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_chat_state():
    st.session_state.messages = []
    st.session_state.memory = get_memory()
    st.session_state.rag_chain = None


def render_sources(sources: list[dict]):
    if not sources:
        st.info("No source chunks were returned.")
        return

    for index, source in enumerate(sources, start=1):
        st.markdown(
            f"**Source {index}:** {source['title']}  \n"
            f"URL: {source['source']}  \n"
            f"Chunk Index: {source['chunk_index']}"
        )


def main():
    initialize_session_state()

    st.title("YouTube RAG Chatbot (Free Version)")
    st.caption(
        f"Fully local/free pipeline using HuggingFace embeddings (`{EMBEDDING_MODEL_NAME}`), "
        "Chroma, MultiQuery retrieval, and a local HuggingFace text-generation model."
    )

    with st.sidebar:
        st.header("Video Setup")
        youtube_url = st.text_input(
            "YouTube URL",
            value=st.session_state.processed_url,
            placeholder="https://www.youtube.com/watch?v=...",
        )

        if st.button("Process Video", use_container_width=True):
            reset_chat_state()
            with st.spinner("Loading transcript, creating embeddings, and preparing retriever..."):
                try:
                    vector_store, created = load_vector_store(youtube_url.strip())
                    llm = load_llm()
                    st.session_state.rag_chain = build_rag_chain(
                        vector_store=vector_store,
                        llm=llm,
                        memory=st.session_state.memory,
                        source_url=youtube_url.strip(),
                    )
                    st.session_state.processed_url = youtube_url.strip()
                    if created:
                        st.success("Video processed and stored in the vector database.")
                    else:
                        st.success("Existing vector database loaded for this video.")
                except Exception as exc:
                    st.session_state.rag_chain = None
                    st.error(str(exc))

        st.divider()
        st.markdown("**Tips**")
        st.markdown("- Process a video before asking questions.")
        st.markdown("- If no transcript exists, processing will fail gracefully.")
        st.markdown("- Retrieval is limited to a small set of chunks for speed.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources") is not None:
                with st.expander("Sources"):
                    render_sources(message["sources"])

    user_query = st.chat_input("Ask a question about the YouTube video transcript")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        if st.session_state.rag_chain is None:
            warning_text = "Please process a YouTube video first from the sidebar."
            st.session_state.messages.append({"role": "assistant", "content": warning_text, "sources": []})
            with st.chat_message("assistant"):
                st.warning(warning_text)
            return

        with st.chat_message("assistant"):
            with st.spinner("Retrieving transcript chunks and generating answer..."):
                try:
                    result = run_chat(
                        chain=st.session_state.rag_chain,
                        memory=st.session_state.memory,
                        question=user_query,
                    )
                    answer = result["answer"] or "I don't know"
                    sources = result["sources"]

                    if not sources:
                        answer = "I don't know" if answer.strip().lower() != "i don't know" else answer

                    st.markdown(answer)
                    with st.expander("Sources"):
                        render_sources(sources)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )
                except Exception as exc:
                    error_message = f"Something went wrong while answering the question: {exc}"
                    st.error(error_message)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_message,
                            "sources": [],
                        }
                    )


if __name__ == "__main__":
    main()