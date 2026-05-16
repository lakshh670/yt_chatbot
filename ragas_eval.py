from __future__ import annotations

import time

from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference

try:
    from ragas.llms import LangchainLLMWrapper
except ImportError:
    from ragas.llms.base import LangchainLLMWrapper

try:
    from ragas.embeddings import LangchainEmbeddingsWrapper
except ImportError:
    from ragas.embeddings.base import LangchainEmbeddingsWrapper

from chain import build_rag_chain, get_local_llm, get_memory, run_chat
from embeddings import get_embeddings
from vectorstore import get_or_create_vectorstore


YOUTUBE_URL = "https://www.youtube.com/watch?v=gUqece4_dh8&t=67s"

TEST_CASES = [
    {
        "question": "What is the main topic of the video?",
        "reference": "The video is mainly about a torpedo-shaped cricket bat and its performance.",
    },
    {
        "question": "What product is being shown in the video?",
        "reference": "The video shows a cricket bat, specifically a torpedo-style bat.",
    },
    {
        "question": "Why is the bat unusual?",
        "reference": "The bat is unusual because it has a torpedo shape that differs from a traditional cricket bat design.",
    },
    {
        "question": "What is the video trying to demonstrate?",
        "reference": "The video is trying to demonstrate the bat's power and hitting performance.",
    },
    {
        "question": "How does this bat differ from a traditional cricket bat?",
        "reference": "It differs in shape, with more mass focused differently to create a stronger middle or sweet spot.",
    },
    {
        "question": "What feature of the bat is highlighted the most?",
        "reference": "The most highlighted feature is its torpedo shape and the power it generates.",
    },
    {
        "question": "What claim is made about the bat's performance?",
        "reference": "The video suggests that the bat has strong hitting ability and can produce powerful shots.",
    },
    {
        "question": "What evidence is shown that the bat performs well?",
        "reference": "The video shows or describes powerful hitting, such as a very long six or strong contact.",
    },
    {
        "question": "Who is this bat designed for?",
        "reference": "The bat appears to be designed for players who want power and a large sweet spot.",
    },
    {
        "question": "What is the main takeaway from the video?",
        "reference": "The main takeaway is that the torpedo-style bat is presented as a powerful and distinctive cricket bat design.",
    },
    {
        "question": "What is the exact price of the bat?",
        "reference": "I don't know.",
    },
    {
        "question": "Who won the cricket match in the video?",
        "reference": "I don't know.",
    },
    {
        "question": "What is the speaker's full biography?",
        "reference": "I don't know.",
    },
    {
        "question": "What material is the bat handle made from?",
        "reference": "I don't know.",
    },
]



def get_retrieved_contexts(vector_store, source_url: str, question: str, k: int = 4) -> list[str]:
    retriever = vector_store.as_retriever(
        search_kwargs={
            "k": k,
            "filter": {"source": source_url},
        }
    )
    docs = retriever.invoke(question)
    return [doc.page_content for doc in docs]


def main():
    print("Loading embeddings...")
    embeddings = get_embeddings()

    print("Loading vector store...")
    vector_store, _ = get_or_create_vectorstore(YOUTUBE_URL, embeddings)

    print("Loading local LLM...")
    llm = get_local_llm()

    samples = []

    for idx, test_case in enumerate(TEST_CASES, start=1):
        question = test_case["question"]
        reference = test_case["reference"]

        print(f"\nRunning test case {idx}: {question}")

        retrieval_start = time.time()
        retrieved_contexts = get_retrieved_contexts(vector_store, YOUTUBE_URL, question, k=4)
        retrieval_time = time.time() - retrieval_start

        memory = get_memory()
        rag_chain = build_rag_chain(
            vector_store=vector_store,
            llm=llm,
            memory=memory,
            source_url=YOUTUBE_URL,
        )

        generation_start = time.time()
        result = run_chat(
            chain=rag_chain,
            memory=memory,
            question=question,
        )
        generation_time = time.time() - generation_start

        response = result.get("answer", "")
        sources = result.get("sources", [])

        print("Answer:", response)
        print("Retrieved contexts:", len(retrieved_contexts))
        print("Sources returned:", len(sources))
        print(f"Retrieval time: {retrieval_time:.2f}s")
        print(f"Generation time: {generation_time:.2f}s")

        samples.append(
            SingleTurnSample(
                user_input=question,
                response=response,
                reference=reference,
                retrieved_contexts=retrieved_contexts,
            )
        )

    dataset = EvaluationDataset(samples=samples)

    evaluator_llm = LangchainLLMWrapper(llm)
    evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)

    metrics = [
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        LLMContextPrecisionWithReference(llm=evaluator_llm),
    ]

    print("\nRunning Ragas evaluation...")
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    df = results.to_pandas()
    print("\nEvaluation Results:")
    print(df)

    df.to_csv("ragas_results.csv", index=False)
    print("\nSaved results to ragas_results.csv")


if __name__ == "__main__":
    main()
