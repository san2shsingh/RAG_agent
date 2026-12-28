
from app.retriever import (
    get_hybrid_retriever,
    get_reranker
)

from .evaluation_dataset import evaluation_data

from .evaluation_metrics import (
    precision_at_k,
    recall_at_k,
    mrr,
    ndcg_at_k
)


K = 5


def evaluate_retrieval():

    retriever = get_hybrid_retriever()
    reranker = get_reranker()

    hybrid_results = []
    reranked_results = []

    for item in evaluation_data:

        query = item["query"]
        relevant = set(item["relevant_chunk_ids"])

        # Step 1: Hybrid retrieval
        documents = retriever.invoke(query)

        # Step 2: Get chunk IDs before re-ranking
        hybrid_ids = [
            doc.metadata["chunk_id"]
            for doc in documents
        ]

        # Step 3: Cross-Encoder re-ranking
        scores = reranker.predict([
            (query, doc.page_content)
            for doc in documents
        ])

        ranked_docs = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True
        )

        reranked_ids = [
            doc.metadata["chunk_id"]
            for doc, score in ranked_docs
        ]
        # Step 3: Debugging
        print("\nQUERY:", query)

        print("\nBEFORE RERANKING:")
        print(hybrid_ids[:5])

        print("\nAFTER RERANKING:")
        print(reranked_ids[:5])

        print("\nSCORES:")
        for doc, score in ranked_docs[:5]:
            print(doc.metadata["chunk_id"], float(score))

        # Step 4: Calculate metrics for both pipelines
        for result_list, doc_ids in [
            (hybrid_results, hybrid_ids),
            (reranked_results, reranked_ids)
        ]:

            result_list.append({
                "precision": precision_at_k(
                    doc_ids, relevant, K
                ),
                "recall": recall_at_k(
                    doc_ids, relevant, K
                ),
                "mrr": mrr(doc_ids[:K], relevant),
                "ndcg": ndcg_at_k(
                    doc_ids, relevant, K
                )
            })

    # Step 5: Display average results
    for name, results in [
        ("Hybrid Search", hybrid_results),
        ("Hybrid + Cross-Encoder", reranked_results)
    ]:

        print(f"\n{name}")

        for metric in [
            "precision", "recall", "mrr", "ndcg"
        ]:

            average = sum(
                result[metric] for result in results
            ) / len(results)

            print(f"{metric.upper()}@{K}: {average:.4f}")


if __name__ == "__main__":
    evaluate_retrieval()
