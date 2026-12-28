
import math


def precision_at_k(retrieved, relevant, k=5):
    relevant_count = sum(
        1 for doc in retrieved[:k]
        if doc in relevant
    )
    return relevant_count / k


def recall_at_k(retrieved, relevant, k=5):
    if not relevant:
        return 0.0

    relevant_count = sum(
        1 for doc in retrieved[:k]
        if doc in relevant
    )
    return relevant_count / len(relevant)


def mrr(retrieved, relevant):
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k=5):

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, doc in enumerate(retrieved[:k], start=1)
        if doc in relevant
    )

    ideal_count = min(len(relevant), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0
