import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def find_similar_products(query_embedding, catalog_embeddings, top_k=5):
    similarities = cosine_similarity(
        [query_embedding], catalog_embeddings
    )[0]

    top_indices = similarities.argsort()[-top_k:][::-1]

    return top_indices, similarities[top_indices]
