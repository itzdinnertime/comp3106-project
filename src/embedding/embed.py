"""Turn text into vectors with the sentence embedding model named in config.yaml."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer


# Loads the embedding model once and reuses it on later calls.
@lru_cache(maxsize=None)
def get_model(name):
    return SentenceTransformer(name)


# Embeds a list of texts, returning one normalized vector (list of floats) per text.
def embed(texts, model_name):
    vectors = get_model(model_name).encode(
        list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    return vectors.tolist()
