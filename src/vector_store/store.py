"""Chroma storage: one collection per chunking pipeline ("chunks_fixed", "chunks_semantic")."""

import chromadb

from src.config import ROOT


# Opens the Chroma database saved on disk at chroma_dir.
def get_client(chroma_dir):
    return chromadb.PersistentClient(path=str(ROOT / chroma_dir))


# Returns the name of the collection that holds one pipeline's chunks.
def collection_name(pipeline):
    return f"chunks_{pipeline}"


# Replaces a pipeline's collection with the given chunks and their embeddings.
# Everything except the text is stored as metadata, so results can be traced back to a page.
def build_collection(client, pipeline, chunks, embeddings, distance="cosine"):
    name = collection_name(pipeline)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    col = client.create_collection(name, metadata={"hnsw:space": distance})

    batch = 1000
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        col.add(
            ids=[c["chunk_id"] for c in part],
            documents=[c["text"] for c in part],
            embeddings=embeddings[i:i + batch],
            metadatas=[{k: v for k, v in c.items() if k not in ("chunk_id", "text")} for c in part],
        )
    return col


# Returns a pipeline's existing collection, with a clear error if it hasn't been built yet.
def get_collection(client, pipeline):
    try:
        return client.get_collection(collection_name(pipeline))
    except Exception as e:
        raise RuntimeError(
            f"No '{collection_name(pipeline)}' collection yet. "
            f"Build it with: python -m src.vector_store.build --chunking {pipeline}"
        ) from e
