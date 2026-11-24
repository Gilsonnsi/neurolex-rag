import json
from pathlib import Path

import chromadb
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/chunks.json")
VECTORS_PATH = Path("data/vectors.npy")
CHROMA_DIR = Path("data/chroma")
COLLECTION_NAME = "neurolex_enr"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

app = FastAPI(title="NeuroLex RAG API", version="1.0")

# Initialisation de la base vectorielle persistante et du modèle d'embedding (identique à l'étape 3)
client = chromadb.PersistentClient(path=str(CHROMA_DIR))
embedder = SentenceTransformer(MODEL_NAME)


def get_collection():
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


class Question(BaseModel):
    question: str = Field(..., min_length=1, description="Question en langage naturel")
    k: int = Field(default=4, ge=1, le=20, description="Nombre de passages à retourner")


@app.post("/index")
def index_corpus():
    """Charge chunks.json et vectors.npy dans Chroma en recréant proprement la collection."""
    if not CHUNKS_PATH.exists() or not VECTORS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Fichiers data/chunks.json ou data/vectors.npy introuvables. Lancez chunk_embed.py d'abord.",
        )

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    vectors = np.load(VECTORS_PATH)

    if len(chunks) != len(vectors):
        raise HTTPException(
            status_code=500,
            detail=f"Incohérence : {len(chunks)} passages vs {len(vectors)} vecteurs.",
        )

    # Recréation propre de la collection pour ne pas conserver d'anciens passages
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = get_collection()
    batch_size = 500

    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_vecs = vectors[i : i + batch_size].tolist()
        collection.add(
            ids=[c["id"] for c in batch_chunks],
            embeddings=batch_vecs,
            documents=[c["texte"] for c in batch_chunks],
            metadatas=[
                {
                    "source": c["source"],
                    "format": c["format"],
                    "page": int(c.get("page", 0)),
                }
                for c in batch_chunks
            ],
        )

    return {
        "status": "ok",
        "collection": COLLECTION_NAME,
        "indexed_chunks": collection.count(),
        "embedding_model": MODEL_NAME,
    }


@app.get("/stats")
def stats():
    """Retourne l'état et le nombre de passages indexés dans la base vectorielle."""
    collection = get_collection()
    return {
        "collection": COLLECTION_NAME,
        "total_chunks": collection.count(),
        "embedding_model": MODEL_NAME,
        "chroma_dir": str(CHROMA_DIR),
    }


@app.post("/search")
def search(q: Question):
    """Vectorise la question et retourne les K passages les plus proches avec leur score cosinus."""
    collection = get_collection()
    total = collection.count()
    if total == 0:
        raise HTTPException(
            status_code=400,
            detail="La base vectorielle est vide. Appelez POST /index d'abord.",
        )

    query_vec = embedder.encode(
        [q.question],
        normalize_embeddings=True,
    )[0].tolist()

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(q.k, total),
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    for doc_id, text, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        passages.append(
            {
                "id": doc_id,
                "score": round(float(1.0 - dist), 4),
                "source": meta["source"],
                "format": meta["format"],
                "page": meta["page"],
                "texte": text,
            }
        )

    return passages