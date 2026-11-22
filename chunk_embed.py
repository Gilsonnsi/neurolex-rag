import json
import re
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CLEAN_DIR = Path("data/clean")
CHUNKS_PATH = Path("data/chunks.json")
VECTORS_PATH = Path("data/vectors.npy")

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def chunk_text(texte: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Découpe un texte en passages <= size caractères avec chevauchement, en privilégiant les fins de phrases."""
    texte = texte.strip()
    if not texte:
        return []
    if len(texte) <= size:
        return [texte]

    chunks = []
    start = 0
    n = len(texte)

    while start < n:
        end = min(start + size, n)
        if end < n:
            window = texte[start:end]
            cut = -1
            for sep in [". ", ".\n", "! ", "? ", "\n\n", "\n", " "]:
                idx = window.rfind(sep)
                if idx > size // 2:
                    cut = idx + len(sep)
                    break
            if cut != -1:
                end = start + cut

        chunk = texte[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break

        next_start = max(end - overlap, start + 1)
        if 0 < next_start < n and not texte[next_start - 1].isspace():
            space_idx = texte.find(" ", next_start, end)
            if space_idx != -1 and space_idx + 1 < end:
                next_start = space_idx + 1
        start = next_start

    return chunks


def par_paragraphes(texte: str, size: int = CHUNK_SIZE) -> list[str]:
    """Stratégie alternative : regroupe des paragraphes entiers jusqu'à environ `size` caractères."""
    chunks, courant = [], ""
    for para in re.split(r"\n\s*\n", texte):
        para = para.strip()
        if not para:
            continue
        if courant and len(courant) + len(para) + 2 > size:
            chunks.append(courant)
            courant = para
        else:
            courant = f"{courant}\n\n{para}" if courant else para
    if courant:
        chunks.append(courant)
    return chunks


def compare_strategies(docs: list[dict]) -> None:
    """Compare rapidement l'impact des tailles et stratégies sur le corpus pour justifier le choix."""
    print("=== Comparaison des stratégies de découpage ===")
    configs = [
        ("Taille fixe 200 (overlap 40)", lambda t: chunk_text(t, size=200, overlap=40)),
        ("Taille fixe 500 (overlap 100) [RETENU]", lambda t: chunk_text(t, size=500, overlap=100)),
        ("Taille fixe 1000 (overlap 150)", lambda t: chunk_text(t, size=1000, overlap=150)),
        ("Par paragraphes (cible 500)", lambda t: par_paragraphes(t, size=500)),
    ]
    for label, fn in configs:
        lengths = [len(c) for d in docs for c in fn(d["texte"])]
        if lengths:
            print(
                f"  {label:40} -> {len(lengths):>5} passages | "
                f"moy: {np.mean(lengths):>5.0f} car. | max: {max(lengths):>5} car."
            )
    print()


def build_chunks(docs: list[dict], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Construit les passages avec métadonnées (source, format, page pour les PDF)."""
    all_chunks = []
    for doc in docs:
        source = doc["source"]
        fmt = doc["format"]
        stem = Path(source).stem
        idx_doc = 0

        # Pour les PDF, on découpe page par page afin de conserver le numéro de page exact
        if "pages" in doc and doc["pages"]:
            for page_obj in doc["pages"]:
                page_num = int(page_obj["page"])
                for passage in chunk_text(page_obj["texte"], size=size, overlap=overlap):
                    if len(passage) < 30:
                        continue
                    idx_doc += 1
                    all_chunks.append({
                        "id": f"{stem}-{idx_doc}",
                        "source": source,
                        "format": fmt,
                        "page": page_num,
                        "texte": passage,
                    })
        else:
            for passage in chunk_text(doc["texte"], size=size, overlap=overlap):
                if len(passage) < 30:
                    continue
                idx_doc += 1
                all_chunks.append({
                    "id": f"{stem}-{idx_doc}",
                    "source": source,
                    "format": fmt,
                    "page": 0,  # 0 = non paginé (HTML, DOCX, TXT), compatible métadonnées Chroma
                    "texte": passage,
                })
    return all_chunks


def main():
    json_files = sorted(CLEAN_DIR.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"Aucun fichier JSON trouvé dans {CLEAN_DIR}. Lancez parse.py d'abord.")

    docs = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]
    compare_strategies(docs)

    chunks = build_chunks(docs, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    print(f"Passages retenus (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}, filtrage < 30 car.) : {len(chunks)}")

    print(f"Chargement du modèle d'embedding local : {MODEL_NAME}...")
    t0 = time.time()
    model = SentenceTransformer(MODEL_NAME)

    texts = [c["texte"] for c in chunks]
    vectors = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    elapsed = time.time() - t0
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(VECTORS_PATH, vectors)

    mem_mb = vectors.nbytes / (1024 * 1024)
    print(f"\nTerminé en {elapsed:.1f}s :")
    print(f"  - {CHUNKS_PATH} ({len(chunks)} passages)")
    print(f"  - {VECTORS_PATH} (shape={vectors.shape}, dtype={vectors.dtype}, {mem_mb:.2f} Mo)")


if __name__ == "__main__":
    main()