import json
import re
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

import docx
import pdfplumber
import trafilatura

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")

# Lignes d'interface connues à supprimer (ex. Légifrance dans loi_aper_synthese.txt)
UI_NOISE_PATTERNS = [
    r"^\s*(Fermer|Ouvrir|Réduire|Déplier/Replier|Voir les versions|Comparer les versions|Textes liés|Informations pratiques|Imprimer la page|Copier le texte|Haut de page)\s*$",
]


def clean(text: str) -> str:
    """Normalise un texte extrait : encodage, césures, numéros de page isolés, espaces."""
    if not text:
        return ""

    # 1. Normalisation Unicode (espaces insécables, retours chariot Windows)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("\u200b", "")

    # 2. Suppression des lignes de bruit d'interface connues
    for pattern in UI_NOISE_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.MULTILINE)
    text = text.replace("Déplier/Replier", "")

    # 3. Recollement des mots coupés en fin de ligne (ex. "pho-\ntovoltaïque" -> "photovoltaïque")
    text = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\s*\n\s*([a-zà-öø-ÿ])", r"\1\2", text)

    # 4. Suppression des numéros de page isolés sur une ligne (ex. "\n\n12\n\n")
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", text)

    # 5. Normalisation des espaces multiples sur chaque ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?m)^ +| +$", "", text)

    # 6. Fusion des sauts de ligne simples au milieu d'une phrase tout en gardant les paragraphes (\n\n)
    text = re.sub(r"\n{3,}", "\n\n", text)
    paragraphs = []
    for para in text.split("\n\n"):
        lines = [line.strip() for line in para.splitlines() if line.strip()]
        if not lines:
            continue
        merged = lines[0]
        for line in lines[1:]:
            # On garde le saut de ligne si la ligne ressemble à un titre ou un item de liste
            if re.match(r"^(#|[-•*]|\d+[°.)]|Article\s|Titre\s|Chapitre\s)", line):
                merged += "\n" + line
            else:
                merged += " " + line
        paragraphs.append(merged)

    result = "\n\n".join(paragraphs)
    result = re.sub(r"[ \t]+", " ", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def read_pdf(path: Path) -> tuple[str, list[dict]]:
    """Extrait un PDF page par page en supprimant les en-têtes/pieds de page répétés (>= 50 % des pages)."""
    raw_pages: list[list[str]] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            lines = [line.strip() for line in txt.splitlines() if line.strip()]
            raw_pages.append(lines)

    nb_pages = len(raw_pages)
    # Détecte les lignes répétées sur au moins la moitié des pages (en-têtes/pieds de page)
    repeated_lines = set()
    if nb_pages >= 3:
        line_page_counts = Counter()
        for lines in raw_pages:
            for unique_line in set(lines):
                if len(unique_line) <= 120:
                    line_page_counts[unique_line] += 1
        threshold = nb_pages / 2
        repeated_lines = {line for line, count in line_page_counts.items() if count >= threshold}

    pages_clean = []
    for idx, lines in enumerate(raw_pages, start=1):
        filtered = [line for line in lines if line not in repeated_lines]
        cleaned_page = clean("\n".join(filtered))
        if cleaned_page:
            pages_clean.append({"page": idx, "texte": cleaned_page})

    full_text = "\n\n".join(p["texte"] for p in pages_clean)
    return full_text, pages_clean


def read_html(path: Path) -> str:
    """Extrait le contenu principal d'une page HTML via trafilatura."""
    html = path.read_text(encoding="utf-8", errors="replace")
    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_precision=False,
    )
    return clean(extracted or "")


def read_docx(path: Path) -> str:
    """Extrait paragraphes et tableaux d'un document Word (.docx)."""
    document = docx.Document(path)
    blocks = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    return clean("\n\n".join(blocks))


def read_txt(path: Path) -> str:
    """Lit un fichier texte brut et coupe les bandeaux d'interface éventuels (Légifrance)."""
    raw = path.read_text(encoding="utf-8", errors="replace")

    # Pour loi_aper_synthese.txt, on saute le menu Légifrance jusqu'à la promulgation
    start_marker = "L'Assemblée nationale et le Sénat ont adopté,"
    if start_marker in raw:
        raw = "LOI n° 2023-175 du 10 mars 2023 relative à l'accélération de la production d'énergies renouvelables\n\n" + raw[raw.index(start_marker):]

    end_marker = "L'aide Légifrance"
    if end_marker in raw:
        raw = raw[:raw.index(end_marker)]

    return clean(raw)


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    total_chars = 0
    files = sorted(p for p in RAW_DIR.iterdir() if p.is_file() and not p.name.startswith("."))

    print(f"Parsing de {len(files)} documents depuis {RAW_DIR}...\n")
    for path in files:
        ext = path.suffix.lower()
        pages = None

        if ext == ".pdf":
            texte, pages = read_pdf(path)
        elif ext in {".html", ".htm"}:
            texte = read_html(path)
        elif ext == ".docx":
            texte = read_docx(path)
        elif ext == ".txt":
            texte = read_txt(path)
        else:
            print(f"[IGNORÉ] Format non géré : {path.name}")
            continue

        payload = {
            "source": path.name,
            "format": ext.lstrip("."),
            "date_traitement": today,
            "nb_caracteres": len(texte),
            "texte": texte,
        }
        if pages is not None:
            payload["nb_pages"] = len(pages)
            payload["pages"] = pages

        out_path = CLEAN_DIR / f"{path.stem}.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        total_chars += len(texte)
        status = "OK" if len(texte) > 500 else "ATTENTION (court)"
        print(f"[{status:17}] {path.name:42} -> {len(texte):>8} car.")

    print(f"\nTerminé : {len(files)} fichiers exportés dans {CLEAN_DIR} ({total_chars:,} caractères au total).")


if __name__ == "__main__":
    main()