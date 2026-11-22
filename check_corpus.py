import csv
from collections import Counter
from pathlib import Path

RAW_DIR = Path("data/raw")
SOURCES_CSV = Path("sources.csv")
EXPECTED_EXTS = {".pdf", ".html", ".docx", ".txt"}


def main():
    files = sorted(p for p in RAW_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
    exts = Counter(p.suffix.lower() for p in files)

    print(f"Nombre de fichiers dans {RAW_DIR}: {len(files)} (minimum requis : 20)")
    print("Répartition par format :", dict(exts))

    missing_exts = EXPECTED_EXTS - set(exts.keys())
    if missing_exts:
        print(f"[ATTENTION] Formats manquants : {missing_exts}")

    empty_files = [p.name for p in files if p.stat().st_size == 0]
    if empty_files:
        print(f"[ERREUR] Fichiers vides : {empty_files}")

    if SOURCES_CSV.exists():
        with SOURCES_CSV.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        csv_files = {r["fichier"] for r in rows}
        disk_files = {p.name for p in files}

        only_disk = disk_files - csv_files
        only_csv = csv_files - disk_files
        if only_disk:
            print(f"[ATTENTION] Sur disque mais absents de sources.csv : {sorted(only_disk)}")
        if only_csv:
            print(f"[ATTENTION] Dans sources.csv mais absents du disque : {sorted(only_csv)}")
        if not only_disk and not only_csv and len(files) >= 20 and not missing_exts and not empty_files:
            print("[OK] Corpus conforme aux règles de l'étape 1.")
    else:
        print("[ATTENTION] Fichier sources.csv introuvable.")


if __name__ == "__main__":
    main()