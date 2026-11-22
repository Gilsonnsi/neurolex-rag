import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

RAW_DIR = Path("data/raw")

RENAMES = {
    "20261116-note-thematique-soutiens-Etat-production-d-energie.pdf": "cour_comptes_soutiens_energie_2026.pdf",
    "21.48_ENERGIES_RENOUVELABLES_Rapport.pdf": "hal_enr_en_proces_2025.pdf",
    "Chiffres clés des énergies renouvelables - Édition 2026 _ Données et études statistiques.htm": "sdes_enr_edition_2026.html",
    "Chiffres-cles-energie-2026.pdf": "sdes_chiffres_cles_energie_2026.pdf",
    "Guide_Elus_JUI2023_Planification_energies_renouvelables.pdf": "ecologie_guide_elus_enr_2023.pdf",
    "Géothermie en France — Wikipédia.htm": "wiki_geothermie_france.html",
    "Hydroélectricité en France — Wikipédia.htm": "wiki_hydroelectricite_france.html",
    "Synthèse.pdf": "ecologie_synthese_ppe.pdf",
    "Vademecum_Audit_NRJ_Vf_Partie_4_accessible_25fev26.docx": "culture_audit_enr_2026.docx",
    "chiffres-cles-des-energies-renouvelables-2024_DEF.pdf": "sdes_chiffres_cles_enr_2024.pdf",
    "dp-ademe-atelier-presse-_energie_-du-290125-def.pdf": "ademe_couts_enr_2025.pdf",
    "rbr_note_architecture_et_limites_planetaires_fevrier_2024_publi_2_.docx": "plan_batiment_transition_2024.docx",
    "resume_logements_consommation_energetique_RGAA.docx": "grand_paris_sud_geothermie_2026.docx",
    "Énergie renouvelable — Wikipédia.htm": "wiki_energie_renouvelable.html",
    "Énergie solaire en France — Wikipédia.htm": "wiki_solaire_france.html",
    "Énergie éolienne en France — Wikipédia.htm": "wiki_eolien_france.html",
    "Énergies renouvelables _ un développement onéreux pour l'État _ Vie publique.htm": "vie_publique_soutien_enr_2026.html",
}

TO_TXT = {
    "Biogaz — Wikipédia.htm": "biogaz_wiki.txt",
    "Bois énergie — Wikipédia.htm": "bois_energie_wiki.txt",
    "LOI n° 2023-175 du 10 mars 2023 relative à l'accélération de la production d'énergies renouvelables (1) - Légifrance.htm": "loi_aper_synthese.txt",
}


class TextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "nav", "header", "footer", "noscript", "svg"}
    BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "li", "br", "div", "section", "article", "tr"}

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif self.skip_depth == 0 and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
        elif self.skip_depth == 0 and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.parts.append(data)

    def get_text(self):
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def main():
    for old_name, new_name in RENAMES.items():
        src = RAW_DIR / old_name
        dst = RAW_DIR / new_name
        if src.exists():
            src.rename(dst)
            print(f"[RENOMMÉ] {old_name} -> {new_name}")

    for old_name, txt_name in TO_TXT.items():
        src = RAW_DIR / old_name
        dst = RAW_DIR / txt_name
        if src.exists():
            html_content = src.read_text(encoding="utf-8", errors="replace")
            parser = TextExtractor()
            parser.feed(html_content)
            dst.write_text(parser.get_text(), encoding="utf-8")
            src.unlink()
            print(f"[CONVERTI EN TXT] {old_name} -> {txt_name} ({dst.stat().st_size} octets)")

    # Nettoie les dossiers *_fichiers ou *_files créés par le navigateur lors du Ctrl+S
    for item in RAW_DIR.iterdir():
        if item.is_dir() and (item.name.endswith("_fichiers") or item.name.endswith("_files")):
            shutil.rmtree(item)
            print(f"[DOSSIER SUPPRIMÉ] {item.name}")


if __name__ == "__main__":
    main()