import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="NeuroLex RAG — Énergies renouvelables",
    page_icon="⚡",
    layout="wide",
)


def fetch_api_stats() -> dict | None:
    """Interroge GET /stats pour vérifier que l'API FastAPI est bien en ligne."""
    try:
        r = requests.get(f"{API_URL}/stats", timeout=3)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException:
        return None


def render_sources(sources: list[dict]) -> None:
    """Affiche le bloc dépliable des sources citées (fichier, page PDF, proximité, extrait)."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for idx, src in enumerate(sources, start=1):
            page = src.get("page", 0)
            ref = f"**[{idx}] {src['source']}**"
            if page and page > 0:
                ref += f" — page {page}"
            st.markdown(f"{ref} · proximité `{src['score']:.2f}`")
            st.caption(src["texte"])
            if idx < len(sources):
                st.divider()


# --- Barre latérale : paramètres et état de l'API ---
with st.sidebar:
    st.title("⚡ NeuroLex RAG")
    st.caption("Énergies renouvelables en France (100 % local)")

    stats = fetch_api_stats()
    if stats:
        st.success(f"API en ligne · {stats['total_chunks']} passages indexés")
        st.caption(f"Embedding : `{stats['embedding_model']}`")
    else:
        st.error("API hors ligne. Lancez `uvicorn api:app --reload` dans un terminal.")

    st.divider()
    k = st.slider(
        "Nombre de passages (K)",
        min_value=1,
        max_value=10,
        value=4,
        help="Nombre de passages les plus proches injectés dans le prompt du LLM.",
    )

    if st.button("Effacer la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Zone principale : fil de discussion ---
st.header("Assistant documentaire — Énergies renouvelables en France")
st.caption("Posez une question en langage naturel : les réponses s'appuient uniquement sur les 20 documents du corpus.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Réaffichage de l'historique conservé dans st.session_state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

# Saisie d'une nouvelle question
if prompt := st.chat_input("Votre question (ex. Quelles régions concentrent le parc éolien français ?)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche sémantique et rédaction locale en cours..."):
            try:
                resp = requests.post(
                    f"{API_URL}/chat",
                    json={"question": prompt, "k": k},
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["reponse"]
                sources = data.get("sources", [])

                st.markdown(answer)
                render_sources(sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except requests.exceptions.ConnectionError:
                st.error(
                    "Impossible de contacter l'API FastAPI sur `http://127.0.0.1:8000`. "
                    "Vérifiez que `uvicorn api:app --reload` est bien démarré."
                )
            except requests.exceptions.Timeout:
                st.error(
                    "Délai dépassé : le LLM local met trop de temps à répondre. "
                    "Essayez de réduire K dans la barre latérale."
                )
            except requests.exceptions.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.response.json().get("detail", "")
                except Exception:
                    detail = exc.response.text
                st.error(f"Erreur renvoyée par l'API ({exc.response.status_code}) : {detail}")