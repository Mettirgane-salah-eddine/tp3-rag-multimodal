import base64
from io import BytesIO
from pathlib import Path

import chromadb
import open_clip
import streamlit as st
import torch
from chromadb.utils.embedding_functions import EmbeddingFunction
from PIL import Image

st.set_page_config(page_title="RAG Multimodal — Attention Is All You Need", layout="wide")
st.title("RAG multimodal agentique — Attention Is All You Need")
st.caption("TP3 — METTIRGANE Salah Eddine (G2)")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
COLLECTION = "rag_multimodal_" + MODEL_NAME


class CLIPEmbeddings(EmbeddingFunction):
    """EmbeddingFunction ChromaDB basée sur OpenCLIP (texte + image)."""

    def __init__(self):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        self.model.to(DEVICE).eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)

    def __call__(self, input):
        lots = []
        for i in range(0, len(input), 32):
            batch = input[i:i + 32]
            images, textes = [], []
            for item in batch:
                p = Path(item)
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                    with Image.open(p) as im:
                        images.append(self.preprocess(im.convert("RGB")))
                else:
                    textes.append(str(item))
            vects = []
            if images:
                with torch.inference_mode():
                    v = self.model.encode_image(torch.stack(images).to(DEVICE))
                vects.append(v / v.norm(dim=-1, keepdim=True))
            if textes:
                with torch.inference_mode():
                    v = self.model.encode_text(self.tokenizer(textes).to(DEVICE))
                vects.append(v / v.norm(dim=-1, keepdim=True))
            lots.append(torch.cat(vects).float().cpu().numpy() if len(vects) > 1 else vects[0].float().cpu().numpy())
        return [list(x) for x in __import__("numpy").concatenate(lots)]


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    ef = CLIPEmbeddings()
    return client.get_or_create_collection(
        name=COLLECTION, embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def data_url_image(chemin, taille_max=(1024, 1024)):
    with Image.open(chemin) as im:
        im = im.convert("RGB")
        im.thumbnail(taille_max)
        buf = BytesIO()
        im.save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


collection = get_collection()

with st.sidebar:
    st.header("Filtre")
    type_resultat = st.radio("Type de résultat", ["tous", "texte", "image"])
    k = st.slider("Nombre de sources", 1, 10, 5)
    question = st.text_area(
        "Question",
        "What is the main contribution of the Transformer architecture?",
    )
    image_upload = st.file_uploader("Image de requête (optionnel)", type=["png", "jpg", "jpeg"])
    lancer = st.button("Rechercher", use_container_width=True)

if lancer:
    where = None if type_resultat == "tous" else {"type": type_resultat}
    with torch.inference_mode():
        if image_upload is not None:
            im = Image.open(image_upload).convert("RGB")
            tensor = CLIPEmbeddings().preprocess(im).unsqueeze(0).to(DEVICE)
            vect = CLIPEmbeddings().model.encode_image(tensor)
        else:
            ef = collection._embedding_function
            vect = ef.model.encode_text(ef.tokenizer([question]).to(DEVICE))
        vect = vect / vect.norm(dim=-1, keepdim=True)

    resultats = collection.query(
        query_embeddings=vect.float().cpu().numpy().tolist(),
        n_results=k, where=where, include=["documents", "metadatas", "distances"],
    )

    st.subheader("Sources retrouvées")
    for rang, (doc, meta, dist) in enumerate(zip(
        resultats["documents"][0], resultats["metadatas"][0], resultats["distances"][0]
    ), start=1):
        with st.expander(f"{rang}. {meta.get('type', '?')} — page {meta.get('page', '?')} (distance {dist:.3f})"):
            if meta.get("type") == "image" and Path(meta.get("chemin", "")).is_file():
                st.image(meta["chemin"], use_column_width=True)
            else:
                st.write(doc)
            st.caption(meta.get("chemin", ""))

    st.info(
        "Brancher ici le modèle génératif (cellule « Initialisation du modèle » du notebook) "
        "pour produire la réponse finale à partir de ces sources."
    )
