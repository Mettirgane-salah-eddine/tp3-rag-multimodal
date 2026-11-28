# TP3 — RAG multimodal agentique

Assistant documentaire construit autour de l'article *Attention Is All You Need* :
extraction du texte, des images et des tableaux du PDF, indexation dans
ChromaDB avec des embeddings CLIP, puis génération de réponses sourcées avec
Qwen via Ollama.

Le pipeline est ensuite transformé en outil LangChain (`consulter_pdf`) et
utilisé par un agent capable de recherche en plusieurs étapes, avec texte ou
image en entrée.

Fichiers :
- `TP3_METTIRGANE_Salah_Eddine_G2.ipynb` — notebook complet ;
- `TP3_Streamlit_RAG_METTIRGANE_Salah_Eddine_G2.py` — interface de test.

Lancement de l'interface :

```bash
streamlit run TP3_Streamlit_RAG_METTIRGANE_Salah_Eddine_G2.py
```
