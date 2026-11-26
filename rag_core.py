"""Cœur du RAG multimodal : extraction PDF (PyMuPDF) -> embeddings CLIP -> ChromaDB.

Utilisé par le serveur MCP (mcp_server.py). Repris du TP3, adapté au manuel SAV.
"""
from __future__ import annotations

import base64
import hashlib
import io
import re
from pathlib import Path

import chromadb
import open_clip
import pymupdf
import torch
from open_clip.tokenizer import SimpleTokenizer
from PIL import Image

RACINE = Path(__file__).parent
PDF_PATH = RACINE / "data" / "manuel_sav.pdf"
SORTIE = RACINE / "resultats_pdf"
DOSSIER_IMAGES = SORTIE / "images"
DOSSIER_TEXTES = SORTIE / "textes"
CHROMA_PATH = RACINE / "chroma_db"
COLLECTION = "manuel_sav_clip"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_bpe = SimpleTokenizer()
MAX_TOKENS = 70                      # l'encodeur texte CLIP est limité à 77 tokens


class RagMultimodal:
    def __init__(self):
        self.modele, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.modele = self.modele.to(DEVICE).eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        self.collection = client.get_or_create_collection(
            COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"})

    # ------------------------------------------------------------ embeddings
    @torch.inference_mode()
    def encoder_textes(self, textes: list[str]) -> list[list[float]]:
        v = self.modele.encode_text(self.tokenizer(textes).to(DEVICE)).float()
        return (v / v.norm(dim=-1, keepdim=True)).cpu().tolist()

    @torch.inference_mode()
    def encoder_image(self, image: Image.Image) -> list[float]:
        t = self.preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        v = self.modele.encode_image(t).float()
        return (v / v.norm(dim=-1, keepdim=True))[0].cpu().tolist()

    # ------------------------------------------------------------ extraction + indexation
    @staticmethod
    def _decouper(titre: str, texte: str) -> list[str]:
        """Regroupe les phrases en fragments de moins de MAX_TOKENS tokens CLIP, préfixés par le titre de page."""
        phrases = re.split(r"(?<=[.:])\s+", re.sub(r"\s+", " ", texte).strip())
        fragments, courant = [], ""
        for ph in phrases:
            essai = f"{courant} {ph}".strip()
            if courant and len(_bpe.encode(f"{titre} | {essai}")) > MAX_TOKENS:
                fragments.append(f"{titre} | {courant}")
                courant = ph
            else:
                courant = essai
        if courant:
            fragments.append(f"{titre} | {courant}")
        return fragments

    def indexer(self, force: bool = False) -> dict:
        document_id = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
        deja = self.collection.get(where={"document_id": document_id}, include=[])["ids"]
        if deja and not force:
            return {"statut": "deja_indexe", "elements": len(deja), "document_id": document_id}
        # Nouveau contenu (ou forçage) : on supprime tout ce qui vient de ce PDF, toutes versions confondues
        anciens = self.collection.get(where={"pdf": PDF_PATH.name}, include=[])["ids"]
        if anciens:
            self.collection.delete(ids=anciens)

        DOSSIER_IMAGES.mkdir(parents=True, exist_ok=True)
        DOSSIER_TEXTES.mkdir(parents=True, exist_ok=True)
        ids, docs, metas, embs = [], [], [], []
        with pymupdf.open(PDF_PATH) as pdf:
            for num, page in enumerate(pdf, start=1):
                texte = page.get_text("text", sort=True)
                (DOSSIER_TEXTES / f"page_{num:03d}.txt").write_text(texte, encoding="utf-8")
                lignes = [l for l in texte.splitlines() if l.strip()]
                titre, corps = (lignes[0].strip(), " ".join(lignes[1:])) if lignes else ("", "")
                fragments = self._decouper(titre, corps)
                if fragments:
                    embs += self.encoder_textes(fragments)
                    for i, f in enumerate(fragments):
                        ids.append(f"{document_id[:12]}:texte:p{num}:{i}")
                        docs.append(f)
                        metas.append({"type": "texte", "page": num, "titre": titre,
                                      "pdf": PDF_PATH.name, "document_id": document_id})
                for info in page.get_images(full=True):
                    xref = info[0]
                    img = pdf.extract_image(xref)
                    chemin = DOSSIER_IMAGES / f"page_{num:03d}_image_{xref}.{img['ext']}"
                    chemin.write_bytes(img["image"])
                    with Image.open(chemin) as im:
                        embs.append(self.encoder_image(im))
                    ids.append(f"{document_id[:12]}:image:p{num}:{xref}")
                    docs.append(f"Schéma de la page {num} : {titre}")
                    metas.append({"type": "image", "page": num, "titre": titre, "chemin": str(chemin),
                                  "pdf": PDF_PATH.name, "document_id": document_id})
        self.collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        return {"statut": "indexe", "elements": len(ids), "document_id": document_id,
                "textes": sum(m["type"] == "texte" for m in metas),
                "images": sum(m["type"] == "image" for m in metas)}

    # ------------------------------------------------------------ recherche
    def _requete(self, vecteur, k, modalite=None):
        filtre = {"type": modalite} if modalite in ("texte", "image") else None
        r = self.collection.query(query_embeddings=[vecteur], n_results=k, where=filtre,
                                  include=["documents", "metadatas", "distances"])
        return [{"type": m["type"], "page": m["page"], "titre": m["titre"],
                 "contenu": d, "similarite": round(1 - dist, 3)}
                for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]

    def rechercher_texte(self, requete: str, modalite: str = "tous", k: int = 5) -> list[dict]:
        return self._requete(self.encoder_textes([requete])[0], k, modalite)

    def rechercher_image(self, image: Image.Image, k: int = 3) -> dict:
        """Image -> schémas les plus proches, puis passages de texte des pages correspondantes."""
        images = self._requete(self.encoder_image(image), k, "image")
        pages = [images[0]["page"]] if images else []          # page du schéma le plus proche
        textes = self.collection.get(where={"$and": [{"type": "texte"}, {"page": {"$in": pages}}]},
                                     include=["documents", "metadatas"])
        passages = [{"page": m["page"], "contenu": d} for d, m in zip(textes["documents"], textes["metadatas"])]
        return {"schemas_proches": images, "passages_des_pages": passages}


def image_depuis_base64(donnees: str) -> Image.Image:
    if "," in donnees[:100]:                 # accepte aussi une data URL
        donnees = donnees.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(donnees))).convert("RGB")


def image_vers_base64(chemin: str | Path, taille_max: int = 768) -> str:
    with Image.open(chemin) as im:
        im = im.convert("RGB")
        im.thumbnail((taille_max, taille_max))
        tampon = io.BytesIO()
        im.save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode()
