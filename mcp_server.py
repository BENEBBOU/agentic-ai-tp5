"""Serveur MCP (transport streamable HTTP) exposant le RAG multimodal comme outils.

Lancement :  uv run python mcp_server.py      ->  http://localhost:24000/mcp
"""
import json
import logging

from mcp.server.fastmcp import FastMCP

from rag_core import RagMultimodal, image_depuis_base64

logging.basicConfig(level=logging.INFO, format="[MCP] %(message)s")
log = logging.getLogger("mcp-sav")

log.info("Chargement de CLIP et de ChromaDB…")
rag = RagMultimodal()
log.info("Indexation : %s", rag.indexer())

mcp = FastMCP(name="sav-electronova", host="127.0.0.1", port=24000)


@mcp.tool()
def rechercher_documentation(requete: str, modalite: str = "tous", k: int = 5) -> str:
    """Recherche sémantique (RAG multimodal CLIP + ChromaDB) dans le manuel SAV ElectroNova :
    codes d'erreur et procédures de dépannage du lave-linge AquaClean 7000, du climatiseur FrostAir 12
    et de la machine à café Barista S2, consignes de sécurité, politique de garantie.
    `requete` : question courte et précise, par ex. « AquaClean 7000 code E03 vidange ».
    `modalite` : 'texte', 'image' (schémas) ou 'tous'. `k` : nombre de résultats (1 à 10)."""
    k = max(1, min(int(k), 10))
    log.info("rechercher_documentation(%r, %s, k=%d)", requete, modalite, k)
    return json.dumps({"requete": requete, "resultats": rag.rechercher_texte(requete, modalite, k)},
                      ensure_ascii=False)


@mcp.tool()
def rechercher_par_image(image_base64: str, k: int = 3) -> str:
    """Recherche par IMAGE : reçoit une photo ou une capture d'écran encodée en base64, retrouve les schémas
    les plus proches dans le manuel (donc le modèle d'appareil) et renvoie les passages de texte de ces pages."""
    k = max(1, min(int(k), 6))
    log.info("rechercher_par_image(%d octets base64, k=%d)", len(image_base64), k)
    return json.dumps(rag.rechercher_image(image_depuis_base64(image_base64), k), ensure_ascii=False)


@mcp.tool()
def reindexer(force: bool = False) -> str:
    """Réindexe le manuel PDF. Sans `force`, ne fait rien si le contenu (empreinte SHA-256) n'a pas changé."""
    return json.dumps(rag.indexer(force=force), ensure_ascii=False)


if __name__ == "__main__":
    log.info("Serveur MCP prêt sur http://127.0.0.1:24000/mcp")
    mcp.run(transport="streamable-http")
