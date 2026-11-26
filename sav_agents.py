"""Système multi-agents du SAV ElectroNova (LangGraph).

    START --(question + photo)--> Orchestrateur --Finish--> END
                                   ^      |  ^      |
                                   |      v  |      v
                       Agent Dépanneur      Agent Vérificateur Garantie
                       (LLM <-> ToolNode)   (LLM <-> ToolNode)
                              |                     |
                     MCP streamable HTTP      @tool verifier_garantie
                              |
                     Serveur MCP : RAG as tool -> ChromaDB (texte + images du PDF)
"""
from __future__ import annotations

import json
import operator
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from rag_core import image_vers_base64

REGISTRE = Path(__file__).parent / "data" / "clients.json"
DUREE_STANDARD, DUREE_SERENITE, DUREE_USURE = 24, 36, 12
EXCLUSIONS = ["chute ou choc", "inondation ou dégât des eaux", "surtension", "mauvaise utilisation",
              "absence d'entretien (détartrage, nettoyage des filtres)", "appareil ouvert par un réparateur non agréé"]


# =============================================================== outil du Vérificateur de garantie
def _ajouter_mois(d: date, mois: int) -> date:
    a, m = divmod(d.month - 1 + mois, 12)
    jour = min(d.day, [31, 29 if (d.year + a) % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m])
    return date(d.year + a, m + 1, jour)


@tool
def verifier_garantie(numero_serie: str, piece_usure: bool = False) -> str:
    """Vérifie la garantie d'un appareil ElectroNova dans le registre des ventes à partir de son numéro de série
    (format ex. AQ7-2025-00412, lisible sur l'étiquette S/N). Renvoie le produit, la date d'achat, la durée de
    garantie applicable (24 mois, 36 mois avec l'extension Sérénité, 12 mois pour une pièce d'usure), la date
    de fin, si la date du jour est couverte, et les remarques du dossier (motifs d'exclusion éventuels).
    Mettre piece_usure=True si la panne concerne une pièce d'usure (filtre, joint, tuyau, réservoir)."""
    ventes = {v["numero_serie"].upper(): v for v in json.loads(REGISTRE.read_text(encoding="utf-8"))}
    v = ventes.get(numero_serie.strip().upper())
    if v is None:
        return json.dumps({"trouve": False, "numero_serie": numero_serie,
                           "message": "Numéro de série inconnu dans le registre des ventes."}, ensure_ascii=False)
    achat = date.fromisoformat(v["date_achat"])
    duree = DUREE_USURE if piece_usure else (DUREE_SERENITE if v["extension_serenite"] else DUREE_STANDARD)
    fin = _ajouter_mois(achat, duree)
    aujourd_hui = date.today()
    couvert_par_date = aujourd_hui <= fin
    exclusion = bool(v["remarques"])
    return json.dumps({
        "trouve": True, "numero_serie": v["numero_serie"], "produit": v["produit"],
        "date_achat": v["date_achat"], "extension_serenite": v["extension_serenite"],
        "duree_garantie_mois": duree, "fin_garantie": fin.isoformat(), "date_du_jour": aujourd_hui.isoformat(),
        "couvert_par_la_date": couvert_par_date,
        "jours_restants": (fin - aujourd_hui).days if couvert_par_date else 0,
        "remarques_dossier": v["remarques"] or "aucune",
        "decision": ("SOUS GARANTIE" if couvert_par_date and not exclusion else
                     "GARANTIE ANNULÉE (exclusion)" if exclusion else "HORS GARANTIE (délai dépassé)"),
        "exclusions_generales": EXCLUSIONS,
    }, ensure_ascii=False)


# =============================================================== état partagé
class EtatSAV(TypedDict):
    question: str
    image: Optional[str]                                   # chemin de la photo / capture d'écran
    rapports: Annotated[list[dict], operator.add]          # rapports des agents spécialisés
    journal: Annotated[list[str], operator.add]            # trace des décisions de l'orchestrateur
    prochain: str
    consigne: str
    reponse_finale: str


class Decision(BaseModel):
    """Décision de l'orchestrateur."""
    raisonnement: str = Field(description="Courte justification de la décision.")
    prochain: Literal["depanneur", "verificateur_garantie", "FINISH"] = Field(
        description="Agent à solliciter maintenant, ou FINISH si tout est réuni pour répondre.")
    consigne: str = Field(default="", description="Consigne précise pour l'agent choisi (vide si FINISH).")
    reponse_finale: str = Field(default="", description="Réponse complète au client, en français, si FINISH.")


PROMPT_ORCHESTRATEUR = """Tu es l'orchestrateur du service après-vente d'ElectroNova (distributeur d'électroménager).
Tu reçois la question d'un client, éventuellement une photo ou une capture d'écran de l'appareil, et les rapports
des agents déjà sollicités. Tu ne dépannes pas et ne vérifies pas la garantie toi-même : tu délègues.

Agents disponibles :
- depanneur : diagnostique une panne (code d'erreur, symptôme) à partir du manuel SAV (RAG via MCP)
  et donne la procédure de dépannage et si un technicien est nécessaire.
- verificateur_garantie : vérifie la garantie à partir du numéro de série (registre des ventes).

Règles :
1. Sollicite chaque agent utile une seule fois, avec une consigne précise (produit, code d'erreur, numéro de série
   s'ils sont lisibles sur la photo ou dans la question).
2. Si la panne nécessite un technicien ou une pièce, et qu'un numéro de série est disponible, fais vérifier la garantie.
3. Quand tu as assez d'éléments, choisis FINISH et rédige la réponse finale au client : diagnostic, étapes à suivre,
   statut de garantie et suite (intervention gratuite, devis…). Appuie-toi uniquement sur les rapports.
4. Si la demande ne concerne pas le SAV ElectroNova, choisis directement FINISH et explique poliment ton rôle.
5. Si une information indispensable manque (ex. numéro de série illisible), dis au client ce qu'il doit fournir."""

PROMPT_DEPANNEUR = """Tu es l'agent Dépanneur du SAV ElectroNova.
Utilise les outils de recherche du manuel SAV (serveur MCP) avant de répondre :
- rechercher_documentation pour un code d'erreur ou un symptôme (requête courte : produit + code + mots-clés) ;
- rechercher_par_photo_client si une photo est jointe, pour identifier l'appareil à partir des schémas du manuel.
Lis le code d'erreur sur la photo s'il est visible. Rapport attendu : appareil, code, cause, procédure pas à pas
citée du manuel (avec la page), et si un technicien agréé est requis. N'invente aucune procédure."""

PROMPT_GARANTIE = """Tu es l'agent Vérificateur de garantie du SAV ElectroNova.
Appelle verifier_garantie avec le numéro de série (lisible sur l'étiquette S/N de la photo ou dans la consigne).
Rapport attendu : produit, date d'achat, durée, fin de garantie, décision (sous garantie / hors garantie /
annulée) et motif. Si le numéro de série est absent ou inconnu, dis-le clairement."""


def _message_multimodal(texte: str, image: Optional[str]) -> HumanMessage:
    contenu = [{"type": "text", "text": texte}]
    if image:
        contenu.append({"type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + image_vers_base64(image)}})
    return HumanMessage(content=contenu)


def _texte(message) -> str:
    c = message.content
    return c if isinstance(c, str) else "\n".join(b.get("text", "") for b in c if isinstance(b, dict))


def _trace_outils(messages) -> list[dict]:
    appels = []
    for m in messages:
        if isinstance(m, AIMessage):
            appels += [{"outil": tc["name"], "arguments": {k: (v if k != "image_base64" else "<image>")
                                                           for k, v in tc["args"].items()}}
                       for tc in m.tool_calls]
    return appels


# =============================================================== construction du graphe
def construire_graphe(llm, outils_mcp: list, verbose: bool = True):
    """llm : modèle de chat multimodal. outils_mcp : outils chargés depuis le serveur MCP."""
    outils = {t.name: t for t in outils_mcp}
    decideur = llm.with_structured_output(Decision)

    def log(*a):
        if verbose:
            print(*a)

    # ---------------- Orchestrateur
    async def orchestrateur(etat: EtatSAV):
        rapports = "\n\n".join(f"### Rapport de {r['agent']}\n{r['rapport']}" for r in etat["rapports"]) or "(aucun)"
        deja = [r["agent"] for r in etat["rapports"]]
        message = _message_multimodal(
            f"Question du client : {etat['question']}\n\nAgents déjà sollicités : {deja or 'aucun'}\n\n"
            f"Rapports reçus :\n{rapports}", etat.get("image"))
        if len(etat["rapports"]) >= 4:                        # garde-fou contre les boucles
            d = Decision(raisonnement="Limite d'appels atteinte.", prochain="FINISH",
                         reponse_finale=etat["rapports"][-1]["rapport"])
        else:
            d = await decideur.ainvoke([("system", PROMPT_ORCHESTRATEUR), message])
        if d.prochain in deja:                                # chaque agent une seule fois
            d = await decideur.ainvoke([("system", PROMPT_ORCHESTRATEUR), message,
                                        HumanMessage(f"L'agent {d.prochain} a déjà répondu : choisis un autre agent ou FINISH.")])
        log(f"\n🎯 ORCHESTRATEUR → {d.prochain} | {d.raisonnement}" + (f"\n   consigne : {d.consigne}" if d.consigne else ""))
        return {"prochain": d.prochain, "consigne": d.consigne, "reponse_finale": d.reponse_finale,
                "journal": [f"{d.prochain} : {d.raisonnement}"]}

    def router(etat: EtatSAV):
        return END if etat["prochain"] == "FINISH" else etat["prochain"]

    # ---------------- Agent Dépanneur (LLM <-> ToolNode, outils via MCP)
    async def depanneur(etat: EtatSAV):
        image = etat.get("image")

        @tool
        async def rechercher_par_photo_client(k: int = 3) -> str:
            """Envoie la photo jointe par le client au serveur MCP (recherche par image) pour retrouver le schéma
            de l'appareil correspondant et les passages du manuel de la même page."""
            if not image:
                return "Aucune photo n'a été jointe par le client."
            return await outils["rechercher_par_image"].ainvoke({"image_base64": image_vers_base64(image), "k": k})

        agent = create_agent(model=llm, tools=[outils["rechercher_documentation"], rechercher_par_photo_client],
                             system_prompt=PROMPT_DEPANNEUR)
        res = await agent.ainvoke({"messages": [_message_multimodal(
            f"Consigne de l'orchestrateur : {etat['consigne']}\nQuestion initiale du client : {etat['question']}"
            + ("\n(Une photo est jointe.)" if image else ""), image)]}, {"recursion_limit": 12})
        appels = _trace_outils(res["messages"])
        for a in appels:
            log(f"   🔧 Dépanneur → MCP/{a['outil']}({json.dumps(a['arguments'], ensure_ascii=False)})")
        rapport = _texte(res["messages"][-1])
        log(f"   📋 Rapport du Dépanneur : {rapport[:300]}{'…' if len(rapport) > 300 else ''}")
        return {"rapports": [{"agent": "depanneur", "rapport": rapport, "appels": appels}]}

    # ---------------- Agent Vérificateur de garantie (LLM <-> ToolNode, @tool local)
    agent_garantie = create_agent(model=llm, tools=[verifier_garantie], system_prompt=PROMPT_GARANTIE)

    async def verificateur_garantie(etat: EtatSAV):
        res = await agent_garantie.ainvoke({"messages": [_message_multimodal(
            f"Consigne de l'orchestrateur : {etat['consigne']}\nQuestion initiale du client : {etat['question']}",
            etat.get("image"))]}, {"recursion_limit": 8})
        appels = _trace_outils(res["messages"])
        for a in appels:
            log(f"   🔧 Vérificateur → {a['outil']}({json.dumps(a['arguments'], ensure_ascii=False)})")
        rapport = _texte(res["messages"][-1])
        log(f"   📋 Rapport du Vérificateur : {rapport[:300]}{'…' if len(rapport) > 300 else ''}")
        return {"rapports": [{"agent": "verificateur_garantie", "rapport": rapport, "appels": appels}]}

    g = StateGraph(EtatSAV)
    g.add_node("orchestrateur", orchestrateur)
    g.add_node("depanneur", depanneur)
    g.add_node("verificateur_garantie", verificateur_garantie)
    g.add_edge(START, "orchestrateur")
    g.add_conditional_edges("orchestrateur", router,
                            {"depanneur": "depanneur", "verificateur_garantie": "verificateur_garantie", END: END})
    g.add_edge("depanneur", "orchestrateur")
    g.add_edge("verificateur_garantie", "orchestrateur")
    return g.compile()


async def traiter_demande(graphe, question: str, image: Optional[str] = None) -> dict:
    etat = await graphe.ainvoke({"question": question, "image": image, "rapports": [], "journal": [],
                                 "prochain": "", "consigne": "", "reponse_finale": ""},
                                {"recursion_limit": 15})
    return etat
