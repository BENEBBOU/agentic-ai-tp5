# TP5 - Agentic AI : LangChain, LangGraph et MCP

Service après-vente multi-agents d'un distributeur d'électroménager **fictif** (« ElectroNova »).

```text
START ─(question + photo)─▶ Orchestrateur ──Finish──▶ END
                             ▲   │      ▲   │
                             │   ▼      │   ▼
                Agent Dépanneur          Agent Vérificateur de garantie
                (LLM ⇄ ToolNode)         (LLM ⇄ ToolNode ─▶ @tool verifier_garantie)
                      │ streamable HTTP (MCP)
                      ▼
                Serveur MCP ─▶ RAG as tool ─▶ ChromaDB (texte + schémas du manuel PDF, CLIP)
```

| Fichier | Rôle |
|---|---|
| [`TP5_SAV_multi_agents.ipynb`](TP5_SAV_multi_agents.ipynb) | Notebook principal : architecture, tests, analyse |
| [`mcp_server.py`](mcp_server.py) | Serveur MCP (FastMCP, streamable HTTP, port 24000) |
| [`rag_core.py`](rag_core.py) | RAG multimodal : PyMuPDF → CLIP → ChromaDB |
| [`sav_agents.py`](sav_agents.py) | Graphe LangGraph : orchestrateur à sortie structurée et deux agents ReAct |
| [`generer_donnees.py`](generer_donnees.py) | Données fictives : manuel SAV PDF, registre des ventes, photos clients |
| [`main.py`](main.py) | Client en ligne de commande |

## Exécution

```bash
uv sync
echo OPENAI_API_KEY=sk-... > .env
uv run python mcp_server.py          # terminal 1
uv run python main.py                # terminal 2 (ou Run All dans le notebook)
```
