"""Client en ligne de commande du SAV multi-agents.

1) Terminal 1 :  uv run python mcp_server.py
2) Terminal 2 :  uv run python main.py
   Question : Ma machine affiche ce code, que faire ?
   Photo (chemin, Entrée si aucune) : exemples/photo_lave_linge_E03.png
"""
import asyncio
import os

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from sav_agents import construire_graphe, traiter_demande

load_dotenv(override=True)


async def main():
    client = MultiServerMCPClient({"sav": {"transport": "streamable_http", "url": "http://127.0.0.1:24000/mcp"}})
    outils = await client.get_tools()
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), temperature=0)
    graphe = construire_graphe(llm, outils)
    print("SAV ElectroNova — tapez 'exit' pour quitter.")
    while True:
        question = input("\nQuestion : ").strip()
        if question.lower() in ("exit", "quit"):
            break
        photo = input("Photo (chemin, Entrée si aucune) : ").strip() or None
        etat = await traiter_demande(graphe, question, photo)
        print("\n================ RÉPONSE ================\n" + etat["reponse_finale"])


if __name__ == "__main__":
    asyncio.run(main())
