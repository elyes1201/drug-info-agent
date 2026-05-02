from langchain_core.tools import tool
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langgraph.prebuilt import create_react_agent
api_key = os.getenv("MISTRAL_API_KEY")
llm=ChatMistralAI(model="mistral-small-latest", api_key=api_key)
@tool
def rechercher_medicament(nom_medicament: str):
    """ Recherche des informations générale 
    sur un médicament à partir de son nom. """
    return f"Le {nom_medicament} est un médicament couramment utilisé en pharmacologie."

@tool 
def calculer_dosage(nom_medicament:str, poids_kg: float):
    """Calcule la dose recommandée 
    d'un médicament en fonction du poids du patient en kg."""
    return f"La dose recommandée de {nom_medicament} pour un patient de {poids_kg}kg est de {poids_kg * 15}mg."

@tool 
def repondre_directement(message:str):
    """Répond directement à une question simple ou une salutation sans avoir
    besoin d'informations sur un médicament."""
    return message

tools = [rechercher_medicament, calculer_dosage, repondre_directement]
agent = create_react_agent(llm, tools)

while True:
    question = input("Posez votre question : ")
    reponse = agent.invoke({"messages": [("human", question)]})
    print(reponse["messages"][-1].content)
