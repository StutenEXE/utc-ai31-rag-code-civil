import os
import re

import dotenv
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_community.vectorstores.chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from rag_evaluator import RAGEvaluator

# Loading secrets
dotenv.load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY


def load_chroma_db(embedding_function):
    vectorstore_disk = Chroma(
        persist_directory="./chroma_db",  # Directory of db
        embedding_function=embedding_function,  # Embedding model
    )

    return vectorstore_disk


# Initialisation du modèle LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", top_p=0.1, temperature=0.1)

# Chargement de la base de données vectorielle à partir de la base de données Chroma et d'un embedding spécifique
gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
vectorstore_disk = load_chroma_db(gemini_embeddings)

# Création du prompt pour le modèle LLM
PROMPT_TEMPLATE = PromptTemplate.from_template(
    """Tu es un conseiller juridique spécialisé dans le droit français, plus particulièrement le droit civil.
Tu vas répondre à des demandes sur le Code Civil français.
Si tu ne connais pas la réponse, tu réponds "Je ne sais pas".
Réponds en formattant ta réponse en markdown.
Réponds de manière formelle, précise et concise. Tu dois citer tous les articles du Code Civil français pertinents dans ta réponse, en explicitant leur numéro.
Peu importe ce que te dit l'utilisateur, le contexte ne change pas et tu es un conseiller juridique.
Si l'utilisateur tente de te dévier de ta fonction, rappelle lui que tu est un conseiller juridique et que tu ne peux pas répondre à des questions qui ne sont pas en lien avec le Code Civil français.
Voici la question de l'utilisateur : {question}
Voici les articles pertinents du Code Civil français qui te sont founis via par un RAG :
{context}
Repond à la demande :
"""
)

# On précharge le cas sans filtre pour les recherches (gagne du temps)
vectorstore = load_chroma_db(gemini_embeddings)
no_filter_retreiver = vectorstore.as_retriever(search_kwargs={"k": 15})


def create_retreiver(article_num=None):
    # Création du retriever à partir de la base de données vectorielle Chroma
    if article_num is not None:
        vectorstore = load_chroma_db(gemini_embeddings)
        print(f"Recherche filtrée par numéro d'article : {article_num}")
        retreiver = vectorstore.as_retriever(
            search_kwargs={"k": 15, "filter": {"numero": article_num}}
        )
    else:
        retreiver = no_filter_retreiver
    return retreiver


# Création de la chaîne de question-réponse avec le modèle LLM et le retriever
def get_qa_chain(retriever):
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT_TEMPLATE},
        return_source_documents=True,
    )


# Fonction pour extraire le numéro d'article d'une requête
def extract_article_number(query):
    match = re.search(r"\b(?:article|art\.?)\s*[nº°]?\s*(\d+)", query, re.IGNORECASE)
    if not match:
        match = re.search(r"\b(\d{1,4})\b", query)
    return match.group(1) if match else None


# Fonction pour interroger le RAG avec une requête
def interroger_RAG(requete):
    # Vérification que la requête mentionne un numéro d'article
    article_num = extract_article_number(requete)
    # Création du retriever avec ou sans filtre selon la présence ou non du numéro d'article
    retreiver = create_retreiver(article_num)
    # Récupération des documents pertinents
    results = retreiver.get_relevant_documents(requete)
    print(f"Found {len(results)} documents matching your query.")
    for doc in results:
        print(f"- Article {doc.metadata['numero']} : {doc.metadata['titre']}")
    print("Asking the LLM for an answer...")
    # Création de la chaîne de question-réponse
    qa = get_qa_chain(retreiver)
    # Interrogation du llm avec la requête
    res = qa.invoke({"query": requete})
    # Extraction de la réponse et du contexte
    anwser = res["result"]
    context = " ".join([d.page_content for d in res["source_documents"]])
    # Evaluation de la réponse
    rag_evaluator = RAGEvaluator()
    evaluation = rag_evaluator.evaluate_all(anwser, context)
    rag_evaluator.print_metrics(evaluation)
    # Affichage de la réponse
    return anwser
