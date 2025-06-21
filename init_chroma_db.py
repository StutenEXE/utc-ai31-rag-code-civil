import xml.etree.ElementTree as ET
from langchain.docstore.document import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from chromadb import Client
from chromadb.config import Settings
import chromadb

import os
import dotenv

dotenv.load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

embedding_function = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

# parser le XML
try:
    tree = ET.parse("./corpus/corpus_code_civil.xml")
    corpus = tree.getroot()
    print("Le XML est valide.")
except ET.ParseError as e:
    print("Erreur: le fichier XML est invalide.")
    print(e)

# récupérer les articles
docs = []
for article in corpus:
    numero = article.find("numero").text
    titre = article.find("titre").text
    livre = article.find("livre").text
    chapitre = article.find("chapitre").text
    section = article.find("section").text
    contenu = article.find("contenu").text

    new_doc = Document(
        page_content="Article " + numero + " : " + contenu,
        metadata={
            "numero": numero,
            "titre": titre,
            "livre": livre,
            "chapitre": chapitre,
            "section": section,
        },
    )

    docs.append(new_doc)

# Créer la collection code_civil (la supprimer avant si elle existe)
client = chromadb.PersistentClient(path="./chroma_db/", settings=Settings(allow_reset=True))

try:
    if client.get_collection("code_civil"):
        client.reset()
        print("Supression de la collection avant la création")
except:
    print("Création de la collection")

col = client.create_collection("code_civil")

print(client.list_collections())  # Liste les collections pour vérifier qu'elle existe

# Sauvegarder les embeddings dans la collection
vectorstore = Chroma.from_documents(
    client=client,
    documents=docs,  # Data
    embedding=embedding_function,  # Embedding model
    persist_directory="./chroma_db",  # Directory to save data
)

# Persister l'information
vectorstore_disk = Chroma(
    persist_directory="./chroma_db",       # Directory of db
    embedding_function=embedding_function   # Embedding model
)

print("initialisation bd terminée")
