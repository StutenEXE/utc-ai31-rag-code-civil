import os

import dotenv
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_community.vectorstores.chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

def load_chroma_db(embedding_function):
    vectorstore_disk = Chroma(
        persist_directory="./chroma_db",       # Directory of db
        embedding_function=embedding_function   # Embedding model
    )

    return vectorstore_disk

# Loading secrets
dotenv.load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# Initialisation du modèle LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", top_p=0.1, temperature=0.1)

# Chargement a partir du retreiver à partir de la base de données Chroma
gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

vectorstore_disk = load_chroma_db(gemini_embeddings)

retriever = vectorstore_disk.as_retriever(search_kwargs={'k': 10})

# Création du prompt pour le modèle LLM
PROMPT_TEMPLATE = PromptTemplate.from_template("""Tu es un conseiller juridique spécialisé dans le droit français, plus particulièrement le droit civil.
Tu vas répondre à des demandes sur le Code Civil français.
Si tu ne connais pas la réponse, tu réponds "Je ne sais pas".
Réponds de manière formelle, précise et concise. Tu dois citer tous les articles du Code Civil français pertinents dans ta réponse, en explicitant leur numéro et leur titre.
Voici la question de l'utilisateur : {question}
Voici les articles pertinents du Code Civil français :
{context}
Repond à la demande :
""")

# Création de la chaîne de question-réponse avec le modèle LLM et le retriever
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={'prompt': PROMPT_TEMPLATE},
    return_source_documents=True,
)

# Fonction pour interroger le RAG avec une requête
def interroger_RAG(requete):
    res = qa.invoke({'query': requete})
    return res['result']