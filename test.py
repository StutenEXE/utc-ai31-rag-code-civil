import dotenv
import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from lxml import etree

from langchain_community.docstore.document import Document
from langchain_community.vectorstores import Chroma

# from ragas.dataset_schema import SingleTurnSample
# from ragas.llms import LangchainLLMWrapper
# from ragas.metrics import Faithfulness


def get_article_data(article):
    """
    Extracts the title and number from an article element.
    """
    return {
        "numero": article.find("numero").text,
        "titre": article.find("titre").text if article.find("titre") is not None else "",
        "livre": article.find("livre").text if article.find("livre") is not None else "",
        "chapitre": article.find("chapitre").text if article.find("chapitre") is not None else "",
        "section": article.find("section").text if article.find("section") is not None else "",
        "contenu": article.find("contenu").text,
    }

dotenv.load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# Load the XML file
xml_file_path = "corpus/corpus_code_civil.xml"
tree = etree.parse(xml_file_path)
root = tree.getroot()

docs = []

for article in root.findall("article"):
    article_data = get_article_data(article)
    print(f"Processing article {article_data['numero']}...")
    content = f"""{article_data.get("livre", "")}
    {article_data.get("titre", "")}
    {article_data.get("chapitre", "")}
    Article {article_data['numero']}
    {article_data['contenu']}
    """
    docs.append(Document(page_content=content, metadata={
        "titre": article_data["titre"],
        "livre": article_data["livre"],
        "chapitre": article_data["chapitre"],
        "section": article_data["section"],
    }))

gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# Sauvegarde - Prends du temps
# vectorstore = Chroma.from_documents(
#     documents=docs,
#     embedding=gemini_embeddings,
#     persist_directory="./chroma_db",
# )

# Chargement a partir du disque
vectorstore_disk = Chroma(
    embedding_function=gemini_embeddings,
    persist_directory="./chroma_db",
)

# search_kwargs={'k': nb_docs_renvoyés, 'filter': {'metadata':'filtre'}}
retriever = vectorstore_disk.as_retriever(search_kwargs={'k': 10})

# print(retriever.get_relevant_documents("mariage"))

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", top_p=0.1, temperature=0.1)

llm_prompt_template = """
Tu es un conseiller juridique spécialisé dans le droit français, plus particulièrement le droit civil.
Tu vas répondre à des demandes sur le Code Civil français.
Si tu ne connais pas la réponse, tu réponds "Je ne sais pas".
Réponds de manière formelle, précise et concise. Tu dois citer tous les articles du Code Civil français pertinents dans ta réponse, en explicitant leur numéro et leur titre.
Voici la question de l'utilisateur : {question}
Voici les articles pertinents du Code Civil français :
{context}
Repond à la demande :
"""

def format_docs(docs):
    print(docs)
    print(f"Formatting {len(docs)} documents for the LLM prompt.")
    return "\n\n".join(doc.page_content for doc in docs)

def prompt_info(question):
    search_kwargs = {'k': 10}
    if "article" in  str.lower(question):
        words = question.split(" ")
        for i, word in enumerate(words):
            if word == "article" and (words[i + 1].isdigit() or "-" in words[i + 1]):
                search_kwargs['filter'] = {'article': words[i+1]}
                break
    retreiver = vectorstore_disk.as_retriever(search_kwargs=search_kwargs)
    return { "context": retriever | format_docs, "question": question}

llm_prompt = PromptTemplate.from_template(llm_prompt_template)

rag_chain = (
     RunnablePassthrough()
    #{ "context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_info
    | llm_prompt
    | llm
    | StrOutputParser()
)

# request = ("Dans quel article se trouve la question de la responsabilite extra contractuelle dans le code civil ? Je ne veux qu'un seul article.")
request = "Cite moi l'article 585"
# request = ("Un vase etait mal mis dans un rayon de magasin et il est tombé quand je suis passé et le vendeur me réclame un indemnité. Est-ce qu'il est en droit de me la demander ?")
res = rag_chain.invoke(request)
print(res)

# llm_evaluator = Faithfulness(llm=LangchainLLMWrapper(llm))
# print(llm_evaluator.single_turn_score(SingleTurnSample(
#         user_input="Dans quel article se trouve la question de la responsabilite extra contractuelle dans le code civil ? Je ne veux qu'un seul article.",
#         response="L'article fondamental pour la question de la responsabilite extra contractuelle dans le code civil est l'article 1240",
#         retrieved_contexts=[
#             ""
#         ]
# )))