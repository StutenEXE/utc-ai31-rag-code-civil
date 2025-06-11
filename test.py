from lxml import etree
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from langchain_google_genai import ChatGoogleGenerativeAI
import dotenv
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
import re



# Ensure the environment variable for the Gemini API key is set
dotenv.load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# LLM initialization with the specified model
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", top_p=0.5, temperature=0.1)

# Prompt template to query Gemini
llm_prompt_template = """
Tu es un assistant juridique spécialisé dans le droit français. Tu vas répondre à des questions sur le Code Civil français en utilisant les articles du Code Civil comme contexte.\n
Tu dois répondre de manière concise et précise, en te basant uniquement sur les informations fournies dans le contexte.\n
Tu ne dois pas inventer d'informations ou donner des conseils juridiques. Si tu ne trouves pas de réponse dans le contexte, réponds simplement "Je ne sais pas".\n
Tu dois préciser le numéro de l'article et son titre dans ta réponse, ainsi que le contexte pertinent.\n
Tu expliqueras ta réponse de façon à ce qu'elle soit compréhensible par un non-juriste, en évitant le jargon juridique complexe.\n
.\n
Question: {question} \nContext: {context} \nAnswer:"""

llm_prompt = PromptTemplate.from_template(llm_prompt_template)


# Initialize the GoogleGenerativeAIEmbeddings with the specified model
gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

def parse_article(xml_node):
    """
    Parse an XML node representing an article and extract relevant information.

    Format of an article XML node:
    <article>
        <numero>20-5</numero>
        <titre>Titre Ier bis : De la nationalité française</titre>
        <livre>Livre Ier : Des personnes</livre>
        <chapitre>Chapitre II : De la nationalité française d'origine</chapitre>
        <section>Section 3 : Dispositions communes</section>
        <contenu>Les dispositions contenues dans les articles 19-3 et 19-4 ne sont pas applicables aux enfants nés en France des agents diplomatiques ou des consuls de carrière de nationalité étrangère. Ces enfants ont toutefois la faculté d'acquérir volontairement la qualité de Français conformément aux dispositions de l'article 21-11 ci-après.</contenu>
    </article>
    
    Arguments:
    xml_node -- lxml.etree.Element representing the article

    Returns:
    A dictionary with the article's number, title, book, chapter, section, and content.
    """
    article_data = {
        'numero': xml_node.findtext('numero'),
        'titre': xml_node.findtext('titre'),
        'livre': xml_node.findtext('livre'),
        'chapitre': xml_node.findtext('chapitre'),
        'section': xml_node.findtext('section'),
        'contenu': xml_node.findtext('titre') + "\n" + xml_node.findtext('contenu')
    }
    
    return article_data


def parse_xml(file_path):
    """
    Parse an XML file containing articles and return a list of langchain documents.

    Arguments:
    file_path -- path to the XML file

    Returns:
    A list of documents, each representing an article.
    """
    tree = etree.parse(file_path)
    root = tree.getroot()
    
    documents = []
    
    for article_node in root.findall('article'): 
        article_data = parse_article(article_node)
        # On duplicate les informations de l'article dans le contenu du document
        document = Document(page_content=article_data['contenu'], 
                            metadata={
                                'numero': article_data['numero'],
                                'titre': article_data['titre'],
                                'livre': article_data['livre'],
                                'chapitre': article_data['chapitre'],
                                'section': article_data['section']
                            })
        documents.append(document)
    return documents

def score_metadata_match(query, doc):
    score = 0
    if doc.metadata["numero"] and doc.metadata["numero"] in query:
        score += 3
    return score


def save_chroma(documents):
    """
    Save the list of documents to a Chroma database.

    Arguments:
    documents -- list of langchain documents to be saved
    """
    vectorstore = Chroma.from_documents(
                     documents=documents,               
                     embedding=gemini_embeddings,    
                     persist_directory="./chroma_db" 
                     )

def get_chroma():
    """
    Retrieve the Chroma vector store from the persistent directory.

    Returns:
    The Chroma vector store.
    """
    return Chroma(persist_directory="./chroma_db", embedding_function=gemini_embeddings)

def extract_article_number(query):
    match = re.search(r'\b(?:article|art\.?)\s*[nº°]?\s*(\d+)', query, re.IGNORECASE)
    if not match:
        match = re.search(r'\b(\d{1,4})\b', query)
    return match.group(1) if match else None



def format_docs(docs):
        str = "Voici les articles du Code Civil français pertinents pour votre question :\n\n"
        for doc in docs:
            str += f"Article {doc.metadata['numero']} : {doc.metadata['titre']}\n"
            str += f"Livre : {doc.metadata['livre']}\n"
            str += f"Chapitre : {doc.metadata['chapitre']}\n"
            str += f"Section : {doc.metadata['section']}\n"

            str += f"{doc.page_content}\n\n"
        return str.strip()

def execute(file_path):
    """
    Main function to parse the XML file and save the documents to Chroma.

    Arguments:
    file_path -- path to the XML file
    """
    documents = parse_xml(file_path)
    #save_chroma(documents)
    print(f"Saved {len(documents)} documents to Chroma database.")
    vectorstore = get_chroma()
    
    while True:
        retriever = None
        query = input("Enter your search query (or 'exit' to quit): ")
        if query.lower() == 'exit':
            break
        article_num = extract_article_number(query)
        if article_num:
            print(f"Recherche filtrée par numéro d'article : {article_num}")
            retriever = vectorstore.as_retriever(search_kwargs={"k": 15, "filter": {"numero": article_num}})
            results = retriever.get_relevant_documents(query)
        else:
            retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
            results = retriever.get_relevant_documents(query)
        print(f"Found {len(results)} documents matching your query.")
        for doc in results:
            print(f"- Article {doc.metadata['numero']} : {doc.metadata['titre']}")
        print("Asking the LLM for an answer...")
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | llm_prompt
            | llm
            | StrOutputParser()
        )
        answer = rag_chain.invoke(query)
        print(f"Answer: {answer}\n")


execute("./corpus/corpus_code_civil.xml")