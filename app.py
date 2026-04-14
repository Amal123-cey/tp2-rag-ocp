import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Veuillez définir OPENAI_API_KEY dans le fichier .env ou dans les variables d'environnement.")

PDF_FOLDER = "./pdfs"
STORE_DIR = "./store"

PROMPT_TEMPLATE = """Answer the following question based only on provided context
The context is about OCP Annual Financial Report 2023
The context is delimited by <context> tag
The user question is delimited by <question> tag
If the answer is not found in the context, answer : JE NE SAIS PAS
<context>
{context}
</context>
<question>
{question}
</question>
"""


def build_vectorstore(pdf_folder: str = PDF_FOLDER, persist_directory: str = STORE_DIR):
    loader = PyPDFDirectoryLoader(path=pdf_folder)
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="o200k_base",
        chunk_size=300,
        chunk_overlap=20,
    )
    chunks = loader.load_and_split(text_splitter)
    embedding_model = OpenAIEmbeddings(model="text-embedding-ada-002")
    vectorstore = Chroma.from_documents(
        chunks,
        embedding_model,
        collection_name="rapport_ocp_V2",
        persist_directory=persist_directory,
    )
    vectorstore.persist()
    return vectorstore


def create_retriever(vectorstore, k: int = 5):
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def get_llm(model: str = "gpt-4o-mini", temperature: float = 0.0):
    return ChatOpenAI(model=model, temperature=temperature)


def rag(query: str, retriever, llm, prompt_template: str = PROMPT_TEMPLATE):
    docs = retriever.invoke(query)
    context = ". ".join(d.page_content for d in docs)
    prompt = prompt_template.format(context=context, question=query)
    response = llm.invoke(prompt)
    return response.content


def main():
    print("Chargement du vecteur store à partir des PDFs...")
    vectorstore = build_vectorstore()
    retriever = create_retriever(vectorstore, k=5)
    llm = get_llm()
    print("Vector store construit et retrieveur prêt.")

    questions = [
        "Chiffre d'affaire de l'OCP en 2023",
        "Quelles sont les performances financières de l'OCP en 2023",
        "État du résultat global consolidé",
    ]

    for question in questions:
        print("\nQUESTION:", question)
        answer = rag(question, retriever, llm)
        print("RÉPONSE:", answer)


if __name__ == "__main__":
    main()
