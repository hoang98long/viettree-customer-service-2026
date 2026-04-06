import os
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

def ingest_documents():
    # Path to docs directory
    docs_path = os.path.join(os.path.dirname(__file__), "..", "docs")
    db_path = os.path.join(os.path.dirname(__file__), "..", "db")

    # Load documents
    loader = Docx2txtLoader(os.path.join(docs_path, "VietTreeAI.docx"))
    documents = loader.load()

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    # Initialize embeddings
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")

    # Create vectorstore
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory=db_path)
    print("Documents ingested and vectorstore created.")

if __name__ == "__main__":
    ingest_documents()
