import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_PATH = "data"
CHROMA_PATH = "chroma_db"


def main():
    if os.path.exists(CHROMA_PATH):
        print("Deleting old knowledge base...")
        shutil.rmtree(CHROMA_PATH)

    print("Loading PDF documents...")

    loader = PyPDFDirectoryLoader(DATA_PATH)
    documents = loader.load()

    if not documents:
        print("No PDF files found in the data folder.")
        return

    print(f"Loaded {len(documents)} pages from PDFs.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        print("No text chunks were created. Your PDFs may be image-based.")
        return

    print(f"Created {len(chunks)} text chunks.")

    print("Creating local embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )

    print("Fresh knowledge base created successfully!")


if __name__ == "__main__":
    main()