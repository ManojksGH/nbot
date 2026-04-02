# vector_database.py
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from fastembed import TextEmbedding
from langchain_community.embeddings import FastEmbedEmbeddings
import os

# Configuration
DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"
MODEL_NAME = "BAAI/bge-small-en-v1.5" # Changed
CHUNK_SIZE = 600  # Increased for better context (MPNet handles longer chunks well)
CHUNK_OVERLAP = 100  # Increased overlap for better continuity

def load_pdf_files(data_path: str):
    """Load PDF files with progress tracking"""
    try:
        loader = DirectoryLoader(
            data_path,
            glob="*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True
        )
        docs = loader.load()
        print(f"✓ Loaded {len(docs)} pages from {len(list(os.listdir(data_path)))} PDFs")
        return docs
    except Exception as e:
        print(f"✗ Failed to load PDFs: {str(e)}")
        return []

def create_chunks(documents):
    """Optimized chunking for MPNet embeddings"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True
    )
    return text_splitter.split_documents(documents)

def get_mpnet_embeddings():
    
    return FastEmbedEmbeddings(
        model_name=MODEL_NAME)

def create_vector_store():
    """End-to-end pipeline"""
    # 1. Load documents
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data directory not found at {DATA_PATH}")
    
    documents = load_pdf_files(DATA_PATH)
    if not documents:
        raise ValueError("No documents loaded")
    
    # 2. Create chunks
    chunks = create_chunks(documents)
    print(f"✓ Created {len(chunks)} chunks (avg. {CHUNK_SIZE} chars)")
    
    # 3. Initialize MPNet embeddings
    embeddings = get_mpnet_embeddings()
    
    # 4. Create and save FAISS store
    os.makedirs(os.path.dirname(DB_FAISS_PATH), exist_ok=True)
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_FAISS_PATH)
    print(f"✓ Saved vector store to {DB_FAISS_PATH}")
    return db

if __name__ == "__main__":
    create_vector_store()