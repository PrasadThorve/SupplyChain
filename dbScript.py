# vectorize_suppliers.py

from dotenv import load_dotenv
import os
from pathlib import Path
import pdfplumber  # For PDF text extraction

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain.schema import Document

# Load environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Set folder path
SUPPLIER_FOLDER = "data"

# Initialize embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Initialize text splitter
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=50)

# Function to extract text from PDF
def extract_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

# Load all PDF files and convert to Document objects
all_docs = []
for pdf_file in Path(SUPPLIER_FOLDER).glob("*.pdf"):
    supplier_text = extract_text_from_pdf(pdf_file)
    # Add metadata for reference
    metadata = {"source": pdf_file.name}
    doc = Document(page_content=supplier_text, metadata=metadata)
    all_docs.append(doc)

# Split documents into chunks
split_docs = text_splitter.split_documents(all_docs)

print(f"[INFO] Total chunks created: {len(split_docs)}")

# Create FAISS vector database
db = FAISS.from_documents(split_docs, embeddings)

# Save FAISS index locally
FAISS_SAVE_PATH = "vector_db/faiss_index"
os.makedirs(FAISS_SAVE_PATH, exist_ok=True)
db.save_local(FAISS_SAVE_PATH)

print(f"[INFO] FAISS vector database saved at {FAISS_SAVE_PATH}")
