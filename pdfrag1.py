import tempfile
import os
import streamlit as st
import pandas as pd

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from openai import OpenAI

# Streamlit Page Config
st.set_page_config(page_title="PDF & CSV RAG", layout="wide")
st.title("📄 Interactive PDF & CSV RAG Assistant")

# --- API KEY & CLIENT SETUP ---
# Store API Key securely (or replace with st.secrets["GEMINI_API_KEY"])
GEMINI_API_KEY = st.sidebar.text_input("Gemini API Key", type="password")

if not GEMINI_API_KEY:
    st.info("Please enter your Gemini API Key in the sidebar to proceed.")
    st.stop()

# Initialize Embeddings & OpenAI-compatible Gemini Client
embedder = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001", 
    google_api_key=GEMINI_API_KEY
)

llm_client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Initialize Qdrant Client (Persistent in session state)
@st.cache_resource
def get_qdrant_client():
    client = QdrantClient(url="http://localhost:6333")
    return client

qdrant_client = get_qdrant_client()

# --- FILE UPLOADS ---
st.subheader("1. Upload Documents")
uploaded_pdfs = st.file_uploader("Upload PDFs", accept_multiple_files=True, type="pdf")
uploaded_csvs = st.file_uploader("Upload CSVs", accept_multiple_files=True, type="csv")

# Display CSV preview if uploaded
if uploaded_csvs:
    for csv_file in uploaded_csvs:
        df = pd.read_csv(csv_file)
        st.write(f"**Preview of {csv_file.name}:**")
        st.dataframe(df)

# Function to process PDFs and build Qdrant Index
def process_pdfs(pdf_files):
    all_docs = []
    
    # Save uploaded bytes to temporary files for PyPDFLoader
    for pdf in pdf_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf.read())
            tmp_path = tmp_file.name
        
        loader = PyPDFLoader(tmp_path)
        all_docs.extend(loader.load())
        os.remove(tmp_path)  # Clean up temp file

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    chunks = text_splitter.split_documents(all_docs)

    # Reset collection and re-index
    collection_name = "my_document"
    try:
        qdrant_client.delete_collection(collection_name)
    except Exception:
        pass

    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embedder,
        retrieval_mode=RetrievalMode.DENSE,
    )
    
    vector_store.add_documents(documents=chunks)
    return vector_store

# Process uploaded PDFs when button is clicked
if uploaded_pdfs and st.button("Index Processed PDFs"):
    with st.spinner("Chunking and indexing PDFs into Qdrant..."):
        st.session_state["vector_store"] = process_pdfs(uploaded_pdfs)
        st.success("Indexing complete!")

# --- SEARCH & QUERY INTERFACE ---
st.subheader("2. Ask Questions")
ques = st.text_input("Enter your question about the uploaded PDFs:")

if st.button("Search") and ques:
    if "vector_store" not in st.session_state:
        st.error("Please upload and index PDFs before searching!")
    else:
        with st.spinner("Retrieving context and generating response..."):
            # 1. Retrieve relevant chunks using the user's ACTUAL question
            found_docs = st.session_state["vector_store"].similarity_search(ques, k=4)
            context = "\n\n".join([doc.page_content for doc in found_docs])

            # 2. Construct Prompt with dynamically retrieved context
            system_prompt = (
                "You are a helpful PDF document assistant. Answer the user's question "
                "strictly based on the following retrieved context:\n\n"
                f"{context}"
            )

            # 3. Call LLM (using valid Gemini model tag)
            response = llm_client.chat.completions.create(
                model="gemini-1.5-flash",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": ques}
                ]
            )

            st.markdown("### Answer:")
            st.write(response.choices[0].message.content)

            with st.expander("View Retrieved Document Chunks"):
                for idx, doc in enumerate(found_docs):
                    st.write(f"**Chunk {idx+1}:**")
                    st.caption(doc.page_content)