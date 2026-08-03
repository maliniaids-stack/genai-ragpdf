
# initialize -        pip install -U langchain-community pypdf
# Instantiate the loader:
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader(
    file_path = "D:\\gen_ai\\methods.pdf",
)
docs=loader.load()
len(docs) # 3 pg of docs


from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
chunks = text_splitter.split_documents(docs)
len(chunks)

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embedder = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview",api_key=" use ur key ")
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams


# Create a Qdrant client for local storage
client = QdrantClient(url="http://localhost:6333")


# Create a collection with dense vectors
client.delete_collection("my_document")
client.create_collection(
    collection_name="my_document",
    vectors_config=VectorParams(size=768, distance=Distance.COSINE),
)



qdrant = QdrantVectorStore(
    client=client,
    collection_name="my_document",
    embedding=embedder,
    retrieval_mode=RetrievalMode.DENSE,
)

qdrant.add_documents(documents=chunks)

query = "How much money did the robbers steal?"
found_docs = qdrant.similarity_search(query)


import streamlit as st
st.write("Hello, user!")
st.title("pdf rag")

uploaded_pdfs = st.file_uploader(
    "Upload data", accept_multiple_files=True, type="pdf"
)
uploaded_csvs = st.file_uploader(
    "Upload data", accept_multiple_files=True, type="csv"
)

for uploaded_file in uploaded_csvs:
    df = pd.read_csv(uploaded_file)
    st.write(df)

    
ques=st.text_input('search your query')


from openai import OpenAI

client = OpenAI(
    api_key="use ur key ",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
SYSTEM_PROMPT = f""" You are a PDF doc reader. Answer questions based on the following context:
{ [doc.page_content for doc in found_docs] }
"""


if st.button("Search"):
    response = client.chat.completions.create(
        model="gemini-3.6-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ques}
        ]
    )
    st.write(response.choices[0].message.content)
