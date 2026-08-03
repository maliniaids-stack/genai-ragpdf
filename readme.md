# Create markdown file content
markdown_content = """# 📄 Interactive PDF & CSV RAG Assistant

A Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain**, **Qdrant**, and **Google Gemini AI**. This application allows users to upload PDF documents and CSV files, automatically chunk and index PDF contents into a vector database, and perform semantic search queries powered by Gemini's LLMs.

---

## 🛠️ Features

* **Multi-Format Support:** Upload and preview CSV files alongside PDF document processing.
* **Smart Text Chunking:** Employs LangChain’s `RecursiveCharacterTextSplitter` to break documents down with overlapping contexts.
* **Vector Indexing:** Vectorizes text chunks using Google Generative AI Embeddings and stores them in a local **Qdrant** database.
* **Dynamic Context Retrieval:** Performs dense cosine similarity searches tailored to the exact query typed by the user.
* **Streamlit Interface:** Clean, reactive web interface with collapsible sections to inspect retrieved context chunks.

---

## 🏗️ Architecture Flow

```text
[PDF Upload] ➡️ [PyPDF Loader] ➡️ [Text Splitter] ➡️ [Gemini Embeddings]
                                                              ⬇️
[LLM Response] ⬅️ [Gemini LLM] ⬅️ [Context + Query] ⬅️ [Qdrant DB Search]