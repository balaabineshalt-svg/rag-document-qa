import os
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

st.set_page_config(page_title="AI Document Q&A (RAG)", page_icon="📄")
st.title("📄 Chat with Your PDF (RAG App)")

# Load free local embedding model (cached so it loads only once)
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()
api_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", "")).strip()
client = Groq(api_key=api_key)


# Helper: Split long text into overlapping chunks
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks

# 1. File Uploader
uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")

if uploaded_file:
    # Process PDF once per upload
    if "index" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
        with st.spinner("Reading and indexing your PDF..."):
            reader = PdfReader(uploaded_file)
            full_text = ""
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                full_text += f"\n[Page {page_num + 1}]\n{page_text}"

            chunks = chunk_text(full_text)
            embeddings = embedder.encode(chunks)

            # Build FAISS vector index
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatL2(dimension)
            index.add(np.array(embeddings, dtype="float32"))

            st.session_state["index"] = index
            st.session_state["chunks"] = chunks
            st.session_state["file_name"] = uploaded_file.name
        st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}!")

    # 2. Question & Answer Box
    question = st.text_input("Ask a question about this document:")

    if question:
        with st.spinner("Searching document and generating answer..."):
            # Retrieve top 3 matching chunks
            q_embedding = embedder.encode([question])
            distances, indices = st.session_state["index"].search(
                np.array(q_embedding, dtype="float32"), k=3
            )
            retrieved_chunks = [st.session_state["chunks"][i] for i in indices[0]]
            context = "\n\n---\n\n".join(retrieved_chunks)

            prompt = f"""Answer the user's question using ONLY the document context provided below.
If the answer is not in the context, say "I cannot find that in the uploaded document."
Include the [Page X] citation where you found the information.

Context:
{context}

Question: {question}"""

            chat = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="openai/gpt-oss-120b",
            )
            st.markdown("### Answer")
            st.write(chat.choices[0].message.content)

            with st.expander("View Retrieved Source Chunks"):
                st.text(context)
