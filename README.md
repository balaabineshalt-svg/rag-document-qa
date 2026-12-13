📄 AI Document Q&A System (RAG)

A live Retrieval-Augmented Generation (RAG) web application built with Python, Streamlit, FAISS, HuggingFace Sentence-Transformers, and the Groq LLM API (openai/gpt-oss-120b). Upload any PDF and ask natural-language questions with grounded, page-cited answers.
🔗 Live Demo: [Your-Streamlit-Link]

🏗️ How It Works (Architecture)

Show Code
Download diagram SVG

✨ Key Features

• Zero-Hallucination Grounding: Answers strictly from retrieved document chunks and cites exact [Page X] numbers.
• Fast Local Vector Search: Uses all-MiniLM-L6-v2 embeddings and FAISS (IndexFlatL2) with Streamlit resource caching for low-latency retrieval.
• Source Transparency: Includes an expandable "View Retrieved Source Chunks" inspector so users can verify the exact text used to generate each answer.

🛠️ Tech Stack

• Frontend & Hosting: Streamlit, Streamlit Community Cloud
• Embeddings & Vector DB: Sentence-Transformers (all-MiniLM-L6-v2), FAISS (faiss-cpu)
• LLM Inference: Groq API (openai/gpt-oss-120b)
• PDF Parsing: PyPDF
