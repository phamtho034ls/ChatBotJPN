# 🤖 Japanese Study RAG Chatbot

RAG-based chatbot for answering questions from Japanese study materials (PDF, DOCX).

## 🌟 Features

- 📄 Process PDF and DOCX documents with OCR support
- 🔍 Semantic search using vector embeddings
- 💬 Interactive chatbot with Streamlit interface
- 🇯🇵 Japanese language support
- 📚 RAG (Retrieval-Augmented Generation)

## 🛠️ Tech Stack

- **Document Processing**: PyMuPDF, python-docx, Tesseract OCR
- **Embeddings**: Sentence Transformers
- **Vector DB**: ChromaDB / FAISS
- **LLM**: OpenAI GPT (optional)
- **UI**: Streamlit

## 📁 Project Structure
ChatBot_Project/
├── src/
│ ├── chatbot/ # Chatbot logic & UI
│ ├── ingestion/ # Document processing pipeline
│ ├── retrieval/ # Vector store
│ └── utils/ # Utilities
├── scripts/ # Build scripts
├── configs/ # Configuration files
├── data/ # Data directory (gitignored)
└── requirements.txt
