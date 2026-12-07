# HYDRO.AI

**Hybrid RAG + Live Web-Search AI Assistant for Water Resources Engineering.**  
Built with **Streamlit**, **FAISS**, **HuggingFace Embeddings**, **Tavily Search**, and **NVIDIA NIM (`google/gemma-4-31b-it`)**.

## Overview
HYDRO.AI combines a local engineering knowledge base (indexed from user-supplied hydrology, hydraulics, and design-code PDFs) with real-time web search to answer technical Water Resources Engineering questions with LaTeX-formatted equations and streaming responses.

## Key Features
- **Hybrid Retrieval Pipeline:** Retrieves top-5 relevant passages from a local FAISS vector store (`all-MiniLM-L6-v2`) and pairs them with live Tavily web results.
- **Engineering-Focused Output:** Prompted for Water Resources Engineering rigor with clean LaTeX math formatting.
- **Fast Local Caching:** Persists the FAISS index (`wre_faiss_index/`) and caches the retriever with `@st.cache_resource`.
- **Real-Time Streaming:** Streams responses from NVIDIA's OpenAI-compatible API with built-in network error handling.
- **Codespaces Ready:** Includes a `.devcontainer` configuration for one-click cloud setup.

## Architecture
`User Query` → `FAISS Local Knowledge Base (k=5)` + `Tavily Live Web Search` → `Context-Augmented Prompt` → `NVIDIA NIM (google/gemma-4-31b-it)` → `Streaming Streamlit UI`

## Tech Stack
- **Frontend:** Streamlit
- **LLM Inference:** NVIDIA NIM (`google/gemma-4-31b-it`) via OpenAI Python SDK
- **RAG & Embeddings:** LangChain Community, `sentence-transformers` (`all-MiniLM-L6-v2`), FAISS (`faiss-cpu`), PyPDF
- **Live Web Search:** Tavily Python SDK

## Quick Start (Local)

### 1. Clone the repository
```bash
git clone [https://github.com/Apurv-Bharadiya/hydro-ai.git](https://github.com/Apurv-Bharadiya/hydro-ai.git)
cd hydro-ai
