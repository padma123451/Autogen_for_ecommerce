Multi-Agent RAG System (AutoGen + ChromaDB + Streamlit)

This project implements a Retrieval-Augmented Generation (RAG) system using a multi-agent architecture powered by Microsoft AutoGen and ChromaDB, with a Streamlit web interface for deployment and interaction.

It demonstrates how specialized AI agents can collaboratively retrieve and reason over structured knowledge (products and orders) and generate grounded answers using Large Language Models.

🚀 Key Features

Multi-agent orchestration with AutoGen

Vector database using ChromaDB

Domain-specific agents:

Product Information Agent

Order Information Agent

Tool-based retrieval (no hallucinated answers)

Asynchronous execution

Secure API key handling via environment variables

Interactive web UI built with Streamlit

Production-style, interview-ready architecture

🧠 System Architecture
User (Streamlit UI)
        |
GroupChat Manager (AutoGen)
        |
--------------------------------
| Product Agent | Order Agent |
--------------------------------
        |
    ChromaDB Vector Store
        |
  Grounded LLM Response


Windows

setx OPENAI_API_KEY "your_api_key_here"


Linux / macOS

export OPENAI_API_KEY="your_api_key_here"

▶️ Run the Project
Run Backend (CLI)
python multi_agent_rag.py

Run Streamlit App
streamlit run app.py


Open in browser:
http://localhost:8501