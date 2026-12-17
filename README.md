# 🎬 YouTube Research Assistant Chain

An AI-powered research assistant built with **LangChain**, **FAISS**, and **Streamlit** that takes any topic, finds the top relevant YouTube videos, fetches their transcripts in parallel, generates structured summaries + a unified research brief, and lets you chat with the combined knowledge base with timestamp citations.

---

## ✨ Features

* **Automated Topic Search:** Finds the top relevant YouTube videos for any research query using `youtube-search`.
* **Parallel Async Transcript Fetching:** Fetches timestamped transcripts for all videos simultaneously using `asyncio` and `youtube-transcript-api` (v1.2+ compatible).
* **Map-Reduce Summarization:** Summarizes each video individually (Map) and synthesizes a unified, executive-level **Research Brief** (Reduce).
* **Interactive Q&A Mode (RAG):** Indexes all timestamped transcripts into a **FAISS** vector store so you can ask follow-up questions with direct video and timestamp citations.
* **Modular Architecture:** Every step of the pipeline is cleanly separated into its own tool module under `tools/`.
* **Modern Streamlit UI:** Features progress status tracking, tabbed navigation (**Research Brief**, **Video Summaries**, **Q&A Mode**), video cards, and one-click `.md` brief download.

---
## 🏗️ 4-Step Architecture

```text
Topic Input
   │
   ▼
Step 1: Topic Search (tools/youtube_search.py)
   │   └── Finds top 5 relevant videos via youtube-search
   ▼
Step 2: Transcript Fetch (tools/transcript_tool.py)
   │   └── Fetches timestamped transcripts in parallel (asyncio)
   ▼
Step 3: Map-Reduce Summarization (tools/summarizer.py)
   │   ├── Map: Structured summary per video
   │   └── Reduce: Unified Research Brief across all videos
   ▼
Step 4: Q&A Mode / RAG (tools/rag_qa.py)
       └── Chunks & indexes transcripts in FAISS for cited Q&A
```

## 🛠️ Tech Stack
* **Language:** Python 3.13

* **Framework:** LangChain (LCEL)

* **Frontend:** Streamlit

* **Vector Store:** FAISS (faiss-cpu)

* **YouTube Tools:** youtube-search, youtube-transcript-api

* **LLM & Embeddings:** OpenAI API (gpt-4o-mini / gpt-4o)


## 🚀 Getting Started
**1. Clone the Repository**
   
git clone [https://github.com/Priti-856/](https://github.com/Priti-856/)<your-repo-name>.git
cd <your-repo-name>

**2. Create & Activate a Virtual Environment**

python3 -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate          # Windows

**3. Install Dependencies**
pip install -r requirements.txt

**4. Set Up Environment Variables**
Create a .env file in the root directory (or enter your key directly in the app's sidebar):
OPENAI_API_KEY=your_openai_api_key_here

**5. Run the App**
streamlit run app.py


## 💡 Usage
->Enter your OpenAI API Key in the left sidebar (if not set in .env).

->Select your preferred LLM Model and the Number of Videos (2–5).

->Type a research topic (e.g., AI Agents in 2026, Quantum Computing basics) and click Run Research.

->**Explore the three tabs:**
   📄 Research Brief: Read the synthesized brief and download it as a .md file.

   🎥 Video Summaries: View individual video cards, thumbnails, links, and structured summaries.

   💬 Q&A Mode (RAG): Ask follow-up questions across all indexed transcripts with cited sources and timestamps.

## 👤 Author
Priti 


