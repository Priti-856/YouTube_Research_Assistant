import asyncio
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Import modular tools
from tools import (
    search_youtube_videos,
    fetch_all_transcripts_async,
    run_summarization_pipeline,
    build_faiss_index,
    answer_question,
)

load_dotenv()

# ---------------------------------------------------------
# Page Config & Custom CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="YouTube Research Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF0000 0%, #FF6B6B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #888;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .video-card {
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
        background-color: rgba(128, 128, 128, 0.05);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
for key, default in {
    "research_done": False,
    "topic": "",
    "videos_data": [],
    "research_brief": "",
    "vector_store": None,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Required for summarization, brief synthesis, embeddings, and Q&A.",
    )
    model_name = st.selectbox("LLM Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=0)
    num_videos = st.slider("Number of Videos", min_value=2, max_value=5, value=5)

    st.divider()
    st.markdown(
        """
        **Modular Architecture:**
        1. `youtube_search.py` — Topic Search
        2. `transcript_tool.py` — Async Fetch
        3. `summarizer.py` — Map-Reduce Brief
        4. `rag_qa.py` — FAISS Q&A Mode
        """
    )

    if st.session_state.research_done:
        if st.button("🔄 Reset / New Topic", use_container_width=True):
            for key in ["research_done", "topic", "videos_data", "research_brief", "vector_store", "chat_history"]:
                del st.session_state[key]
            st.rerun()

# ---------------------------------------------------------
# Main Header & Search Form
# ---------------------------------------------------------
st.markdown('<div class="main-header">YouTube Research Assistant Chain</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Search top videos, fetch transcripts in parallel, synthesize a research brief, and chat with the combined knowledge base.</div>',
    unsafe_allow_html=True,
)

with st.form("search_form", clear_on_submit=False):
    col1, col2 = st.columns([4, 1])
    with col1:
        topic_input = st.text_input(
            "Enter a research topic",
            placeholder="e.g., AI Agents in 2026, Quantum Computing basics, React vs Vue...",
            label_visibility="collapsed",
        )
    with col2:
        run_btn = st.form_submit_button("🚀 Run Research", use_container_width=True, type="primary")

# ---------------------------------------------------------
# Pipeline Execution (Integrating All 4 Tools)
# ---------------------------------------------------------
if run_btn:
    if not api_key:
        st.error("Please enter your OpenAI API Key in the sidebar to continue.")
    elif not topic_input.strip():
        st.warning("Please enter a topic to research.")
    else:
        llm = ChatOpenAI(api_key=api_key, model=model_name, temperature=0.3)

        with st.status("Running 4-step YouTube Research Pipeline...", expanded=True) as status:
            # Step 1
            st.write("🔎 **Step 1/4:** Searching YouTube (`tools/youtube_search.py`)...")
            videos = search_youtube_videos(topic_input.strip(), max_results=num_videos)
            if not videos:
                status.update(label="No videos found.", state="error")
                st.stop()
            st.write(f"Found **{len(videos)}** videos.")

            # Step 2
            st.write("⚡ **Step 2/4:** Fetching transcripts in parallel (`tools/transcript_tool.py`)...")
            videos_with_transcripts = asyncio.run(fetch_all_transcripts_async(videos))
            valid_videos = [v for v in videos_with_transcripts if v["status"] == "ok"]
            if not valid_videos:
                status.update(label="No transcripts could be fetched (captions disabled).", state="error")
                st.stop()
            st.write(f"Successfully fetched **{len(valid_videos)}/{len(videos)}** transcripts.")

            # Step 3
            st.write("🧠 **Step 3/4:** Generating summaries & brief (`tools/summarizer.py`)...")
            valid_videos, research_brief = asyncio.run(
                run_summarization_pipeline(llm, topic_input.strip(), valid_videos)
            )

            # Step 4
            st.write("🗂️ **Step 4/4:** Building FAISS index (`tools/rag_qa.py`)...")
            vector_store = build_faiss_index(valid_videos, api_key)

            # Save state
            st.session_state.topic = topic_input.strip()
            st.session_state.videos_data = valid_videos
            st.session_state.research_brief = research_brief
            st.session_state.vector_store = vector_store
            st.session_state.chat_history = []
            st.session_state.research_done = True

            status.update(label="Research pipeline complete!", state="complete", expanded=False)

# ---------------------------------------------------------
# Results Dashboard
# ---------------------------------------------------------
if st.session_state.research_done:
    st.success(f"Showing research results for: **{st.session_state.topic}** ({len(st.session_state.videos_data)} videos indexed)")

    tab_brief, tab_videos, tab_qa = st.tabs(
        ["📄 Research Brief", "🎥 Video Summaries", "💬 Q&A Mode (RAG)"]
    )

    with tab_brief:
        st.markdown(st.session_state.research_brief)
        st.download_button(
            label="📥 Download Brief (.md)",
            data=st.session_state.research_brief,
            file_name=f"research_brief_{st.session_state.topic.replace(' ', '_').lower()}.md",
            mime="text/markdown",
        )

    with tab_videos:
        for idx, vid in enumerate(st.session_state.videos_data, 1):
            with st.container():
                st.markdown('<div class="video-card">', unsafe_allow_html=True)
                c1, c2 = st.columns([1, 2.5])
                with c1:
                    if vid.get("thumbnail"):
                        st.image(vid["thumbnail"], use_container_width=True)
                    st.caption(f"⏱ {vid['duration']} • 👁 {vid['views']}")
                    st.link_button("▶️ Watch on YouTube", vid["url"], use_container_width=True)
                with c2:
                    st.markdown(f"#### {idx}. {vid['title']}")
                    st.caption(f"Channel: **{vid['channel']}**")
                    st.markdown(vid.get("summary", "No summary available."))
                st.markdown("</div>", unsafe_allow_html=True)

    with tab_qa:
        st.markdown("Ask follow-up questions across all indexed video transcripts.")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("📌 View Cited Sources"):
                        for src in msg["sources"]:
                            st.markdown(
                                f"- **[{src['title']}]({src['url']})** ({src['channel']}) — around `~{src['timestamp']}`"
                            )

        user_question = st.chat_input("Ask a question about these videos...")
        if user_question:
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Searching transcripts..."):
                    llm = ChatOpenAI(api_key=api_key, model=model_name, temperature=0.2)
                    result = answer_question(llm, st.session_state.vector_store, user_question)
                    st.markdown(result["answer"])
                    with st.expander("📌 View Cited Sources"):
                        for src in result["sources"]:
                            st.markdown(
                                f"- **[{src['title']}]({src['url']})** ({src['channel']}) — around `~{src['timestamp']}`"
                            )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
                    )