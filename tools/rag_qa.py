import re
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def build_faiss_index(videos_data: List[Dict[str, Any]], api_key: str) -> FAISS:
    """Chunk timestamped transcripts and index them into FAISS."""
    documents = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    for video in videos_data:
        if video.get("status") != "ok" or not video.get("transcript"):
            continue
        chunks = splitter.split_text(video["transcript"])
        for chunk in chunks:
            match = re.search(r"\[(\d{2}:\d{2}(?::\d{2})?)\]", chunk)
            first_ts = match.group(1) if match else "00:00"
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "title": video["title"],
                        "channel": video["channel"],
                        "url": video["url"],
                        "timestamp": first_ts,
                    },
                )
            )

    embeddings = OpenAIEmbeddings(api_key=api_key)
    return FAISS.from_documents(documents, embeddings)


def answer_question(llm: ChatOpenAI, vector_store: FAISS, question: str) -> Dict[str, Any]:
    """Retrieve relevant transcript chunks and generate a cited answer."""
    docs = vector_store.similarity_search(question, k=4)

    context_blocks = []
    sources = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        context_blocks.append(
            f"[Source {i}] Video: '{meta['title']}' | Channel: {meta['channel']} | Timestamp: ~{meta['timestamp']}\n"
            f"Content: {doc.page_content}"
        )
        sources.append(meta)

    context = "\n\n".join(context_blocks)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful research assistant. Answer the user's question ONLY using the provided YouTube transcript excerpts. "
                "Always cite the specific video title and timestamp (e.g., *Video Title* at ~04:12) when referencing information. "
                "If the answer is not in the transcripts, clearly state that.",
            ),
            (
                "human",
                "Context from transcripts:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return {"answer": answer, "sources": sources}