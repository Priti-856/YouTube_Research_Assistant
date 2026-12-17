import asyncio
from typing import List, Dict, Any, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


async def summarize_single_video(llm: ChatOpenAI, video_data: Dict[str, Any]) -> str:
    """MAP step: Generate a structured summary for a single video."""
    transcript_snippet = video_data["transcript"][:18000]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert research analyst. Summarize the following YouTube video transcript clearly.\n"
                "Include:\n"
                "- **Core Thesis / Main Takeaway** (1-2 sentences)\n"
                "- **Key Points** (3-5 concise bullet points with approximate timestamps if helpful)\n"
                "- **Notable Examples, Stats, or Quotes**",
            ),
            (
                "human",
                "Video Title: {title}\nChannel: {channel}\n\nTranscript:\n{transcript}",
            ),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return await chain.ainvoke(
        {
            "title": video_data["title"],
            "channel": video_data["channel"],
            "transcript": transcript_snippet,
        }
    )


async def synthesize_research_brief(
    llm: ChatOpenAI, topic: str, summaries: List[Dict[str, Any]]
) -> str:
    """REDUCE step: Synthesize a unified research brief across all summaries."""
    combined_summaries = "\n\n---\n\n".join(
        [f"### Video: {s['title']} ({s['channel']})\n{s['summary']}" for s in summaries]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a senior research strategist. Given structured summaries of multiple YouTube videos on a topic, "
                "synthesize a comprehensive, executive-level Research Brief.\n\n"
                "Structure the brief with these exact Markdown sections:\n"
                "1. **Executive Overview**\n"
                "2. **Consensus & Key Themes**\n"
                "3. **Unique Perspectives & Contrasting Views**\n"
                "4. **Actionable Insights / Recommendations**\n"
                "5. **Gaps & Open Questions**",
            ),
            (
                "human",
                "Research Topic: {topic}\n\nVideo Summaries:\n{summaries}",
            ),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return await chain.ainvoke({"topic": topic, "summaries": combined_summaries})


async def run_summarization_pipeline(
    llm: ChatOpenAI, topic: str, valid_videos: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], str]:
    """Run Map (parallel summaries) + Reduce (unified brief) together."""
    tasks = [summarize_single_video(llm, v) for v in valid_videos]
    summaries = await asyncio.gather(*tasks)

    for video, summary in zip(valid_videos, summaries):
        video["summary"] = summary

    brief = await synthesize_research_brief(llm, topic, valid_videos)
    return valid_videos, brief