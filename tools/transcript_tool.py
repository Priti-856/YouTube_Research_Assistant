import asyncio
from typing import List, Dict, Any
from youtube_transcript_api import YouTubeTranscriptApi


def format_timestamp(seconds: float) -> str:
    """Convert seconds into MM:SS or HH:MM:SS format."""
    seconds = int(seconds)
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


async def fetch_single_transcript(video: Dict[str, str]) -> Dict[str, Any]:
    """Fetch transcript for a single video using youtube-transcript-api v1.2+."""
    loop = asyncio.get_running_loop()

    def _fetch():
        try:
            ytt_api = YouTubeTranscriptApi()
            # New API in v1.2+: instantiate class, call .fetch(), then .to_raw_data()
            fetched = ytt_api.fetch(video["id"], languages=["en", "en-US", "en-GB"])
            transcript_list = fetched.to_raw_data()

            full_text = ""
            segments = []
            for entry in transcript_list:
                ts = format_timestamp(entry["start"])
                text = entry["text"].replace("\n", " ").strip()
                full_text += f"[{ts}] {text} "
                segments.append({"start": entry["start"], "ts": ts, "text": text})

            return {
                **video,
                "transcript": full_text.strip(),
                "segments": segments,
                "status": "ok",
            }
        except Exception as e:
            return {
                **video,
                "transcript": "",
                "segments": [],
                "status": "error",
                "error": str(e),
            }

    return await loop.run_in_executor(None, _fetch)


async def fetch_all_transcripts_async(videos: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Fetch transcripts for all videos in parallel using asyncio.gather."""
    tasks = [fetch_single_transcript(v) for v in videos]
    return await asyncio.gather(*tasks)