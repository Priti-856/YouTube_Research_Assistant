from typing import List, Dict
from youtube_search import YoutubeSearch


def search_youtube_videos(topic: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search YouTube and return top relevant video metadata."""
    results = YoutubeSearch(topic, max_results=max_results).to_dict()
    videos = []

    for item in results:
        video_id = item.get("id")
        if video_id:
            thumbnails = item.get("thumbnails", [])
            videos.append(
                {
                    "id": video_id,
                    "title": item.get("title", "Untitled"),
                    "channel": item.get("channel", "Unknown"),
                    "duration": item.get("duration", "N/A"),
                    "views": item.get("views", "N/A"),
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "thumbnail": thumbnails[0] if thumbnails else "",
                }
            )
    return videos