from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from langchain_community.document_loaders import YoutubeLoader


def extract_video_id(url: str) -> str | None:
    if not url or not url.strip(): # .strip function removes leading and trailing whitespaces
        return None

    parsed = urlparse(url.strip()) # urlparse breaks the url into it's 6 componenets. ParseResult(scheme='https',netloc='www.youtube.com',path='/watch',params='',query='v=c5Of5WD6JtU',fragment='')
    host = parsed.netloc.lower()

    if host in {"youtu.be", "www.youtu.be"}:
        return parsed.path.strip("/") or None

    if "youtube.com" in host:
        query = parse_qs(parsed.query) # Parse-qs converts the query string into the dictionary.'v=c5Of5WD6JtU' gets converted to {'v':['c5Of5WD6JtU']}
        values = query.get("v")
        if values:
            return values[0]

    return None


def validate_youtube_url(url: str) -> bool:
    return extract_video_id(url) is not None


def load_youtube_transcript(url: str):
    if not validate_youtube_url(url):
        raise ValueError("Please provide a valid YouTube URL.")

    video_id = extract_video_id(url)

    loaders_to_try = [
        YoutubeLoader.from_youtube_url(
            url,
            add_video_info=False,
            language=["en"],
        ),
        YoutubeLoader.from_youtube_url(
            url,
            add_video_info=False,
            language=["en", "hi"],
        ),
        YoutubeLoader.from_youtube_url(
            url,
            add_video_info=False,
        ),
    ]

    last_error = None
    documents = None

    for loader in loaders_to_try:
        try:
            documents = loader.load()
            if documents:
                break
        except Exception as exc:
            last_error = exc

    if not documents:
        raise RuntimeError(
            f"Transcript load failed: {type(last_error).__name__}: {last_error}"
        ) from last_error

    for index, document in enumerate(documents):
        document.metadata = {
            **document.metadata,
            "source": url,
            "video_id": video_id,
            "title": f"YouTube Video ({video_id})",
            "transcript_chunk": index,
        }

    return documents


if __name__ == "__main__":
    docs = load_youtube_transcript("https://www.youtube.com/watch?v=7ArmBVF2dCs")
    print(f"Loaded {len(docs)} document(s)")
    print(docs[0].metadata)


