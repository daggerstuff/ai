#!/usr/bin/env python3
"""
YouTube transcript fetcher using Selenium with webdriver-manager.
Adds anti-detection measures to avoid bot detection.
"""

import argparse
import json
import logging
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("youtube_stealth_fetcher")


MAX_TITLE_CHARS = 200


def read_youtube_playlists(playlists_file: Path) -> list[str]:
    """Read YouTube URLs from playlists file and deduplicate."""
    if not playlists_file.exists():
        logger.error(f"YouTube playlists file not found: {playlists_file}")
        return []

    urls = []
    with open(playlists_file, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line and not line.startswith("#"):
                urls.append(line)

    # Deduplicate while preserving order
    seen = set()
    unique_urls = []
    for url in urls:
        if url not in seen:
            seen.add(url)
            unique_urls.append(url)

    logger.info(f"Read {len(urls)} URLs, deduplicated to {len(unique_urls)} unique URLs")
    return unique_urls


def extract_video_id(url: str) -> str | None:
    """Extract video ID from various YouTube URL formats."""
    # Handle youtu.be format
    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?", maxsplit=1)[0]

    # Handle youtube.com/watch format
    if "youtube.com/watch" in url:
        parsed = urlparse(url)
        query_params = parse_qs(parsed.query)
        if "v" in query_params:
            return query_params["v"][0]

    # Handle youtube.com/embed format
    if "youtube.com/embed/" in url:
        return url.split("youtube.com/embed/")[1].split("?", maxsplit=1)[0]

    # Handle youtube.com/v format
    if "youtube.com/v/" in url:
        return url.split("youtube.com/v/")[1].split("?", maxsplit=1)[0]

    # If we can't extract, log warning and return None
    logger.warning(f"Could not extract video ID from URL: {url}")
    return None


def sanitize_filename(text: str) -> str:
    """Sanitize text for use as filename."""
    # Remove or replace problematic characters
    text = re.sub(r"[<>:\"/\\\\|?*\\x00-\\x1f]", "_", text)
    # Remove leading/trailing spaces and dots
    text = text.strip(" .")
    # Limit length
    if len(text) > MAX_TITLE_CHARS:
        text = text[:MAX_TITLE_CHARS]
    return text or "unknown"


def _create_stealth_driver() -> tuple[Any, Any]:
    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option("useAutomationExtension", False)
    chrome_options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/147.0.7727.116 Safari/537.36"
    )

    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return driver, WebDriverWait(driver, 20)


def _open_transcript_panel(driver: Any, wait: Any, video_id: str) -> bool:
    url = f"https://www.youtube.com/watch?v={video_id}"
    logger.info(f"Loading URL: {url}")
    driver.get(url)

    wait.until(expected_conditions.presence_of_element_located((By.ID, "movie_player")))
    time.sleep(2)

    try:
        more_actions_button = wait.until(
            expected_conditions.element_to_be_clickable((By.XPATH, "//button[contains(@aria-label, 'More actions')]"))
        )
        more_actions_button.click()
        time.sleep(1)
    except TimeoutException:
        logger.warning(f"Could not find 'More actions' button for video {video_id}")

    try:
        transcript_option = wait.until(
            expected_conditions.element_to_be_clickable((By.XPATH, "//yt-formatted-string[text()='Open transcript']"))
        )
        transcript_option.click()
        time.sleep(2)
    except TimeoutException:
        logger.warning(f"Could not find 'Open transcript' option for video {video_id}")
        return False

    try:
        wait.until(expected_conditions.presence_of_element_located((By.ID, "body")))
        time.sleep(1)
    except TimeoutException:
        logger.warning(f"Transcript panel did not load for video {video_id}")
        return False
    return True


def fetch_transcript_with_stealth(video_id: str, language_code: str = "en") -> str | None:
    """
    Fetch transcript for a single video using Selenium with stealth settings.

    Args:
        video_id: YouTube video ID
        language_code: Language code for transcript (default: 'en')

    Returns:
        Transcript text if successful, None otherwise
    """
    del language_code
    driver = None
    try:
        driver, wait = _create_stealth_driver()
        if not _open_transcript_panel(driver, wait, video_id):
            return None

        transcript_lines = driver.find_elements(By.CSS_SELECTOR, "#body .cue-group")
        if not transcript_lines:
            transcript_lines = driver.find_elements(By.CSS_SELECTOR, "#body div")

        transcript_texts = [line.text.strip() for line in transcript_lines if line.text.strip()]
        if not transcript_texts:
            logger.warning(f"No transcript text found for video {video_id}")
            return None

        full_text = " ".join(transcript_texts)
        logger.info(
            f"Successfully fetched transcript for {video_id} via stealth Selenium ({len(full_text)} characters)"
        )
        return full_text

    except Exception as e:
        logger.error(f"Error fetching transcript for video {video_id}: {e}")
        return None
    finally:
        if driver:
            driver.quit()


def save_transcript(video_id: str, text: str, output_path: Path) -> bool:
    """Save transcript text to file."""
    try:
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Clean up the transcript text
        text = re.sub(r"\s+", " ", text.strip())

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)

        logger.debug(f"Saved transcript for {video_id} to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving transcript for {video_id}: {e}")
        return False


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch YouTube transcripts using Selenium with anti-detection measures."
    )
    parser.add_argument(
        "--playlists-file",
        type=str,
        default="ai/docs/youtube_playlists.txt",
        help="Path to YouTube playlists file containing URLs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="training/data/transcripts",
        help="Base directory for storing transcripts (will create channel subdirs)",
    )
    parser.add_argument(
        "--channel-name", type=str, default="YouTube_Mix", help="Channel name to use for organizing transcripts"
    )
    parser.add_argument("--language", type=str, default="en", help="Language code for transcripts (default: en)")
    parser.add_argument("--max-videos", type=int, default=0, help="Maximum number of videos to process (0 for all)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos that already have transcript files")
    return parser


def _write_manifest(
    output_dir: Path,
    channel_name: str,
    total_urls: int,
    counts: tuple[int, int, int],
    language_code: str,
) -> None:
    successful, failed, skipped = counts
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "channel": channel_name,
        "total_urls_processed": total_urls,
        "successful": successful,
        "failed": failed,
        "skipped_existing": skipped,
        "output_directory": str(output_dir),
        "languages_attempted": [language_code],
        "method": "stealth-selenium-webdriver-manager",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Processing complete:")
    logger.info(f"  Successful: {successful}")
    logger.info(f"  Failed: {failed}")
    logger.info(f"  Skipped (existing): {skipped}")
    logger.info(f"  Manifest saved to: {manifest_path}")


def main():
    args = _build_arg_parser().parse_args()

    playlists_file = Path(args.playlists_file)
    output_dir = Path(args.output_dir) / args.channel_name
    channel_name = args.channel_name
    language_code = args.language
    max_videos = args.max_videos
    skip_existing = args.skip_existing

    logger.info("Starting YouTube transcript fetcher (Stealth Selenium method)")
    logger.info(f"Playlists file: {playlists_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Channel name: {channel_name}")
    logger.info(f"Language: {language_code}")

    urls = read_youtube_playlists(playlists_file)
    if not urls:
        logger.error("No URLs to process")
        return 1

    if max_videos > 0:
        urls = urls[:max_videos]
        logger.info(f"Limited to first {max_videos} videos")

    successful, failed, skipped = 0, 0, 0
    for i, url in enumerate(urls, 1):
        logger.info(f"Processing [{i}/{len(urls)}]: {url}")
        try:
            video_id = extract_video_id(url)
            if not video_id:
                failed += 1
                continue
            output_file = output_dir / f"{video_id}.txt"
            if skip_existing and output_file.exists():
                logger.debug(f"Skipping existing transcript for {video_id}")
                skipped += 1
                continue
            transcript_text = fetch_transcript_with_stealth(video_id, language_code)
            if transcript_text and save_transcript(video_id, transcript_text, output_file):
                successful += 1
            else:
                failed += 1
        except Exception as e:
            logger.error(f"Unexpected error processing {url}: {e}")
            failed += 1

    _write_manifest(output_dir, channel_name, len(urls), (successful, failed, skipped), language_code)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
