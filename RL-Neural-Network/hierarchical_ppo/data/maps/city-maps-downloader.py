import os
import re
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.exceptions import ChunkedEncodingError, RequestException

BASE_URL = "https://www.mobilitysimlab.com"
INDEX_URL = "https://www.mobilitysimlab.com/cityscale-osm-and-sumo-maps/"

# -------- File types to download --------
BASE_EXTS = (
    ".osm",
    ".net.xml",
    ".poly.xml",
    ".trips.xml",
    ".rou.xml",
    ".sumocfg",
)
DOWNLOAD_EXTS = (
    ".osm.pbf",
    ".zip",
    ".7z",
    ".tar.gz",
) + BASE_EXTS + tuple(e + ".gz" for e in BASE_EXTS)

SESSION = requests.Session()
SESSION.headers.update(
    {"User-Agent": "Mozilla/5.0 (compatible; CityMapsDownloader/1.3)"}
)

MAX_RETRIES = 5
CHUNK_SIZE = 1024 * 1024  # 1 MB


def slug_to_city_name(slug: str) -> str:
    slug = slug.strip("/").split("/")[-1]
    slug = re.sub(r"(cityscale|maps?|osm|sumo)", "", slug, flags=re.IGNORECASE)
    parts = [p for p in re.split(r"[-_]+", slug) if p]
    if not parts:
        return "UnknownCity"
    return " ".join(p.capitalize() for p in parts)


def safe_filename(url: str) -> str:
    path = urlparse(url).path
    name = os.path.basename(path)
    if not name:
        name = "downloaded_file"
    return name


def get_soup(url: str) -> BeautifulSoup:
    resp = SESSION.get(url, timeout=30)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def find_city_pages() -> list:
    soup = get_soup(INDEX_URL)
    links = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        full = urljoin(BASE_URL, href)
        if (
            BASE_URL in full
            and full != INDEX_URL
            and re.search(r"(maps|cityscale)", full, re.IGNORECASE)
        ):
            if full not in links:
                links.append(full)

    return links


def find_download_links(page_url: str) -> list:
    soup = get_soup(page_url)
    files = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        full = urljoin(page_url, href)
        if any(full.lower().endswith(ext) for ext in DOWNLOAD_EXTS):
            if full not in files:
                files.append(full)

    return files


def download_file_fresh(url: str, local_path: str):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    # If file exists, assume it's already complete and skip.
    if os.path.exists(local_path):
        print(f"[SKIP] {local_path} already exists")
        return

    attempt = 0
    while attempt < MAX_RETRIES:
        attempt += 1
        # Remove any partial file before retrying.
        if os.path.exists(local_path):
            try:
                os.remove(local_path)
            except OSError:
                pass

        print(f"[TRY {attempt}] {url}")

        try:
            with SESSION.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(local_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)

            print(f"[DONE] {local_path}")
            return

        except (ChunkedEncodingError, RequestException) as e:
            print(f"[WARN] Download error on attempt {attempt}: {e}")

    print(f"[FAIL] Could not download {url} after {MAX_RETRIES} attempts")


def main():
    print(f"Fetching city list from: {INDEX_URL}")
    city_pages = find_city_pages()
    print(f"Found {len(city_pages)} potential city pages.")

    for url in city_pages:
        city_name = slug_to_city_name(url)
        print(f"\n=== City: {city_name} ({url}) ===")
        links = find_download_links(url)

        if not links:
            print("No downloadable map files found for this page.")
            continue

        city_folder = os.path.join(r"RL Neural Network", "maps", city_name)

        for file_url in links:
            local_name = safe_filename(file_url)
            local_path = os.path.join(city_folder, local_name)
            download_file_fresh(file_url, local_path)

    print("\nDone.")


if __name__ == "__main__":
    main()