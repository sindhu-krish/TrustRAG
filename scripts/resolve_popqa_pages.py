"""Look up the Wikipedia page id of every PopQA subject and save the table.

The result is stored in git, so you only need this after changing the PopQA revision.
Index builds never call the live API: its answers change over time.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from tqdm import tqdm

from grounded_qa.data.popqa import PAGES_PATH, PopQALoader
from grounded_qa.utils.cli import parse_config
from grounded_qa.utils.files import atomic_path

API = "https://en.wikipedia.org/w/api.php"
TITLES_PER_REQUEST = 50  # The API's maximum.
ATTEMPTS = 8
PAUSE_SECONDS = 2  # The API answers faster clients with HTTP 429.


def retry_delay(error: OSError, attempt: int) -> float:
    """Wait as long as the API asks for, or twice as long after every failure."""
    if isinstance(error, urllib.error.HTTPError):
        requested = error.headers.get("Retry-After", "")
        if requested.isdigit():
            return float(requested) + 1
    return 5.0 * 2**attempt


def query(titles: list[str]) -> dict[str, Any]:
    """Ask the API about up to 50 titles, following redirects."""
    parameters = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "titles": "|".join(titles),
    }
    request = urllib.request.Request(
        API,
        data=urllib.parse.urlencode(parameters).encode(),
        headers={"User-Agent": "grounded_qa-research-script/0.1"},
    )
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)["query"]
        except OSError as error:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(retry_delay(error, attempt))
    raise AssertionError("unreachable")


def page_ids(titles: list[str], answer: dict[str, Any]) -> dict[str, int]:
    """Map each requested title to its page id. Titles without a page are left out."""
    renamed = {
        step["from"]: step["to"]
        for kind in ("normalized", "redirects")
        for step in answer.get(kind, [])
    }
    ids = {page["title"]: page["pageid"] for page in answer["pages"] if "pageid" in page}
    result = {}
    for title in titles:
        target = title
        for _ in range(3):  # At most: normalize, redirect, double redirect.
            target = renamed.get(target, target)
        if target in ids:
            result[title] = ids[target]
    return result


def main() -> None:
    """Run the script."""
    config = parse_config(__doc__)
    titles = PopQALoader(config.data.sources["popqa"]).all_subject_titles()
    pages: dict[str, int] = {}
    for start in tqdm(range(0, len(titles), TITLES_PER_REQUEST), unit="request"):
        batch = titles[start : start + TITLES_PER_REQUEST]
        pages |= page_ids(batch, query(batch))
        time.sleep(PAUSE_SECONDS)
    with atomic_path(PAGES_PATH) as temporary:
        text = json.dumps(pages, indent=0, sort_keys=True, ensure_ascii=False)
        temporary.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"Found {len(pages)} of {len(titles)} pages: {PAGES_PATH}")


if __name__ == "__main__":
    main()
