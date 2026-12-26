#!/usr/bin/env python3
import json
import pathlib
import time
import urllib.parse
import urllib.request

DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.es"
SPLIT = "train"
LIMIT = 5000
PAGE_SIZE = 100
OUTPUT = pathlib.Path("data/wikipedia_es_5000.jsonl")


def fetch(offset: int, length: int) -> dict:
    query = urllib.parse.urlencode({
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{query}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                return json.load(response)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with OUTPUT.open("w", encoding="utf-8") as stream:
        for offset in range(0, LIMIT, PAGE_SIZE):
            length = min(PAGE_SIZE, LIMIT - offset)
            payload = fetch(offset, length)
            rows = payload.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item.get("row", {})
                text = row.get("text", "").strip()
                if not text:
                    continue
                stream.write(json.dumps({
                    "id": row.get("id"),
                    "title": row.get("title", ""),
                    "text": text,
                    "source": DATASET,
                    "config": CONFIG,
                }, ensure_ascii=False) + "\n")
                written += 1
            stream.flush()
            print(f"downloaded={written} offset={offset + len(rows)}", flush=True)
            if len(rows) < length:
                break
    print(f"saved={OUTPUT} rows={written}")


if __name__ == "__main__":
    main()
