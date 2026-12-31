#!/usr/bin/env python3
"""Download a bounded, mixed training sample from public Hugging Face datasets.

The output is JSONL with a `text` field accepted by train-hierarchical and
additional source/group metadata for future expert-aware training.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator


ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100


@dataclass(frozen=True)
class Source:
    key: str
    dataset: str
    config: str
    group: str
    text_fields: tuple[str, ...] = ("text",)
    score_field: str | None = None
    min_score: int | None = None


SOURCES: dict[str, Source] = {
    "wiki-es": Source(
        key="wiki-es",
        dataset="wikimedia/wikipedia",
        config="20231101.es",
        group="spanish",
        text_fields=("title", "text"),
    ),
    "fineweb-edu": Source(
        key="fineweb-edu",
        dataset="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        group="english",
        score_field="int_score",
        min_score=4,
    ),
    "open-web-math": Source(
        key="open-web-math",
        dataset="open-web-math/open-web-math",
        config="default",
        group="math",
    ),
}


def fetch_rows(source: Source, offset: int, length: int, timeout: int = 90) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({
        "dataset": source.dataset,
        "config": source.config,
        "split": "train",
        "offset": offset,
        "length": length,
    })
    request = urllib.request.Request(
        f"{ROWS_ENDPOINT}?{query}",
        headers={"User-Agent": "Nism-training-data-downloader/1.0"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            if "error" in payload:
                raise RuntimeError(f"Hugging Face dataset server: {payload['error']}")
            return [item.get("row", {}) for item in payload.get("rows", [])]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt == 4:
                raise RuntimeError(
                    f"could not fetch {source.key} rows at offset {offset}: {error}"
                ) from error
            time.sleep(2 ** attempt)
    return []


def make_record(source: Source, row: dict[str, Any], min_chars: int, max_chars: int) -> dict[str, str] | None:
    if source.score_field is not None and source.min_score is not None:
        score = row.get(source.score_field)
        if score is None or int(score) < source.min_score:
            return None

    parts = []
    for field in source.text_fields:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    text = "\n\n".join(parts)
    if len(text) < min_chars:
        return None
    if max_chars > 0:
        text = text[:max_chars]

    return {
        "text": text,
        "source": source.key,
        "dataset": source.dataset,
        "config": source.config,
        "group": source.group,
    }


def iter_records(source: Source, limit: int, min_chars: int, max_chars: int) -> Iterator[dict[str, str]]:
    offset = 0
    written = 0
    while written < limit:
        rows = fetch_rows(source, offset, PAGE_SIZE)
        if not rows:
            break
        offset += len(rows)
        for row in rows:
            record = make_record(source, row, min_chars, max_chars)
            if record is None:
                continue
            yield record
            written += 1
            if limit and written >= limit:
                break
        print(f"source={source.key} written={written} scanned={offset}", flush=True)
        if len(rows) < PAGE_SIZE:
            break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path("data/nism_training.jsonl"),
        help="salida JSONL (predeterminado: data/nism_training.jsonl)",
    )
    parser.add_argument(
        "--source", action="append", choices=tuple(SOURCES),
        help="fuente a incluir; se puede repetir. Por defecto usa las tres.",
    )
    parser.add_argument(
        "--limit-per-source", type=int, default=3000,
        help="máximo positivo de documentos válidos por fuente (predeterminado: 3000)",
    )
    parser.add_argument("--min-chars", type=int, default=200, help="descartar textos más cortos")
    parser.add_argument(
        "--max-chars", type=int, default=12000,
        help="recortar cada texto a este máximo; 0 no recorta (predeterminado: 12000)",
    )
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--append", action="store_true", help="añadir al JSONL existente")
    output_mode.add_argument("--overwrite", action="store_true", help="reemplazar el JSONL si ya existe")
    parser.add_argument("--list-sources", action="store_true", help="mostrar las fuentes incluidas y salir")
    args = parser.parse_args()
    if args.limit_per_source <= 0 or args.min_chars < 0 or args.max_chars < 0:
        parser.error("--limit-per-source debe ser positivo; los otros límites no pueden ser negativos")
    return args


def main() -> int:
    args = parse_args()
    if args.list_sources:
        for key, source in SOURCES.items():
            print(f"{key}: {source.dataset} / {source.config} ({source.group})")
        return 0

    output: pathlib.Path = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not (args.append or args.overwrite):
        raise SystemExit(f"{output} already exists; pass --append or --overwrite")

    selected = args.source or list(SOURCES)
    counts: dict[str, int] = {}
    temporary = output.with_name(output.name + ".partial")
    target = output if args.append else temporary
    mode = "a" if args.append else "w"
    try:
        with target.open(mode, encoding="utf-8") as stream:
            for key in selected:
                count = 0
                source = SOURCES[key]
                for record in iter_records(source, args.limit_per_source, args.min_chars, args.max_chars):
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
                counts[key] = count
                stream.flush()
        if not args.append:
            os.replace(temporary, output)
    except Exception:
        if not args.append:
            temporary.unlink(missing_ok=True)
        raise

    print(f"saved={output}")
    for key, count in counts.items():
        print(f"{key}={count}")
    print(f"total={sum(counts.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
