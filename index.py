"""Полный корпус, отдельный кеш и замеры для каждого метода."""

import gc
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch

from challenge import read_jsonl
from retrieval import ENGINES, VERSIONS

ROOT = Path("runs/indexes")


def corpus():
    source = Path("data/pages.jsonl")
    digest = hashlib.sha256(source.read_bytes())
    docs = defaultdict(list)
    for page in read_jsonl(source):
        docs[page["doc_id"]].append(page)
        digest.update(hashlib.sha256((Path("data") / page["image"]).read_bytes()).digest())
    for pages in docs.values():
        pages.sort(key=lambda p: p["page_id"])
        if len({p["page_id"] for p in pages}) != len(pages):
            raise ValueError("Повтор page_id в документе")
    return dict(sorted(docs.items())), digest.hexdigest()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_index(name, docs, digest, build, rebuild=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{name}.pt"
    meta = path.with_suffix(".json")
    signature = [digest, VERSIONS[name]]
    if not rebuild and path.is_file() and meta.is_file():
        try:
            info = json.loads(meta.read_text())
        except (ValueError, OSError):
            info = {}
        if (isinstance(info, dict) and info.get("signature") == signature
                and info.get("sha256") == checksum(path)):
            print("Кеш", path)
            return path, info
    if not build:
        raise ValueError(f"Нет подходящего индекса {name}. Выполните run или index.")

    engine = ENGINES[name]()
    gpu = name != "bm25"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    index = {}
    for doc, pages in docs.items():
        index[doc] = engine.build(pages)
        print(name, doc, len(pages), flush=True)
    tmp = path.with_suffix(".tmp")
    torch.save(index, tmp)
    tmp.replace(path)
    if gpu:
        torch.cuda.synchronize()
    info = dict(signature=signature, seconds=perf_counter() - start,
                pages=sum(map(len, docs.values())), mib=path.stat().st_size / 2**20,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else 0,
                hardware=torch.cuda.get_device_name(0) if gpu else "CPU",
                sha256=checksum(path))
    meta.write_text(json.dumps(info, indent=2))
    del engine, index
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    print(name, info)
    return path, info
