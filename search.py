"""Поиск по документу, последовательно по одному энкодеру."""

import gc
import math
from time import perf_counter

import numpy as np
import torch

from retrieval import ENGINES, fuse, order


def search(paths, questions, catalog):
    ids = {d: np.array(sorted(numbers)) for d, numbers in catalog.items()}
    elapsed = np.zeros(len(questions))
    scores = [{} for _ in questions]
    peak = 0
    for name, path in paths.items():
        index = torch.load(path, map_location="cpu", weights_only=True)
        engine = ENGINES[name]()
        gpu = name != "bm25"
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        for j, q in enumerate(questions):
            start = perf_counter()
            doc = q["doc_id"]
            values = engine.score(index[doc], q["question"])
            if gpu:
                torch.cuda.synchronize()
            elapsed[j] += perf_counter() - start
            if values.shape != ids[doc].shape or not np.isfinite(values).all():
                raise ValueError(f"Некорректные оценки {name} для {doc}")
            scores[j][name] = values
        if gpu:
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
        del engine, index
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()

    predictions = []
    for j, q in enumerate(questions):
        start = perf_counter()
        pages = ids[q["doc_id"]]
        values = fuse(pages, scores[j]) if len(paths) > 1 else scores[j]["colpali"]
        best = pages[order(pages, values)[:5]].tolist()
        predictions.append({"question_id": q["question_id"], "page_ids": best})
        elapsed[j] += perf_counter() - start
    return predictions, dict(questions=len(questions), seconds=float(elapsed.sum()),
                             p95_ms=float(sorted(elapsed)[math.ceil(.95*len(elapsed))-1]*1000),
                             peak_mib=peak)
