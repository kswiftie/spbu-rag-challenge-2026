"""Представления и оценки страниц в порядке возрастания page_id."""

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from baseline import Encoder, PREFIX, REVISION

COL_REV = "b5c6dd62125326e6f0b540c1f7b36e901cdc0a11"
VERSIONS = {"bm25": "1", "chunks": REVISION + "-256-64-fp16", "colpali": COL_REV + "-rgb-fp16"}
# Порядок сложения и арифметика весов совпадают с сеткой Kaggle.
WEIGHTS = {"bm25": 0.25 * 0.8, "chunks": 0.25 * (1 - 0.8), "colpali": 0.75}
METHODS = {"colpali": ("colpali",), "hybrid": tuple(WEIGHTS)}


def tokens(text):
    return re.findall(r"[a-z]+|[0-9]+", text.lower())


class BM25:
    def build(self, pages):
        rows = [Counter(tokens(p["ocr_text"])) for p in pages]
        df = Counter(t for row in rows for t in row)
        avg = sum(map(Counter.total, rows)) / len(rows) or 1
        weights = []
        for row in rows:
            norm = 1.5 * (0.25 + 0.75 * row.total() / avg)
            weights.append({
                t: math.log((len(rows) + 1) / (df[t] + 0.5)) * 2.5 * f / (f + norm)
                for t, f in row.items()
            })
        return weights

    def score(self, rows, text):
        terms = tokens(text)
        return np.array([sum(row.get(t, 0.) for t in terms) for row in rows], dtype=float)


class Chunks:
    def __init__(self):
        self.encoder = Encoder()
        self.encoder.model.half()

    def chunks(self, text):
        seq = self.encoder.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        return [seq[:256]] + [seq[end-64:end+192] for end in range(256, len(seq), 192)]

    @torch.inference_mode()
    def embed(self, batch):
        tok = self.encoder.tokenizer
        inputs = tok.pad([{"input_ids": tok.build_inputs_with_special_tokens(x)} for x in batch],
                         padding=True, return_tensors="pt").to("cuda:0")
        cls = self.encoder.model(**inputs).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=1).cpu().numpy()

    def build(self, pages):
        groups = [self.chunks(p["ocr_text"]) for p in pages]
        flat = [x for group in groups for x in group]
        vectors = np.vstack([self.embed(flat[j:j+4]) for j in range(0, len(flat), 4)])
        starts = np.cumsum([0] + [len(g) for g in groups[:-1]])
        return torch.from_numpy(vectors), torch.from_numpy(starts)

    def score(self, index, text):
        vectors, starts = index
        query = self.encoder.encode([PREFIX + text])[0]
        return np.maximum.reduceat(vectors.numpy() @ query, starts.numpy())


@torch.inference_mode()
def maxsim(query, pages_cpu):
    return torch.stack([(query @ page.to(query.device).T).amax(dim=1).float().sum()
                        for page in pages_cpu]).cpu().numpy()


class Visual:
    def __init__(self):
        from colpali_engine.models import ColPali, ColPaliProcessor
        from huggingface_hub import snapshot_download

        adapter = snapshot_download("vidore/colpali-v1.3", revision=COL_REV)
        self.processor = ColPaliProcessor.from_pretrained(adapter)
        self.model = ColPali.from_pretrained(
            adapter, torch_dtype=torch.float16, device_map={"": 0}, attn_implementation="eager"
        ).eval()

    @torch.inference_mode()
    def build(self, pages):
        vectors = []
        for p in pages:
            with Image.open(Path("data") / p["image"]) as im:
                inputs = self.processor.process_images([im.convert("RGB")]).to("cuda:0")
            inputs["pixel_values"] = inputs["pixel_values"].half()
            vectors.append(self.model(**inputs)[0].half().cpu())
        return torch.stack(vectors)

    @torch.inference_mode()
    def score(self, pages, text):
        inputs = self.processor.process_queries([text]).to("cuda:0")
        return maxsim(self.model(**inputs)[0].half(), pages)


ENGINES = {"bm25": BM25, "chunks": Chunks, "colpali": Visual}


def order(ids, values):
    return np.lexsort((ids, -values))


def fuse(ids, scores):
    result = np.zeros(len(ids))
    ranks = np.arange(1, len(ids) + 1)
    for name, weight in WEIGHTS.items():
        result[order(ids, scores[name])] += weight / (5 + ranks)
    return result
