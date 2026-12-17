"""Поиск страниц на одной CUDA-карте. Без --submit выполняется только локальная проверка."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from challenge import read_jsonl, write_jsonl
from evaluate import evaluate

# Порядок метрик в таблице Kaggle. Для сетки доступны шесть знаков.
REFERENCE = {"colpali": (0.863333, 0.765816, 0.752917, 0.8),
             "hybrid": (0.863333, 0.766187, 0.754167, 0.8)}


def check_test(path, submit):
    cmd = [sys.executable, "submit.py", str(path)]
    subprocess.run([*cmd, "--check"], check=True)
    if submit:
        subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=["index", "search", "run"])
    parser.add_argument("--method", choices=REFERENCE, default="colpali")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if (args.action == "index") != (args.split is None):
        parser.error("--split требуется только для search и run")
    if args.submit and args.split != "test":
        parser.error("--submit разрешён только с --split test")
    if args.rebuild and args.action == "search":
        parser.error("--rebuild требует index или run")

    import torch
    from index import corpus, ensure_index
    from retrieval import METHODS
    from search import search

    if not torch.cuda.is_available():
        parser.error("Для ColPali FP16 требуется CUDA. Проверьте GPU и сборку torch.")
    torch.manual_seed(42)
    docs, digest = corpus()
    paths, stats = {}, {}
    for name in METHODS[args.method]:
        try:
            paths[name], stats[name] = ensure_index(
                name, docs, digest, args.action != "search", args.rebuild)
        except ValueError as error:
            parser.error(str(error))
    report = dict(method=args.method, gpu=torch.cuda.get_device_name(0),
                  pages=sum(map(len, docs.values())), documents=len(docs),
                  index_mib=sum(s["mib"] for s in stats.values()),
                  index_seconds=sum(s["seconds"] for s in stats.values()),
                  peak_mib=max(s["peak_mib"] for s in stats.values()))
    if args.split:
        questions = list(read_jsonl(f"data/{args.split}.jsonl"))
        catalog = {d: {p["page_id"] for p in pages} for d, pages in docs.items()}
        predictions, timing = search(paths, questions, catalog)
        report["search"] = timing
        report["peak_mib"] = max(report["peak_mib"], timing["peak_mib"])
        report["evaluation"] = evaluate(questions, predictions, catalog)
        output = Path(f"runs/{args.split}.jsonl")
        write_jsonl(output, predictions)
        if args.split == "dev":
            overall = report["evaluation"]["overall"]
            keys = ["recall@5", "ndcg@5", "mrr@5", "all_evidence@5"]
            report["matches_kaggle"] = all(
                round(overall[k], 6) == ref for k, ref in zip(keys, REFERENCE[args.method])
            )
    summary = json.dumps(report, indent=2)
    Path(f"runs/{args.method}-{args.split or 'index'}.json").write_text(summary)
    print(summary, flush=True)
    if args.split == "test":
        check_test(output, args.submit)
    if report.get("matches_kaggle") is False:
        parser.error("Средние метрики dev отличаются от Kaggle. См. сохранённый отчёт.")


if __name__ == "__main__":
    main()
