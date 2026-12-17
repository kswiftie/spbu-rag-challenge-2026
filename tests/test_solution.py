import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import index
from retrieval import Chunks, fuse, maxsim, order
from solution import check_test, main


class SolutionTest(unittest.TestCase):
    def test_maxsim(self):
        pages = [torch.eye(2), torch.ones(1, 2)*0.5]
        np.testing.assert_allclose(maxsim(torch.eye(2), pages), [2, 1])

    def test_chunks(self):
        model = Chunks.__new__(Chunks)
        model.encoder = Mock()
        for n, lengths in [(0, [0]), (256, [256]), (449, [256, 256, 65])]:
            model.encoder.tokenizer.return_value = {"input_ids": list(range(n))}
            chunks = model.chunks("text")
            self.assertEqual(list(map(len, chunks)), lengths)
            for a, b in zip(chunks, chunks[1:]):
                self.assertEqual(a[-64:], b[:64])

    def test_full_ranks_and_ties(self):
        ids = np.arange(7)
        scores = fuse(ids, {"bm25": ids, "chunks": -ids, "colpali": np.zeros(7)})
        np.testing.assert_allclose(scores, 0.2/(12-ids) + 0.8/(6+ids))
        self.assertEqual(order(ids, scores)[0], 0)

    def test_cache(self):
        docs = {"d": [{"ocr_text": "abc"}]}
        with tempfile.TemporaryDirectory() as folder, patch.object(index, "ROOT", Path(folder)):
            path, info = index.ensure_index("bm25", docs, "a", True)
            self.assertEqual(index.ensure_index("bm25", docs, "a", False)[1], info)
            with self.assertRaises(ValueError):
                index.ensure_index("bm25", docs, "b", False)
            path.write_bytes(b"broken")
            index.ensure_index("bm25", docs, "a", True)
            self.assertIn("d", torch.load(path, weights_only=True))

    @patch("solution.subprocess.run")
    def test_submission_gate(self, run):
        check_test("x", False)
        run.assert_called_once_with([sys.executable, "submit.py", "x", "--check"], check=True)
        run.reset_mock()
        run.side_effect = subprocess.CalledProcessError(2, "check")
        with self.assertRaises(subprocess.CalledProcessError):
            check_test("x", True)
        self.assertEqual(run.call_count, 1)

    @patch("solution.subprocess.run")
    def test_run_and_search(self, run):
        class Toy:
            def build(self, pages):
                return torch.arange(len(pages))

            def score(self, rows, text):
                return rows.numpy()

        docs = {"d": [{"page_id": i} for i in range(7)]}
        questions = [{"doc_id": "d", "question": "q", "question_id": "1"}]
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(index, "ROOT", Path(folder)),
              patch.dict(index.ENGINES, chunks=Toy, colpali=Toy, bm25=Toy),
              patch("index.corpus", return_value=(docs, "a")),
              patch("solution.read_jsonl", return_value=questions),
              patch("solution.write_jsonl") as write,
              patch("solution.Path", side_effect=lambda p: Path(folder)/Path(p).name),
              patch("torch.cuda", Mock(get_device_name=Mock(return_value="mock"),
                                       max_memory_allocated=Mock(return_value=0))),
              patch("torch.manual_seed")):
            for action, method in [("run", "hybrid"), ("search", "colpali")]:
                with patch.object(sys, "argv", ["solution.py", action, "--method", method,
                                                "--split", "test"]):
                    main()
                self.assertEqual(write.call_args.args[1][0]["page_ids"], [6, 5, 4, 3, 2])
                self.assertEqual(run.call_args.args[0][-1], "--check")
            self.assertEqual(run.call_count, 2)
