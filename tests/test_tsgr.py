import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tsgr.data import partition, positives, single_target
from tsgr.evaluate import measures, paired_interval
from tsgr.index import Codebook, ResidualCodebook, device, residual_index_path, split_clusters
from tsgr.io import artifact, write_json
from tsgr.model import Retriever
from tsgr.retrieve import reciprocal_rank_fusion
from tsgr.rqvae import write_residual_index
from tsgr.train import ranking_inputs, row_labels, validation_loss


def build_codebook(root):
    (root / "prepared").mkdir()
    (root / "index").mkdir()
    np.save(root / "prepared/item_ids.npy", [10, 20, 30, 40])
    arrays = {
        "prefixes": [[0, 0], [0, 1], [1, 0]],
        "offsets": [0, 2, 3, 4],
        "group_of": [0, 0, 1, 2],
        "orders": [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]],
        "ranks": [[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]],
    }
    for name, values in arrays.items():
        np.save(root / "index" / f"{name}.npy", values)
    write_json(root / "index/routing.json", [["手机", "保护壳"], [], []])


class SIDTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        build_codebook(self.root)

    def test_sid_round_trip_and_term_priority(self):
        for condition in ("a", "b", "c"):
            book = Codebook(self.root, condition, 42)
            for words in ((), ("手机",), ("保护壳",), ("保护壳", "手机")):
                for row, item in enumerate(book.ids):
                    first, second, rank = book.encode(row, words)
                    group = book.category_offsets[first] + second
                    self.assertEqual(book.decode(group, rank, words), item)
            self.assertEqual(book.branch(("保护壳", "手机"), 0), 1 if condition == "c" else 0)
        self.assertEqual(Codebook(self.root, "c", 42).encode(0, ("手机",)), (0, 0, 1))
        with self.assertRaises(ValueError):
            book.decode(0, 2, ())

    def test_random_order_is_independent_of_global_click_order(self):
        a = Codebook(self.root, "a", 42)
        observed = [a.encode(row, ()) for row in range(len(a.ids))]
        path = self.root / "index/orders.npy"
        orders = np.load(path)
        orders[0, :2] = orders[0, :2][::-1]
        np.save(path, orders)
        b = Codebook(self.root, "a", 42)
        self.assertEqual(observed, [b.encode(row, ()) for row in range(len(b.ids))])

    def test_forge_circular_assignment_preserves_prefixes_and_caps_collisions(self):
        item_ids = np.arange(100, 116)
        np.save(self.root / "prepared/item_ids.npy", item_ids)
        index = self.root / "index"
        np.save(index / "prefixes.npy", [[0, 0], [1, 0]])
        np.save(index / "offsets.npy", [0, 14, 16])
        np.save(index / "group_of.npy", [0] * 14 + [1] * 2)
        np.save(index / "orders.npy", [np.arange(16)] * 4)
        np.save(index / "ranks.npy", [np.r_[np.arange(14), np.arange(2)]] * 4)
        write_json(index / "routing.json", [[], []])
        book = Codebook(self.root, "d", 42)
        a = Codebook(self.root, "a", 42)
        self.assertEqual(book.sizes, (2, 1, 3))
        self.assertEqual(book.rank_counts.tolist(), [3, 2])
        np.testing.assert_array_equal(a.random_order, book.random_order)
        self.assertEqual([len(book.decode_items(0, rank, ())) for rank in range(3)], [5, 5, 4])
        for row, item in enumerate(item_ids):
            first, second, rank = book.encode(row, ("手机",))
            self.assertEqual((first, second), a.encode(row, ())[:2])
            self.assertIn(item, book.decode_items(first, rank, ()))
        with self.assertRaises(ValueError):
            book.decode_items(1, 2, ())
        with self.assertRaisesRegex(ValueError, "multiple items"):
            book.decode(0, 0, ())

    def test_multi_positive_weights_and_ranking_padding(self):
        book = Codebook(self.root, "c", 42)
        row = {"query": "手机", "session_id": 1, "clicked_item_ids": [10, 20],
               "purchased_item_ids": [20, 40]}
        self.assertEqual([target[-1] for target in row_labels(row, "weighted", book, 42)], [2/8, 3/8, 3/8])
        self.assertEqual(len(row_labels(row, "single", book, 42)), 1)

        class FakeRetriever:
            levels = [torch.arange(size, device="cuda" if torch.cuda.is_available() else "cpu")
                      for size in book.sizes]
        tokens, _, mask = ranking_inputs(FakeRetriever(), book, np.zeros((4, 512)), ["手机", "其他"],
                                         [[0], []])
        self.assertEqual(mask.tolist(), [[True], [False]])
        self.assertEqual(tokens[0, 0].tolist(), [0, 0, 1])

    def test_weighted_ablation_uses_at_most_one_weak_exposure(self):
        row = {"query": "手机", "session_id": 1, "clicked_item_ids": [10, 20],
               "purchased_item_ids": [20], "impressed_item_ids": [10, 20, 30, 40, 999]}
        weak_item = single_target(row, [30, 40], 42)
        for condition in ("b", "c"):
            book = Codebook(self.root, condition, 42)
            weighted = row_labels(row, f"{condition}_weighted", book, 42)
            exposure = row_labels(row, f"{condition}_exposure", book, 42)
            self.assertEqual([label[-1] for label in weighted], [2 / 5, 3 / 5])
            self.assertEqual([label[-1] for label in exposure], [2 / 6, 3 / 6, 1 / 6])
            self.assertEqual([label[2] for label in exposure], [
                book.encode(book.row(item), ("手机",)) for item in (10, 20, weak_item)])
            self.assertEqual(row_labels({**row, "impressed_item_ids": [10, 20, 999]},
                                        f"{condition}_exposure", book, 42), weighted)
            self.assertEqual(row_labels({**row, "clicked_item_ids": [], "purchased_item_ids": []},
                                        f"{condition}_exposure", book, 42), [])

    def test_exposure_validation_loss_uses_click_and_purchase_targets(self):
        row = {"query": "手机", "session_id": 1, "clicked_item_ids": [10],
               "purchased_item_ids": [20], "impressed_item_ids": [10, 20, 30]}
        book = Codebook(self.root, "b", 42)

        class FakeRetriever:
            def target_loss(self, texts, tasks, labels):
                return torch.tensor([float(sum(label)) for label in labels])

        cfg = {"microbatch": 2}
        weighted = validation_loss(cfg, FakeRetriever(), book, [row], "b_weighted", 42)
        exposure = validation_loss(cfg, FakeRetriever(), book, [row], "b_exposure", 42)
        self.assertEqual(weighted, exposure)
        self.assertEqual(exposure[1], 1)

    def test_degenerate_clusters_respect_capacity(self):
        rows = np.arange(11)
        groups = list(split_clusters(rows, np.ones((11, 8)), 4, 42))
        self.assertEqual(sorted(np.concatenate(groups)), rows.tolist())
        self.assertLessEqual(max(map(len, groups)), 4)

    def test_residual_sid_distinguishes_collisions_and_masks_sparse_paths(self):
        source = residual_index_path(self.root, 42)
        source.mkdir(parents=True)
        stats = write_residual_index(source, np.array([[2, 0, 1], [2, 0, 1], [0, 2, 0], [2, 2, 2]],
                                                       dtype=np.int32), 3)
        write_json(source / "stats.json", stats)
        book = ResidualCodebook(self.root, 42)
        self.assertEqual(book.encode(0, ()), (2, 0, 1, 0))
        self.assertEqual(book.encode(1, ()), (2, 0, 1, 1))
        self.assertEqual(stats["largest_collision_bucket"], 2)
        for row, item in enumerate(book.ids):
            first, second, third, suffix = book.encode(row, ())
            node = book.children[1][first, second]
            bucket = book.children[2][node, third]
            self.assertEqual(book.decode(bucket, suffix), item)

        class FakeRetriever:
            levels = [torch.arange(size, device=device()) for size in book.sizes]

            def logits(self, hidden, level):
                # The unused code 1 gets the highest score at the first level.
                return hidden.new_tensor([0.0, 10.0, -1.0][:book.sizes[level]]).expand(len(hidden), -1)

        def advance(tokens, parent):
            return torch.zeros((len(parent), 1), device=device())

        results = Retriever.search_residual(FakeRetriever(), torch.zeros((2, 1), device=device()),
                                            advance, book, (3, 9, 12, 12))
        for query in results:
            self.assertEqual(sorted(item for item, _, _ in query), book.ids.tolist())


class DataAndReportingTest(unittest.TestCase):
    def test_rrf_combines_ranks_with_stable_ties_and_respects_budget(self):
        result = reciprocal_rank_fusion(([3, 1, 5], [2, 1, 4]), 3)
        self.assertEqual([item for item, _, _ in result], [1, 2, 3])
        self.assertAlmostEqual(result[0][1], 2 / 62)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion(([1, 1], [2]), 3)

    def test_temporal_boundaries_and_positive_union(self):
        for time, official, expected in ((192005, "train", "stats"), (192006, "train", "train"),
                                         (841123, "train", "train"), (841124, "train", "validation"),
                                         (936726, "test", "test")):
            self.assertEqual(partition({"time_index": time, "split": official}), expected)
        row = {"session_id": 42, "clicked_item_ids": [1, 2, 2], "purchased_item_ids": [2, 3]}
        self.assertEqual(positives(row), {1, 2, 3})
        self.assertEqual(single_target(row, [1, 2, 3], 42), single_target(row, [3, 2, 1], 42))

    def test_recall_denominator_and_paired_interval(self):
        metrics = measures([2, 4], {1, 2, 3}, [10])
        self.assertEqual(metrics["Recall@10"], 1/3)
        self.assertEqual(metrics["HR@10"], 1)
        self.assertTrue(0 < metrics["NDCG@20"] < 1)
        self.assertEqual(paired_interval(np.zeros(4), [1, 1, 2, 3], 10, 42), [0, 0])

    def test_artifact_commit_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            with self.assertRaises(RuntimeError):
                with artifact(path, {"config": 1}):
                    raise RuntimeError("interrupted")
            self.assertFalse(path.exists())
            with artifact(path, {"config": 1}) as stage:
                (stage / "data").write_text("hello")
            with artifact(path, {"config": 1}) as stage:
                self.assertIsNone(stage)
            with self.assertRaises(ValueError):
                with artifact(path, {"config": 2}):
                    pass


if __name__ == "__main__":
    unittest.main()
