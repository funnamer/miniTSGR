import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .fusion import build_history, fused_order, rank_components


class FusionTest(unittest.TestCase):
    def test_history_has_a_hard_time_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory)
            row = {"query": " ＵＳＢ ", "time_index": 123, "clicked_item_ids": [1, 2, 2],
                   "purchased_item_ids": [2]}
            pq.write_table(pa.Table.from_pylist([row]), prepared / "stats.parquet")
            next_row = {**row, "query": "usb", "time_index": 841123,
                        "clicked_item_ids": [3], "purchased_item_ids": [1]}
            pq.write_table(pa.Table.from_pylist([next_row]), prepared / "train.parquet")
            self.assertEqual(build_history(prepared), {"usb": [1, 2, 3]})
            pq.write_table(pa.Table.from_pylist([{**row, "time_index": 841124}]), prepared / "train.parquet")
            with self.assertRaisesRegex(ValueError, "after the training cutoff"):
                build_history(prepared)

    def test_fusion_uses_only_enabled_sources_and_caps_output(self):
        ids, components = rank_components(([5, 2, 3], [4, 3], [2, 6]))
        order, _ = fused_order(components, (1, 0, 0), 3)
        self.assertEqual(ids[order].tolist(), [5, 2, 3])
        order, _ = fused_order(components, (1, 1, 0), 2)
        self.assertEqual(ids[order].tolist(), [3, 4])

    def test_item_id_breaks_score_ties(self):
        ids, components = rank_components(([9], [3], []))
        order, _ = fused_order(components, (1, 1, 0), 2)
        self.assertEqual(ids[order].tolist(), [3, 9])
