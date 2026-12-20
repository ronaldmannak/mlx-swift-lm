import tempfile
import unittest
from pathlib import Path

from replay import LRU, analyze, measure_reads, split


def step(ids):
    return [{"layer": n, "ids": [i]} for n, i in zip([0, 1, 1, 2], ids)]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.trace = {
            "layers": 3, "visits": [0, 1, 1, 2], "experts": 2, "topK": 1, "input": 1, "output": 3,
            "routes": step([0] * 4) + step([0] * 4) + step([0, 0, 1, 0]) + step([1] * 4),
        }

    def test_physical_identity_and_prefill_bypass(self):
        result = analyze(self.trace, [2, 4, 2], [8])
        self.assertEqual(result["prefillBytes"], 12)
        self.assertEqual(result["prefillOuterBytes"], 4)
        self.assertEqual(result["coreBytes"], 8)
        self.assertEqual(result["adjacentPassOverlap"], 0.5)
        self.assertEqual(result["decodeSteps"], 2)
        self.assertEqual(result["bytesPerToken"], 12)
        policies = {row["policy"]: row["missBytesPerToken"] for row in result["policies"]}
        self.assertEqual(policies, {"lru": 7, "weighted": 8, "residentCore": 4})

    def test_measured_bytes_follow_the_same_evictions(self):
        with tempfile.TemporaryDirectory() as root:
            shard = Path(root) / "test"
            shard.write_bytes(bytes(16))
            spans = [[(shard, 0, 2)], [(shard, 4, 4)], [(shard, 12, 2)]]
            measured = measure_reads(self.trace, spans, [2, 4, 2], 8)
            self.assertEqual(measured["prefillBytes"], 12)
            self.assertEqual(measured["decodeBytes"], 14)
            shard.write_bytes(bytes(15))
            self.trace["routes"][3]["ids"] = [1]
            with self.assertRaises(IOError):
                measure_reads(self.trace, spans, [2, 4, 2], 8)

    def test_incomplete_or_reordered_trace(self):
        with self.assertRaises(ValueError):
            split(dict(self.trace, routes=self.trace["routes"][:-1]))
        self.trace["routes"][0]["layer"] = 1
        with self.assertRaises(ValueError):
            split(self.trace)

    def test_byte_eviction(self):
        cache = LRU(5)
        self.assertEqual([cache.read(key, size) for key, size in [
            (0, 2), (1, 3), (0, 2), (2, 2), (1, 3), (3, 8), (1, 3)
        ]], [2, 3, 0, 2, 3, 8, 0])
        self.assertLessEqual(cache.used, 5)


if __name__ == "__main__":
    unittest.main()
