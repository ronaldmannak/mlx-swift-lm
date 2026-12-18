import unittest

from replay import replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.trace = {
            "mode": "trace", "layers": 2, "topK": 2, "experts": 4, "input": 3, "output": 3,
            "routes": [
                {"layer": i % 2, "ids": ids}
                for i, ids in enumerate([
                    [0, 1, 1, 2], [1, 2, 2, 1], [2, 0], [1, 0],
                    [2, 0], [1, 0], [3, 2], [2, 0],
                ])
            ],
        }

    def test_prefill_bypasses_cache_and_decode_counts_hits_before_eviction(self):
        result = replay(self.trace, [0, 1, 2])
        self.assertEqual(result["prefill"], [
            {"tokens": 2, "uniqueLayerExperts": 5},
            {"tokens": 1, "uniqueLayerExperts": 4},
        ])
        self.assertEqual(result["lookups"], 8)
        self.assertEqual(result["hitsBySlotsPerLayer"], {0: 0, 1: 1, 2: 2})

    def test_incomplete_and_invalid(self):
        self.trace["routes"][0]["ids"][0] = 4
        with self.assertRaises(ValueError):
            replay(self.trace, [1])
        self.trace["routes"][0]["ids"][0] = 0
        del self.trace["routes"][-2:]
        with self.assertRaises(ValueError):
            replay(self.trace, [1])
        self.trace["routes"].pop()
        with self.assertRaises(ValueError):
            replay(self.trace, [1])


if __name__ == "__main__":
    unittest.main()
