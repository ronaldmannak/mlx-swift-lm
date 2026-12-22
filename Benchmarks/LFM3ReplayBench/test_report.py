import unittest

from report import check_audit, evaluate, first_answer, summarize


def block(index, guesses, verified, accepted, emitted):
    return dict(anchor=index, proposed=guesses, verified=verified, accepted=accepted,
                emitted=emitted, draftMS=1 if guesses else 0, verifyMS=2)


class Scoring(unittest.TestCase):
    def test_rejection_and_bonus(self):
        first = block(0, [0, 0, 0], [2, 0, 0, 0], 0, 1)
        second = block(1, [3, 4, 5], [3, 4, 5, 6], 3, 4)
        r = evaluate([1, 2, 3, 4, 5, 6], 6, 3, [first, second])
        self.assertEqual(r["histogram"], {0: 1, 3: 1})
        self.assertEqual((r["emitted"], r["attempted"], r["mismatches"]), (5, 6, []))

    def test_early_stop(self):
        r = evaluate([1, 2, 3], 99, 3, [block(0, [2, 3, 4], [2, 3, 4, 5], 2, 2)])
        self.assertEqual((r["attempted"], r["accepted"], r["emitted"]), (3, 2, 2))

    def test_partial_and_tail(self):
        partial = block(0, [2, 3, 0], [2, 3, 5, 8], 2, 3)
        tail = block(3, [], [5], 0, 1)
        r = evaluate([1, 2, 3, 4, 5], 5, 15, [partial, tail])
        self.assertEqual((r["rounds"], r["emitted"], r["tails"]), (1, 3, 1))
        self.assertEqual(r["mismatches"], [3])

    def test_one_token(self):
        self.assertEqual(evaluate([1], 1, 7, [])["emitted"], 0)

    def test_bad_advance(self):
        with self.assertRaises(ValueError):
            evaluate([1, 2, 3], 3, 1, [block(0, [2], [2, 3], 0, 1)])

    def test_thinking(self):
        job = dict(thinking=True, thinkEnd=2, eos=4)
        class Tokenizer:
            def token_to_id(self, text):
                return 6

            def decode(self, ids, **kwargs):
                return "answer" if 5 in ids else " "
        self.assertIsNone(first_answer(job, [1, 1, 4], Tokenizer()))
        self.assertEqual(first_answer(job, [1, 2, 3, 5, 4], Tokenizer()), 3)

        job["thinking"] = False
        self.assertIsNone(first_answer(job, [6, 5, 4], Tokenizer()))
        self.assertEqual(first_answer(job, [6, 5, 2, 5, 4], Tokenizer()), 3)

    def test_full_vector_parity(self):
        good = dict(mode="grouped", layerMax=[0]*24, hiddenMax=0, logitsMax=0, changedIDs=0,
                    name="code", offset=144, width=7)
        check_audit([good])
        check_audit([good, dict(good, mode="native", logitsMax=0.25, changedIDs=1)])
        for mismatch in [dict(hiddenMax=0.125), dict(logitsMax=0.125),
                         dict(layerMax=[0]*23+[0.125]), dict(changedIDs=1)]:
            with self.assertRaisesRegex(ValueError, "Drift"):
                check_audit([dict(good, **mismatch)])

    def test_separate_verifiers(self):
        with self.assertRaisesRegex(ValueError, "separate report"):
            list(summarize([{}, {"verification": "grouped"}]))

    def test_equal_weight_by_prompt(self):
        data = [dict(bits=16, width=3, name=name, trial=t, speed=speed, last_speed=speed, ordinary_ms=speed, projected_ms=1, budget_ms=1,
                     delta_ms=1, rounds=1, emitted=1, accepted=0, attempted=1,
                     draft_ms=1, verify_ms=1, break_even=1, mismatches=[],
                     serial_mismatches=[], replay_peak=1, draft_bytes=1)
                for name, speeds in [("a", [1, 2, 2]), ("b", [2, 4, 5])]
                for t, speed in enumerate(speeds)]
        result, = summarize(data)
        self.assertEqual(result["speed"], 3)
        with self.assertRaises(ValueError):
            list(summarize(data[:-1]))


if __name__ == "__main__":
    unittest.main()
