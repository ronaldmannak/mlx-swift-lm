import unittest

from live_report import collect, summarize


class Tokenizer:
    def token_to_id(self, text):
        return 8

    def decode(self, ids, **kwargs):
        return "".join(map(str, ids))


def sample(name="a", trial=1, ordinary_ms=10, fast_ms=5):
    job = dict(name=name, prompt=[4], limit=3, thinking=True, thinkEnd=2, eos=9)

    def run(total, draft):
        return dict(ids=[1, 2, 3], arrivals=[1, 2, 2], totalMS=total, peakBytes=200,
                    rounds=draft, proposed=draft, accepted=draft, rejected=0, tails=0)

    modes = dict(ordinary=run(ordinary_ms, 0), exact=run(8, 1), fast=run(fast_ms, 1))
    return dict(trial=trial, job=job, order=list(modes), modes=modes)


class LiveReport(unittest.TestCase):
    def test_aggregate_and_prompt_medians(self):
        samples = [sample(), sample("b", 1, 100, 100), sample("a", 2, 20, 5), sample("b", 2, 100, 50)]
        workloads, trials, summary = summarize(collect(samples, Tokenizer()))
        fast = summary["modes"]["fast"]
        self.assertAlmostEqual(fast["aggregate_speed"], (110/105 + 120/55)/2)
        self.assertEqual(fast["speed"], (3+1.5)/2)
        self.assertAlmostEqual(summary["fast_vs_exact"]["aggregate_speed"], (16/105 + 16/55)/2)
        self.assertEqual(fast["changed_runs"], 0)
        self.assertEqual(fast["per_round"], 2)
        self.assertTrue(all(r["answer_ms"] == 2 for r in workloads))
        self.assertTrue(all(r["output"] == 6 for r in trials))

    def test_accepted_eos_discards_suffix_without_bonus(self):
        s = sample()
        s["modes"]["fast"].update(ids=[1, 9], arrivals=[1, 2], rejected=1)
        data = collect([s], Tokenizer())
        row = next(r for r in data if r["mode"] == "fast")
        self.assertIsNone(row["answer_ms"])
        self.assertEqual(row["stop"], "eos")
        self.assertEqual(row["first_mismatch"], 1)
        self.assertEqual((row["ordinary_context"], row["mode_context"]), ("123", "19"))
        self.assertEqual(row["per_round"], 1)
        self.assertEqual(row["end_to_end_tps"], 400)

    def test_tail_and_initial_stop(self):
        for ids in ([9], [1, 9]):
            s = sample()
            for mode, run in s["modes"].items():
                run.update(ids=ids, arrivals=[1, 2][:len(ids)], rounds=0, proposed=0,
                           accepted=0, tails=len(ids)-1 if mode != "ordinary" else 0)
            _, _, summary = summarize(collect([s], Tokenizer()))
            self.assertIsNone(summary["modes"]["exact"]["per_round"])

    def test_bad_traces(self):
        for changes in (dict(ids=[1, 4, 3]), dict(ids=[1, 9, 3]), dict(arrivals=[1, 4, 2]),
                        dict(arrivals=[1, 2]), dict(accepted=2), dict(rejected=1)):
            s = sample()
            s["modes"]["exact"].update(changes)
            with self.assertRaises(ValueError):
                collect([s], Tokenizer())

    def test_incomplete_or_changed_inputs(self):
        changed = sample("a", 2)
        changed["job"]["prompt"] = [7]
        for batch in ([], [sample(), sample()], [sample(), changed], [sample(), sample("b", 2)]):
            with self.assertRaises(ValueError):
                collect(batch, Tokenizer())


if __name__ == "__main__":
    unittest.main()
