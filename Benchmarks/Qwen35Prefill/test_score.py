import unittest
import score


def fixture(resumable):
    bounds = list(range(512, 8192, 512)) + [8191, 8192] if resumable else []
    budgets = [192, 352, 352, 352, 160]
    rows = []
    windows = []
    now = 0
    memory = dict(physical=2, peakPhysical=3, active=1, peakActive=2, cached=0)

    def step():
        nonlocal now
        now += 1
        for row in rows:
            if len(row["tokenMS"]) < budgets[row["id"]]:
                row["tokenMS"].append(now)

    def join(i):
        nonlocal now
        start = now + 0.5
        if resumable:
            for _ in bounds:
                step()
        else:
            now += 17
        rows.append(
            dict(
                id=i,
                submitMS=start,
                progress=bounds,
                tokenMS=[],
                inputHash=f"{i:064x}",
                outputHash="a" * 64,
            )
        )
        for _ in range(8):
            step()

    def window(ids):
        start = now
        for _ in range(64):
            step()
        windows.append(dict(ids=ids, startMS=start, endMS=now, memory=memory))

    for i in range(4):
        join(i)
    window([0, 1, 2, 3])
    while len(rows[0]["tokenMS"]) < 192:
        step()
    join(4)
    window([1, 2, 3, 4])
    while any(len(r["tokenMS"]) < budgets[r["id"]] for r in rows):
        step()
    return dict(
        model=score.READERS["q4"],
        context=8192,
        step=512,
        limitBytes=8 * score.GIB,
        interleaved=resumable,
        rows=rows,
        windows=windows,
        wallMS=now,
        warm=memory,
        done=memory,
    )


class ScoringTests(unittest.TestCase):
    def test_order_reverses(self):
        stages = list(score.stages())
        self.assertEqual(len(set(stages)), 24)
        for i in range(0, 12, 2):
            first = [x[:-2] for x in stages[i : i + 2]]
            second = [x[:-2] for x in stages[12 + i : 14 + i]]
            self.assertEqual(first, second[::-1])

    def test_admission_and_refill(self):
        for flag, mode, gap, count in [
            (False, "ordinary", 18, 0),
            (True, "resumable", 1, 17),
        ]:
            report, events = score.validate(fixture(flag), f"q4-8192-{mode}-1")
            self.assertEqual(len(events), 9)
            self.assertEqual(
                [e["peer"] for e in events if e["arriving"] == 4], [1, 2, 3]
            )
            self.assertTrue(all(e["tokens_before_join"] == count for e in events))
            self.assertEqual(report["refill_gap_ms"], gap)
            self.assertEqual(report["max_gap_ms"], gap)
            self.assertEqual(report["decode_tps"], 4000)
            self.assertEqual(report["refill_ttft_ms"], 17.5)

    def test_bad_clock_or_progress(self):
        for key in ["tokenMS", "progress"]:
            trace = fixture(True)
            trace["rows"][2][key][1] = 0
            with self.assertRaises(ValueError):
                score.validate(trace, "q4-8192-resumable-1")

    def test_missing_peer(self):
        trace = fixture(False)
        trace["rows"][1]["tokenMS"][8] += 0.2
        with self.assertRaisesRegex(ValueError, "Peer missing"):
            score.validate(trace, "q4-8192-ordinary-1")
