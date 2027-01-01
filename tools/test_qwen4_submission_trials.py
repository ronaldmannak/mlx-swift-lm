"""CPU-only tests for the paired Qwen4ExpertBench runner."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import qwen4_submission_trials as trials


def fixture(phase, i):
    ids = [i] * 16
    verify = phase == "verify"
    return dict(requestIndex=i, tokenIDs=ids, times=[x / 100 for x in range(16)],
                tokenSHA256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                output=16, input=64, step=512, ngram="file", mode="adaptive" if phase == "routes" else "resident",
                decodeSeconds=.15, decodeTPS=100, requestSeconds=.25, ttft=.1, peakMLXBytes=1000,
                depth=2 if verify else 0, fixedDraft=verify, chat="fixed" if verify else "off",
                stoppedEarly=False, rounds=[[x, 2, 1] for x in range(0, 16, 2)] if verify else [],
                proposed=16 if verify else 0, accepted=8 if verify else 0, readBytes=0,
                lookup="cpu", startStats=dict(requests=80*i, hits=50*i, decodeHostReadbacks=10*i),
                expertCache=dict(slotsPerLayer=128, requests=80*(i+1), hits=50*(i+1),
                                 decodeHostReadbacks=10*(i+1), trims=0))


class TrialTests(unittest.TestCase):
    def test_order(self):
        self.assertEqual(list(trials.plan("routes", 2)), [
            (0, "int32"), (0, "native"), (1, "native"), (1, "int32")])

    def test_reject_bad_records(self):
        for phase, field, value in [("verify", "accepted", 1), ("verify", "fixedDraft", False),
                                    ("solo", "times", [0]), ("solo", "tokenIDs", [2]*16),
                                    ("solo", "decodeTPS", float("inf")), ("routes", "lookup", "paired")]:
            pair = [fixture(phase, i) for i in range(2)]
            pair[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                trials.check(pair, phase, 16)
        for key, value in [("slotsPerLayer", 64), ("trims", 1), ("decodeHostReadbacks", 10)]:
            pair = [fixture("routes", i) for i in range(2)]
            pair[1]["expertCache"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                trials.check(pair, "routes", 16)

    def exercise(self, phase, fault=""):
        # Use a fixture executable to test real argv, environment and marker validation.
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(
            trials.platform, "system", return_value="Test"
        ):
            root = Path(tmp)
            config = root / "config.json"
            config.write_text("{}")
            prompt = root / "prompt.json"
            prompt.write_text(json.dumps([1]*64))
            bench = root / "fake"
            bench.write_text("""#!/usr/bin/env python3
import json, os, sys
assert sys.argv[3:5] == ['512', '16']
assert os.environ['QWEN4_BENCH_REPEATS'] == '2'
route = os.environ.get('MLX_LM_BENCH_ROUTE_IDS')
limits = os.environ.get('MLX_LM_BENCH_BUFFERS')
assert bool(route) != bool(limits)
if route:
    assert sys.argv[2] == 'adaptive'
    assert os.environ['QWEN4_BENCH_EXPERT_CACHE_MIB'] == '8640'
    marker = 'MLX_LM_BENCH_ROUTE_IDS applied ' + route + ' on uint32'
else:
    assert sys.argv[2] == 'resident'
    assert limits.startswith('verify:') == ('QWEN4_BENCH_MTP_HEAD' in os.environ)
    marker = 'MLX_LM_BENCH_BUFFERS applied ' + limits
if os.environ['FAULT'] != 'missing':
    print(marker, file=sys.stderr)
data = json.loads(os.environ['FIXTURE'])
if route == 'native' and os.environ['FAULT'] == 'drift':
    data[1]['expertCache']['hits'] += 1
print(json.dumps(data))
""")
            bench.chmod(0o700)
            args = argparse.Namespace(run=True, phase=phase, rounds=1, tokens=16, bench=bench,
                                      model=root, prompt=prompt, out=root / "out",
                                      head=root if phase == "verify" else None)
            records = json.dumps([fixture(phase, i) for i in range(2)])
            with patch.dict("os.environ", {"FAULT": fault, "FIXTURE": records, "PATH": os.environ["PATH"]}, clear=True):
                summary = args.out / "summary.json"
                if fault:
                    with self.assertRaisesRegex(ValueError, "activation|mismatch"):
                        trials.run(args)
                    self.assertFalse(summary.exists())
                else:
                    trials.run(args)
                    self.assertEqual(set(json.loads(summary.read_text())), set(trials.arms(phase)))
                    self.assertNotIn("tokenIDs", (args.out / "samples.jsonl").read_text())

    def test_serial_experiments(self):
        for phase in ("routes", "verify", "solo"):
            with self.subTest(phase=phase):
                self.exercise(phase)

    def test_fail_closed(self):
        self.exercise("routes", "missing")
        self.exercise("routes", "drift")


if __name__ == "__main__":
    unittest.main()
