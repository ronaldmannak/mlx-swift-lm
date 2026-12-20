"""Check a Qwen4PrefixBench cached grid, including actual split-scorer dispatch."""

import argparse
import json
import math
import statistics
from pathlib import Path


def check_grid(directory, reference):
    for prefix in (32768, 131072, 524288, 1000000):
        path = directory / f"{prefix}.log"
        records = iter(read_log(path))
        for suffix in (512, 1024, 2048, 4096, 8192):
            case = f"{path.name} + {suffix}"
            # The iterator keeps a separate final row for multi-step suffixes.
            ends = [512] if suffix == 512 else list(range(512, suffix, 512)) + [suffix - 1, suffix]
            expected = []
            start = 0
            for end in ends:
                if end - start >= 32:
                    expected.extend([(prefix // 4, end // 4, end - start)] * 10)
                start = end

            def take(dispatches):
                event = next(records, None)
                if event is None:
                    raise ValueError(f"{case} missing record")
                row, markers = event
                if (row["prefix"], row["suffix"]) != (prefix, suffix) or markers != dispatches:
                    raise ValueError(f"{case} wrong prompt lengths or scorer dispatches")
                return row

            check = take(expected)
            if check["full_prefill_logits"] != suffix * 248320:
                raise ValueError(f"{case} incomplete prefill comparison")
            ref = reference.get((prefix, suffix))
            if reference and (not ref or check["suffix_sha256"] != ref["suffix_sha256"]):
                raise ValueError(f"{case} different input from saved run")

            times = {False: [], True: []}
            for pair in range(-1 if suffix == 512 else 0, 2):
                for enabled in ((True, False) if pair == 1 else (False, True)):
                    row = take(expected if enabled else [])
                    if (row["round"] != pair or row["nax"] is not enabled
                            or row["progress"] != ends or len(row["ids"]) != 48
                            or any(type(t) is not int or not 0 <= t < 248320 for t in row["ids"])
                            or row["logit_dtype"] != "bfloat16" or row["logit_rows"] != 49
                            or row["vocabulary"] != 248320 or len(bytes.fromhex(row["logits_sha256"])) != 32):
                        raise ValueError(f"{case} incomplete trial")
                    if not (0 < row["prefill_s"] <= row["first_s"] < row["elapsed_s"] < math.inf
                            and row["peak_bytes"] > 0):
                        raise ValueError(f"{case} invalid time or memory measurement")
                    if ref is None:
                        ref = row
                    if (not row["identical_ids"] or not row["identical_logits"]
                            or row["ids"] != ref["ids"] or row["logits_sha256"] != ref["logits_sha256"]):
                        raise ValueError(f"{case} token or logit drift")
                    if pair >= 0:
                        times[enabled].append(row["prefill_s"])
            a, b = (statistics.median(times[mode]) for mode in (False, True))
            print(f"{case}  {a:.4f} → {b:.4f} s  {a / b:.2f}×")
        if next(records, None) is not None:
            raise ValueError(f"{path} unexpected extra trial")


def read_log(path):
    markers = []
    for line in path.read_text().splitlines():
        if line.startswith("QWEN4_CACHE_NAX "):
            markers.append(tuple(map(int, line.split()[1:])))
        elif line.startswith("{"):
            yield json.loads(line), markers
            markers = []
    if markers:
        raise ValueError(f"{path} unfinished run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with one <prefix>.log per context")
    parser.add_argument("--compare", type=Path, help="also match the published results JSON")
    args = parser.parse_args()
    reference = {}
    if args.compare:
        saved = json.loads(args.compare.read_text())["reported"]
        reference = {(row["prefix"], row["suffix"]): row for row in saved}
        if len(reference) != 20:
            parser.error("expected 20 reference cases")
    check_grid(args.directory, reference)
