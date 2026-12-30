"""Offline consistency tests for the project comparisons. No GPU or network required."""
import csv
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks/comparisons"


class ProjectComparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "docs/compare.csv").open() as handle:
            cls.rows = list(csv.DictReader(handle))

    def test_exports_match_trials(self):
        subprocess.run([sys.executable, BASE / "export.py", "--check"], check=True)
        self.assertEqual(Counter(row["device"] for row in self.rows),
                         {"CUDA": 17, "OpenCL": 7, "Triton/CUDA": 3, "CPU": 136})
        self.assertEqual(len({row["project"] for row in self.rows}), 10)
        self.assertTrue(any(float(row["speedup"]) < 1 for row in self.rows))
        for row in self.rows:
            self.assertGreaterEqual(int(row["samples"]), 10)
            factor = int(row["batch"]) * 1000
            if row["unit"] == "Gb/s":
                factor = int(row["batch"]) * int(row["bytes_per_item"]) * 8 / 1e6
            for name in ("opensmx", "baseline"):
                median = float(row[name + "_ms"])
                p95 = float(row[name + "_p95_ms"])
                self.assertTrue(0 < median <= p95 < math.inf)
                self.assertTrue(math.isclose(factor / median, float(row[name + "_rate"]), rel_tol=1e-6))
            self.assertTrue(math.isclose(float(row["baseline_ms"]) / float(row["opensmx_ms"]),
                                         float(row["speedup"]), rel_tol=1e-6))

    def test_gpu_subset_and_process_ranges(self):
        with (ROOT / "docs/compare-gpu.csv").open() as handle:
            gpu = list(csv.DictReader(handle))
        self.assertEqual(gpu, [r for r in self.rows if r["device"] != "CPU"])
        self.assertEqual(len({r["project"] for r in gpu}), 8)
        self.assertEqual(Counter(r["host_assist"] for r in gpu), {"off": 25, "on": 2})
        self.assertEqual(Counter(r["algorithm"] for r in gpu),
                         {"SM3": 9, "SM4-ECB": 6, "SM4-CTR32": 12})
        for row in gpu:
            self.assertEqual(row["samples"], "36")
            self.assertGreater(float(row["speedup"]), 1)
            self.assertGreater(float(row["process_ratio_min"]), 1)
            self.assertLessEqual(float(row["process_ratio_min"]), float(row["process_ratio_max"]))
        self.assertEqual({r["scope"] for r in gpu if r["baseline"] == "caixianzhang"}, {"resident_be"})
        for row in (r for r in gpu if r["algorithm"] == "SM3"):
            stem = {"GmSSL-CL": "gmssl_sm3_cl", "triton": "triton", "firefrogliu": "sm3-pair"}[row["baseline"]]
            ratios = []
            for i in (1, 2, 3):
                with (BASE / f"rtx5060ti/raw/{stem}{i}.csv").open() as handle:
                    data = [r for r in csv.DictReader(handle) if r["scope"] == row["scope"]]
                ratios.append(median(float(r["upstream_ms"]) for r in data) /
                              median(float(r["opensmx_ms"]) for r in data))
            self.assertAlmostEqual(min(ratios), float(row["process_ratio_min"]))
            self.assertAlmostEqual(max(ratios), float(row["process_ratio_max"]))

    def test_rebuilt_drivers(self):
        repeat = [r for r in self.rows if r["repeat_speedup"]]
        self.assertEqual(len(repeat), 18)
        for r in repeat:
            self.assertNotEqual(r["device"], "CPU")
            ratio = float(r["repeat_opensmx_rate"]) / float(r["repeat_baseline_rate"])
            self.assertAlmostEqual(ratio, float(r["repeat_speedup"]))
            self.assertGreater(ratio, 1)
        change = max(abs(float(r["repeat_speedup"]) / float(r["speedup"]) - 1) for r in repeat)
        self.assertEqual(f"{change:.2%}", "1.37%")

    def test_readme_examples(self):
        # Both translations must use the rates from a single pair, including the
        # independent OpenSMX timings against the two different GCM libraries.
        def fields(row):
            precision = 2 if row["unit"] == "Gb/s" else 0
            rates = [f"{float(row[name]):,.{precision}f}" for name in ("opensmx_rate", "baseline_rate")]
            return (*rates, f"{float(row['speedup']):.2f}×")

        for doc in ("README.md", "README_EN.md"):
            block = (ROOT / doc).read_text().split("## ", 1)[1].split("\n---", 1)[0]
            values = []
            for line in block.splitlines():
                if line.startswith("|") and line.endswith("× |"):
                    cells = [c.strip().split()[0].split("/")[0] for c in line.strip("|").split("|")[-3:]]
                    values.append(tuple(cells))
            self.assertEqual(len(values), 19)
            self.assertEqual(set(values), {fields(r) for r in self.rows if fields(r) in values})

    def check_invalid(self, filename, before, after):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            shutil.copytree(BASE / "rtx5060ti/raw", raw)
            sample = raw / filename
            original = sample.read_text()
            sample.write_text(original.replace(before, after, 1))
            self.assertNotEqual(original, sample.read_text())
            result = subprocess.run([sys.executable, BASE / "replay/validate.py"],
                                    cwd=tmp, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((Path(tmp) / "summary.csv").exists())

    def test_gcm_rejects_unchecked_tags(self):
        self.check_invalid("gmsm1.csv", ",262144\n", ",0\n")

    def test_gpu_checks(self):
        self.check_invalid("triton1.csv", ",33554432,1\n", ",32,1\n")
        self.check_invalid("gmssl_sm3_cl2.log", "GmSSL OpenCL SM3 PASS", "missing")
        self.check_invalid("gmssl-cl-64m-1.log", "type=GPU", "type=CPU")
        self.check_invalid("ecb-64m-3.csv", ",67108864\n", ",0\n")
        self.check_invalid("ecb-108m-1.csv", ",measured,0,1,", ",measured,0,2,")


if __name__ == "__main__":
    unittest.main()
