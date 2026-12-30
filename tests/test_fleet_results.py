"""Offline checks for the published cross-machine SM3 and SM4 comparisons."""
import csv
import json
import math
import runpy
import tarfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
VAST = {"RTX 3080", "RTX 4080 SUPER", "RTX 5070", "RTX 5090", "B200"}
BARE = {"RTX 4060 Ti", "RTX 4070 SUPER", "RTX 4090", "RTX 5060", "RTX 5060 Ti",
        "RTX 5070 Ti", "RTX 5080"}
PROJECTS = {
    "firefrogliu/sm3_gpu_cpu": 3, "guanzhi/GmSSL": 7, "sydnash/sm4_cuda_ctr": 6,
    "sunm1996/SM4cuda": 2, "BESTICSP/SM4-CTR": 2, "waderwu/guomi": 2,
    "caixianzhang/SM4-GCM": 2,
}


def read_csv(name):
    with (DOCS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def workload(row):
    scope = row["scope"]
    if scope == "resident_be" and row["algorithm"] == "SM4-CTR32":
        scope = "resident"
    return (row["gpu"], row["environment"], row["algorithm"], scope, row["batch"],
            row["bytes_per_item"], row["host_assist"], row["binding"])


class FleetResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_csv("fleet.csv")
        cls.best = read_csv("fleet-best.csv")

    def test_all_boards(self):
        for rows, count in ((self.rows, 24), (self.best, 13)):
            self.assertEqual(Counter((r["gpu"], r["environment"]) for r in rows),
                             {(gpu, "Vast.ai" if gpu in VAST else "bare-metal"): count
                              for gpu in VAST | BARE})

    def test_workload_coverage(self):
        controls = [r for r in read_csv("compare-gpu.csv") if r["device"] in ("CUDA", "OpenCL")]

        def signature(r):
            return tuple(r[key] for key in ("project", "revision", "baseline", "device", "algorithm",
                                            "scope", "batch", "bytes_per_item", "host_assist", "binding"))

        expected = Counter(map(signature, controls))
        self.assertEqual(len(expected), 24)
        for gpu in {r["gpu"] for r in self.rows}:
            with self.subTest(gpu=gpu):
                pairs = [r for r in self.rows if r["gpu"] == gpu]
                self.assertEqual(Counter(r["project"] for r in pairs), PROJECTS)
                self.assertEqual(Counter(map(signature, pairs)), expected)
                self.assertEqual(Counter(r["algorithm"] for r in pairs),
                                 {"SM3": 6, "SM4-ECB": 6, "SM4-CTR32": 12})
                self.assertEqual(Counter(r["algorithm"] for r in self.best if r["gpu"] == gpu),
                                 {"SM3": 3, "SM4-ECB": 2, "SM4-CTR32": 8})

    def test_browser_data_matches_csv(self):
        script = (DOCS / "fleet-data.js").read_text(encoding="utf-8")
        payload = script.split("const fleetRows = ", 1)[1].strip().removesuffix(";")
        browser = json.loads(payload)
        self.assertEqual(len(browser), len(self.rows))
        for index, row in enumerate(self.rows):
            self.assertEqual(browser[index], row)

    def test_rechecks_kept_separate(self):
        extra = read_csv("fleet-recheck.csv")
        script = (DOCS / "fleet-data.js").read_text(encoding="utf-8")
        payload = script.split("const fleetRechecks = ", 1)[1].split(";\n", 1)[0]
        self.assertEqual(json.loads(payload), extra)
        self.assertEqual(Counter(r["gpu"] for r in extra), {"RTX 4070 SUPER": 24, "RTX 4080 SUPER": 24})
        self.assertFalse({r["archive"] for r in extra} & {r["archive"] for r in self.rows})
        for row in extra:
            self.assertEqual(row["samples"], "36")
            primary = [r for r in self.rows if r["gpu"] == row["gpu"] and
                       workload(r)[2:] == workload(row)[2:] and r["project"] == row["project"]]
            self.assertEqual(len(primary), 1)
            self.assertEqual(primary[0]["revision"], row["revision"])
            original = primary[0]
            self.assertEqual(original["environment"], row["environment"])
            if row["gpu"] == "RTX 4070 SUPER":
                for field in ("driver", "power_limit_w", "cpu", "logical_cpus", "cuda_build"):
                    self.assertEqual(original[field], row[field])
                self.assertEqual(original["memory_clock_max_mhz"], "810")
                self.assertGreater(int(row["memory_clock_max_mhz"]), 810)
            else:
                self.assertNotEqual(original["power_limit_w"], row["power_limit_w"])

    def test_host_timing_splits(self):
        panels = defaultdict(dict)
        for result in read_csv("fleet-ctr32.csv"):
            key = result["archive"], int(result["mib"]), result["host_assist"]
            self.assertNotIn(result["group"], panels[key])
            panels[key][result["group"]] = result
        self.assertEqual(len(panels), 14 * 4)
        for row in self.rows + read_csv("fleet-recheck.csv"):
            if row["scope"] != "public":
                continue
            group = panels[row["archive"], int(row["bytes_per_item"]) // 2**20, row["host_assist"]]
            self.assertEqual(group["all"]["speedup"], row["speedup"])
            for keys in (("process_1", "process_2", "process_3"), ("opensmx_first", "opensmx_second")):
                for k in keys:
                    self.assertEqual(int(group[k]["pairs"]), 36 // len(keys))
                self.assertEqual(sum(int(group[k]["opensmx_wins"]) for k in keys),
                                 int(group["all"]["opensmx_wins"]))

    def test_device_builds(self):
        files = {r["archive"] for r in self.rows + read_csv("fleet-recheck.csv")
                 if r["cuda_build"] == "12.9"}
        checksums = defaultdict(set)
        builds = {}
        for path in files:
            with tarfile.open(ROOT / "benchmarks/comparisons" / path) as archive:
                entries = archive.extractfile("SHA256SUMS").read().decode().splitlines()
                builds[Path(path).name] = entries
                self.assertEqual(len(entries), 8)
                for entry in entries:
                    digest, program = entry.split()
                    self.assertRegex(digest, r"^[a-f0-9]{64}$")
                    checksums[program].add(digest)
        self.assertEqual(len(checksums), 8)
        self.assertEqual(builds["4070s.tar.gz"], builds["4070s-unlocked.tar.gz"])
        self.assertEqual(builds["4080s.tar.gz"], builds["4080s-recheck.tar.gz"])
        for path, digests in checksums.items():
            # Only the SM4 OpenCL executable has a multi-GPU selection wrapper.
            self.assertEqual(len(digests), 2 if path == "bin/gmssl_cl_pair" else 1)

    def test_rates_and_ratios(self):
        for r in self.rows + read_csv("fleet-recheck.csv"):
            self.assertEqual((r["samples"], r["unit"]), ("36", "Gb/s"))
            bits = int(r["batch"]) * int(r["bytes_per_item"]) * 8
            for side in ("opensmx", "baseline"):
                ms = float(r[side + "_ms"])
                self.assertTrue(0 < ms <= float(r[side + "_p95_ms"]) < math.inf)
                self.assertTrue(math.isclose(float(r[side + "_rate"]), bits / ms / 1e6, rel_tol=1e-6))
            self.assertTrue(math.isclose(float(r["speedup"]), float(r["opensmx_rate"]) /
                                         float(r["baseline_rate"]), rel_tol=1e-6))

    def test_best_file_preserves_entire_fastest_pair(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[workload(row)].append(row)
        self.assertEqual(Counter(map(workload, self.best)), {key: 1 for key in groups})
        for row in self.best:
            candidates = groups[workload(row)]
            self.assertIn(row, candidates)
            self.assertEqual(float(row["baseline_rate"]),
                             max(float(item["baseline_rate"]) for item in candidates))

    def test_readme_device_results(self):
        doc = (ROOT / "benchmarks/comparisons/fleet/README.md").read_text()
        for gpu in BARE | VAST:
            scores = [r for r in self.best if r["gpu"] == gpu]
            lines = [s for s in doc.splitlines() if s.startswith(f"| {gpu} | ")]
            line = next(s for s in lines if " W |" in s)
            wins = sum(float(r["speedup"]) > 1 for r in scores)
            self.assertTrue(line.endswith(f"| {wins}/{len(scores)} |"))
            for r in scores:
                if r["scope"] == "full1024" or (
                        r["scope"].startswith("resident") and int(r["bytes_per_item"]) == 64 * 1024**2):
                    formatted = (f"{float(r['opensmx_rate']):,.2f} / {float(r['baseline_rate']):,.2f}"
                                 f" · {float(r['speedup']):.2f}×")
                    self.assertIn(formatted, line)

    def test_selector_uses_peer_rate_even_when_opensmx_peaks_elsewhere(self):
        fastest = runpy.run_path(str(ROOT / "benchmarks/comparisons/fleet/aggregate.py"))["fastest"]
        # Exercise both possible orderings of the ordinary and adapted kernels.
        adapted = next(r for r in self.rows if r["scope"] == "resident_be")
        plain = next(r for r in self.rows if r["scope"] == "resident"
                     and workload(r) == workload(adapted))
        for first, other in ((adapted, plain), (plain, adapted)):
            # An artificially slow peer inflates the ratio. It must not win,
            # and the faster OpenSMX result must not replace the paired one.
            slow = dict(other, baseline_rate=str(float(first["baseline_rate"]) / 2),
                        opensmx_rate=str(float(first["opensmx_rate"]) * 2),
                        speedup=str(float(first["speedup"]) * 4))
            self.assertEqual(fastest([slow, first]), [first])
            self.assertEqual(fastest([first, slow]), [first])


if __name__ == "__main__":
    unittest.main()
