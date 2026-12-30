"""Exercise the fleet replay CLI with a real capture, offline and without a GPU."""
import csv
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parents[1] / "benchmarks/comparisons"
FIXTURE = BASE / "fleet/samples/4090.tar.gz"
VALIDATOR = BASE / "replay/validate.py"


def unpack_fixture(folder):
    # Copy regular files only. Do not restore archive links, permissions or owners.
    with tarfile.open(FIXTURE, "r:gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not member.isfile():
                raise ValueError(f"Unexpected fixture member {path}")
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


class FleetValidation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.sample = self.work / "capture"
        self.raw = self.sample / "raw"
        self.summary = self.work / "summary.csv"
        unpack_fixture(self.sample)

    def validate(self, valid=True):
        self.summary.unlink(missing_ok=True)
        result = subprocess.run([sys.executable, VALIDATOR, "--fleet", self.sample],
                                cwd=self.work, capture_output=True, text=True, timeout=15)
        if valid:
            self.assertEqual(result.returncode, 0, result.stderr)
            return read_rows(self.summary)
        self.assertNotEqual(result.returncode, 0, "invalid data accepted")
        self.assertFalse(self.summary.exists(), "failed run emitted a partial summary")

    def reject_edit(self, name, old, new):
        path = self.raw / name
        original = path.read_text()
        self.assertIn(old, original)
        try:
            path.write_text(original.replace(old, new, 1))
            self.validate(valid=False)
        finally:
            path.write_text(original)

    def test_complete_capture(self):
        rows = self.validate()
        self.assertEqual(Counter(r["algorithm"] for r in rows),
                         {"SM3": 6, "SM4-ECB": 6, "SM4-CTR32": 12})
        self.assertEqual(Counter(r["baseline"] for r in rows),
                         {"firefrogliu": 3, "sydnash": 6, "GmSSL-CL": 7,
                          "BESTICSP": 2, "sunm1996": 2, "waderwu": 2, "caixianzhang": 2})
        self.assertEqual({r["scope"] for r in rows if r["baseline"] == "caixianzhang"},
                         {"resident_be"})
        self.assertCountEqual([(r["baseline"], r["scope"], int(r["bytes_per_item"]))
                               for r in rows if r["host_assist"] == "on"],
                              [("sydnash", "public", n << 20) for n in (64, 108)])
        for row in rows:
            self.assertEqual((row["samples"], row["unit"]), ("36", "Gb/s"))
            bits = int(row["batch"]) * int(row["bytes_per_item"]) * 8
            for side in ("opensmx", "baseline"):
                ms = float(row[side + "_ms"])
                self.assertGreater(ms, 0)
                self.assertLessEqual(ms, float(row[side + "_p95_ms"]))
                self.assertAlmostEqual(bits / (ms * 1e6), float(row[side + "_rate"]), delta=.001)
            self.assertAlmostEqual(float(row["baseline_ms"]) / float(row["opensmx_ms"]),
                                   float(row["speedup"]), delta=.00001)

    def test_per_process_ranges_exclude_warmup(self):
        rows = self.validate()
        for peer in ("sunm1996", "BESTICSP"):
            row, = (r for r in rows if r["baseline"] == peer and int(r["bytes_per_item"]) == 64 << 20)
            ratios = []
            for trial in (1, 2, 3):
                records = read_rows(self.raw / f"ecb-64m-{trial}.csv")
                times = [median(float(r["ms"]) for r in records if r["impl"] == name
                                and r["phase"] == "measured") for name in (peer, "opensmx_0bc")]
                ratios.append(times[0] / times[1])
            self.assertAlmostEqual(float(row["process_ratio_min"]), min(ratios))
            self.assertAlmostEqual(float(row["process_ratio_max"]), max(ratios))

    def test_optional_opencl_groups(self):
        # An unavailable OpenCL implementation cannot contribute a partial comparison.
        for scopes, sm3, sm4 in [((), 0, 0), (("SM3_CL",), 3, 0), (("SM4_CL",), 0, 4)]:
            with self.subTest(scopes=scopes):
                (self.sample / "scopes.txt").write_text("\n".join(("CUDA", *scopes)) + "\n")
                rows = self.validate()
                self.assertEqual(len(rows), 17 + sm3 + sm4)
                counts = Counter(r["algorithm"] for r in rows if r["baseline"] == "GmSSL-CL")
                self.assertEqual((counts["SM3"], counts["SM4-CTR32"]), (sm3, sm4))

    def test_reject_invalid_scope_manifest(self):
        for manifest in ("SM3_CL\n", "CUDA\nCUDA\n", "CUDA\nUNKNOWN\n"):
            with self.subTest(manifest=manifest):
                (self.sample / "scopes.txt").write_text(manifest)
                self.validate(valid=False)

    def test_missing_declared_trials(self):
        for name in ("sm3-pair2.csv", "assisted/sm4-108m-3.csv", "gmssl_sm3_cl3.log",
                     "gmssl-cl-64m-2.csv", "waderwu-108m-1.csv"):
            with self.subTest(name=name):
                path = self.raw / name
                backup = path.read_bytes()
                path.unlink()
                try:
                    self.validate(valid=False)
                finally:
                    path.write_bytes(backup)

    def test_reject_wrong_device(self):
        for name, before, after in (
            ("sm3-pair2.log", "RTX 4090", "RTX 4090 Ti"),
            ("ecb-64m-1.log", "RTX 4090", "RTX 3090"),
            ("cai-64m-1.log", "RTX 4090", "RTX 4090 Ti"),
            ("gmssl_sm3_cl1.log", "CUDA=NVIDIA GeForce RTX 4090", "CUDA=NVIDIA GeForce RTX 3090"),
            ("gmssl-cl-64m-1.log", "CUDA=NVIDIA GeForce RTX 4090", "CUDA=NVIDIA GeForce RTX 3090"),
            ("gmssl-cl-108m-2.log", "type=GPU", "type=CPU"),
        ):
            with self.subTest(name=name):
                self.reject_edit(name, before, after)

    def test_reject_bad_timings_checks_and_run_order(self):
        first_ms = read_rows(self.raw / "sm3-pair1.csv")[0]["opensmx_ms"]
        for name, before, after in (
            ("sm3-pair1.csv", ",33554432,1\n", ",32,1\n"),
            ("sm3-pair1.csv", ",firefrogliu,", ",opensmx,"),
            ("sm3-pair1.csv", f",{first_ms},", ",nan,"),
            ("gmssl_sm3_cl1.csv", ",33554432,1\n", ",33554432,0\n"),
            ("gmssl_sm3_cl2.log", "GmSSL OpenCL SM3 PASS", "missing"),
            ("sm4-64m-1.csv", ",67108864\n", ",0\n"),
            ("ecb-108m-2.csv", ",measured,0,1,", ",measured,0,2,"),
            ("ecb-108m-2.log", "trial=2", "trial=3"),
            ("cai-64m-1.log", "64 MiB", "108 MiB"),
            ("waderwu-64m-1.log", "SM4-ECB PASS", "failed"),
            ("gmssl-cl-64m-1.csv", ",warmup,-4,", ",measured,-4,"),
        ):
            with self.subTest(name=name, before=before):
                self.reject_edit(name, before, after)


if __name__ == "__main__":
    unittest.main()
