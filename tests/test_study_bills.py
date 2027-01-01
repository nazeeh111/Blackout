"""A plausible-looking average cannot excuse an impossible deployment or bill."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_studies as checks


class TestStudyBills(unittest.TestCase):
    def test_grouped_cannot_skip_pilot_or_all_three_jobs(self):
        with (checks.RESULTS / "access.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row["method"] == "grouped":
                row["training"] = "1024"
                row["calls"] = "3"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (root / "access.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with (
                patch.object(checks, "RESULTS", root),
                self.assertRaisesRegex(ValueError, "access bill"),
            ):
                checks.access()

    def test_paid_block_and_unseen_y(self):
        for method in ("refined", "replay", "refit"):
            self.assertTrue(checks.access_bill(method, 1280, 5, 0))
            self.assertFalse(checks.access_bill(method, 1280, 4, 0))
        self.assertFalse(checks.access_bill("split", 1024, 3, 1))
        self.assertFalse(checks.access_bill("rotated_y", 1280, 5, 0))
        good = dict(screen_jobs=0, blocks=1, allocation=[800, 800, 200, 200, 48], terminal=[])
        self.assertTrue(checks.circuit_bill("stratified", 5, 48 + 2048, 12, good))
        self.assertFalse(checks.circuit_bill("stratified", 5, 48 + 2047, 12, good))
        for method, training, calls, bills in [
            ("stratified", 48 + 2047, 12, dict(good, allocation=[800, 800, 200, 200, 47])),
            (
                "stratified",
                48 + 2047,
                12,
                dict(good, blocks=0, allocation=[], terminal=[500, 500, 500, 500, 47]),
            ),
            ("neyman", 48 + 2048 + 17, 13, dict(good, terminal=[17])),
            ("paired", 48 + 2048, 12, good),
            ("prior", 48 + 2048, 12, good),
            ("prior", 48 + 64, 8, dict(good, blocks=0, allocation=[], screen_jobs=1)),
            ("fixed", 2048, 10, good),
            ("neyman", 48 + 2048, 12, dict(good, blocks=True)),
            ("stratified", 48 + 2048, 12, {}),
        ]:
            with self.subTest(method=method, bill=bills):
                self.assertFalse(checks.circuit_bill(method, 5, training, calls, bills))
        self.assertTrue(
            checks.circuit_bill(
                "fixed", 3, 122, 5, dict(good, blocks=0, allocation=[], terminal=[86, 36])
            )
        )

    def test_process_replay_requires_every_model_and_consistent_reference(self):
        raw = checks.read("process")
        for key in ("training_shots", "labels", "verdict", "bound", "selection"):
            corrupt = copy.deepcopy(raw)
            job = corrupt["jobs"]["phoenix"]
            m = job["models"]["unital-4-empirical"]
            if key == "training_shots":
                job[key] -= 1
            elif key == "labels":
                job["validation"] = job["train"]
            elif key == "bound":
                m["vs_identity"]["interval"][0] = 0.1
            elif key == "selection":
                del job["models"]["axial-4-robust"]
            else:
                m["vs_linear"]["verdict"] = "better"
            with patch.object(checks, "read", return_value=corrupt), self.assertRaises(ValueError):
                checks.process()

    def test_fake_likelihood_positive_and_swapped_price_row(self):
        data = checks.read("adaptive")
        corrupt = copy.deepcopy(data)
        local = corrupt["records"][0]["methods"]["local"]
        local.update(test=False, selected=True, status="approve")
        with (
            patch.object(checks, "read", return_value=corrupt),
            self.assertRaisesRegex(ValueError, "likelihood-ratio"),
        ):
            checks.joint_dataset(True)
        with (checks.RESULTS / "phoenix.json").open() as stream:
            grid = json.load(stream)
        grid["pair"]["quotes"][2]["disagreement"] = 0.75
        with patch.object(checks, "read", return_value=grid), self.assertRaises(ValueError):
            checks.phoenix()
