import json
import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

from experiments import turkish_evidence_pilot as pilot


class TurkishEvidencePilotTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads(pilot.FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_controls_share_scoring_seed_quota_and_exact_budget(self):
        docs = {doc["id"]: doc for doc in self.fixture["documents"]}
        with patch.object(pilot, "lexical_scores", wraps=pilot.lexical_scores) as scorer:
            report = pilot.evaluate(self.fixture)
        self.assertEqual(scorer.call_count, len(self.fixture["cases"]))
        for sample, call in zip(report["cases"], scorer.call_args_list):
            blocks = [b for g in docs[sample["document_id"]]["sections"] for b in g["passages"]]
            self.assertEqual(call.args[1], [b["text"] for b in blocks])
            texts = {b["id"]: b["text"] for b in blocks}
            runs = sample["runs"]
            quotas = {run["candidate_count"] for run in runs if run["mode"] != "flat"}
            self.assertEqual(len(quotas), 1)
            for run in runs:
                picked = run["picked"]
                cost = len("\n\n".join(texts[i] for i in picked).split())
                self.assertEqual(cost, pilot.WORD_BUDGET)
                self.assertEqual(run["words"], cost)
                self.assertEqual(picked[0], sample["seed"])
                self.assertEqual(len(set(picked)), pilot.PASSAGES_PER_CONTEXT)

    def test_group_shuffle_keeps_each_passage_in_same_capacity_and_changes_groups(self):
        for doc in self.fixture["documents"]:
            tree = pilot.group_map(doc)
            actual = Counter(tree.values())
            alternatives = [pilot.group_map(doc, salt) for salt in pilot.NULL_SEEDS]
            for shuffled in alternatives:
                counts = Counter(shuffled.values())
                self.assertEqual(actual, counts)
                self.assertEqual(tree.keys(), shuffled.keys())
                self.assertTrue(all(actual[tree[p]] == counts[shuffled[p]] for p in tree))
            self.assertTrue(any(
                any((tree[a] == tree[b]) != (shuffled[a] == shuffled[b])
                    for a in tree for b in tree)
                for shuffled in alternatives
            ))

    def test_uneven_groups_do_not_change_per_seed_quota(self):
        doc = {
            "id": "uneven",
            "sections": [
                {"passages": [{"id": f"{g}.{i}"} for i in range(size)]}
                for g, size in enumerate((3, 4, 3, 4))
            ],
        }
        true = pilot.group_map(doc)
        sizes = Counter(true.values())
        for salt in pilot.NULL_SEEDS:
            null = pilot.group_map(doc, salt)
            self.assertEqual(Counter(null.values()), sizes)
            self.assertTrue(all(sizes[true[pid]] == sizes[null[pid]] for pid in true))

    def test_full_coverage_only_counts_what_was_packed(self):
        report = pilot.evaluate(self.fixture)
        for case in report["cases"]:
            for run in case["runs"]:
                expected = set(case["required"]).issubset(run["picked"])
                self.assertEqual(run["full"], expected)
        multi = report["summary"]["multi_evidence"]
        for mode, scores in multi.items():
            expected_trials = sum(len(c["required"]) > 1 for c in report["cases"])
            if mode == "shuffle":
                expected_trials *= len(pilot.NULL_SEEDS)
            self.assertEqual(sum(d["trials"] for d in scores["documents"].values()), expected_trials)

    def test_fixture_exercises_both_directions_of_tree_adjacent_difference(self):
        differences = set()
        for case in pilot.evaluate(self.fixture)["cases"]:
            by_mode = {r["mode"]: r["full"] for r in case["runs"]}
            differences.add((by_mode["tree"], by_mode["adjacent"]))
        self.assertIn((True, False), differences)
        self.assertIn((False, True), differences)

    def test_missing_pair_is_invariant_not_a_trial(self):
        report = pilot.evaluate(self.fixture)
        without_pairs = deepcopy(self.fixture)
        without_pairs["missing_pairs"] = []
        self.assertEqual(report["summary"], pilot.evaluate(without_pairs)["summary"])
        for pair in report["missing_diagnostics"]:
            self.assertFalse(pair["full_with_all_remaining"])
            self.assertNotIn(pair["omitted"], pair["available_required"])

    def test_invalid_budget_and_unknown_gold_fail_instead_of_skipping(self):
        changed = deepcopy(self.fixture)
        changed["documents"][0]["sections"][0]["passages"][0]["text"] += " bir"
        with self.assertRaisesRegex(ValueError, "words"):
            pilot.evaluate(changed)
        changed = deepcopy(self.fixture)
        for required in (["farklı-belge"], []):
            changed["cases"][0]["required"] = required
            with self.assertRaisesRegex(ValueError, "required"):
                pilot.evaluate(changed)
