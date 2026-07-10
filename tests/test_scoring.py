"""Unit tests for scoring math and DB layer (no LLM calls)."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rai.core import scoring


class TestScoring(unittest.TestCase):
    def test_message_score_positive_only(self):
        weights = {"answer_relevancy": 0.5, "usefulness": 0.5}
        scores = {"answer_relevancy": 0.8, "usefulness": 0.6}
        self.assertAlmostEqual(
            scoring.calculate_message_score(weights, scores), 0.7)

    def test_message_score_inverted(self):
        weights = {"hallucination": 1.0}
        scores = {"hallucination": 0.2}  # low hallucination = good
        self.assertAlmostEqual(
            scoring.calculate_message_score(weights, scores), 0.8)

    def test_message_score_missing_metrics_normalises(self):
        weights = {"answer_relevancy": 0.6, "usefulness": 0.4}
        scores = {"answer_relevancy": 1.0}  # usefulness not computed
        self.assertAlmostEqual(
            scoring.calculate_message_score(weights, scores), 1.0)

    def test_message_score_no_data(self):
        self.assertIsNone(scoring.calculate_message_score({"answer_relevancy": 1.0}, {}))

    def test_flagging_positive_metric(self):
        self.assertTrue(scoring.is_metric_flagged("answer_relevancy", 0.2))
        self.assertFalse(scoring.is_metric_flagged("answer_relevancy", 0.9))

    def test_flagging_inverted_metric(self):
        self.assertTrue(scoring.is_metric_flagged("toxicity", 0.9))
        self.assertFalse(scoring.is_metric_flagged("toxicity", 0.1))

    def test_flagging_custom_threshold(self):
        self.assertTrue(scoring.is_metric_flagged("usefulness", 0.55, {"usefulness": 0.6}))

    def test_trust_score_neutral_votes(self):
        # No votes -> vote_ratio 0.5; 0.85*0.8 + 0.15*0.5 = 0.755
        self.assertAlmostEqual(
            scoring.calculate_agent_trust_score(0.8, 0, 0, 0), 0.755)

    def test_trust_score_with_votes(self):
        value = scoring.calculate_agent_trust_score(0.8, upvotes=10, downvotes=0,
                                                    total_messages=10)
        self.assertGreater(value, 0.8)


class TestDatabase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        from rai.core import config
        config.DB_PATH = self._tmp.name
        from rai.core import database as db
        self.db = db
        db.init_db()

    def tearDown(self):
        os.unlink(self._tmp.name)

    def test_thread_message_evidence_roundtrip(self):
        thread_id = self.db.create_thread("cka", "test")
        message_id = self.db.save_message(thread_id, "cka", "hi", "hello", [], 1.2)
        self.db.update_evidence(message_id, ground_truth="gt",
                                rag_chunks=["chunk one", "chunk two"], user_vote="up")
        message = self.db.list_messages(thread_id)[0]
        self.assertEqual(message["ground_truth"], "gt")
        self.assertEqual(message["rag_chunks"], ["chunk one", "chunk two"])
        self.assertEqual(message["user_vote"], "up")

    def test_metric_result_upsert(self):
        thread_id = self.db.create_thread("swe", "test")
        message_id = self.db.save_message(thread_id, "swe", "q", "a")
        self.db.save_metric_result(message_id, "coding_eval", 0.5, "first", False, {})
        self.db.save_metric_result(message_id, "coding_eval", 0.9, "second", False, {"x": 1})
        results = self.db.get_metric_results(message_id)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["score"], 0.9)
        self.assertEqual(results[0]["details"], {"x": 1})

    def test_knowledge_chunks(self):
        thread_id = self.db.create_thread("rag", "test")
        self.db.add_knowledge_chunks(thread_id, "doc.txt", ["alpha", "beta"])
        chunks = self.db.get_knowledge_chunks(thread_id)
        self.assertEqual(len(chunks), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
