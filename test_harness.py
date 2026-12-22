import unittest
from harness import scenarios,guard,baseline,score,train,expected_action

class GuardTests(unittest.TestCase):
    def test_wrong_ids_never_called(self):
        cases=[c for c in scenarios(300) if c.label=="wrong_id"]
        self.assertGreater(len(cases),0)
        self.assertTrue(all(guard(c)==("replan",0) for c in cases))
    def test_snapshot_and_ambiguity(self):
        for c in scenarios(300):
            if c.label=="stale_state": self.assertEqual(guard(c),("replay_snapshot",0))
            if c.label=="ambiguous": self.assertEqual(guard(c),("escalate",0))
    def test_retries_bounded(self):
        for c in scenarios(300):
            self.assertLessEqual(guard(c)[1],3)
    def test_independent_group_split_and_metrics(self):
        result=train()
        self.assertFalse(set(result["train_merchants"]) & set(result["test_merchants"]))
        self.assertLess(result["deterministic_guard"]["invalid_or_denied_calls"],result["deterministic_baseline"]["invalid_or_denied_calls"])
        self.assertEqual(result["deterministic_guard"]["wrong_state_resolutions"],0)
if __name__=="__main__": unittest.main()
