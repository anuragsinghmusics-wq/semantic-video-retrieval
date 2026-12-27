import unittest
from src.reject import decide, subject


class Rejection(unittest.TestCase):
    def test_boundary_and_missing_fields(self):
        hit = dict(id="other", status="FOUND", video_id="clip", time_s=2., score=.1)
        self.assertEqual(decide(hit, dict(deficit=.04, color_gap=.03)), hit)
        for a,b in [(.041,0),(0,.041)]:
            self.assertEqual(decide(hit, dict(deficit=a,color_gap=b)),
                             dict(id="other",status="NOT_FOUND"))

    def test_subject(self):
        self.assertEqual(subject("Find a blue truck beside a store."), "a blue truck")
        self.assertEqual(subject("Show someone wearing a green hat."), "a green hat")
