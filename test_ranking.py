import unittest

import numpy as np
import pandas as pd

from app import create_app
from evaluate import metrics, split
from ranking import Catalog


class RankingTests(unittest.TestCase):
    def test_future_only_movie_is_excluded_from_training(self):
        events = pd.DataFrame({
            "user": [1, 1, 2], "item": [1, 2, 3], "rating": [5, 5, 4],
            "time": pd.to_datetime(["1998-01-31", "1998-02-01", "1998-03-01"], utc=True),
        })
        past, future = split(events, "1998-02-01", "1998-03-01")
        self.assertEqual(list(Catalog(past).items), [1])
        self.assertEqual(list(future.item), [2])

    def test_unavailable_positive_still_affects_recall(self):
        row = metrics(np.array([[0, 1]]), np.array([[True, False]]), np.array([2])).iloc[0]
        self.assertEqual(row.recall, 0.5)
        self.assertAlmostEqual(row.ndcg, 1 / (1 + 1 / np.log2(3)))

    def test_seen_movies_excluded_even_for_negative_feedback(self):
        events = pd.DataFrame({"user": [1, 1, 2, 2], "item": [1, 2, 1, 3], "rating": [1, 4, 5, 4]})
        model = Catalog(events)
        weights = model.weights("ease", 100)
        np.testing.assert_array_equal(np.diag(weights), 0)
        self.assertEqual(model.rank(model.ratings.to_numpy(), weights, k=1).tolist(), [[2], [1]])


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_personalization_and_fallback(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        initial = self.client.post("/recommend", json={"likes": []}).get_json()["items"]
        pick = self.client.get("/search?q=star%20wars").get_json()[0]
        items = self.client.post("/recommend", json={"likes": [pick["id"]]}).get_json()["items"]
        self.assertEqual(len(set(row["id"] for row in items)), 10)
        self.assertNotIn(pick["id"], [row["id"] for row in items])
        self.assertEqual(items[0]["reason"], pick["title"])
        self.assertNotEqual(initial, items)

    def test_invalid_profiles(self):
        for values in ([1, 1], [True], [-1], "1", list(range(1, 22))):
            with self.subTest(values=values):
                self.assertEqual(self.client.post("/recommend", json={"likes": values}).status_code, 400)
