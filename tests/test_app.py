import os
import unittest
from fastapi.testclient import TestClient
from app import app, get_bundle
from schema import FIELDS

SAMPLE={k:v for k,_,_,_,v in FIELDS if k!="ratio"}
class EstateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app)
    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json()["status"],"ready")
    def test_schema(self):
        r=self.client.get("/api/schema")
        self.assertEqual(r.status_code,200); self.assertEqual(len(r.json()),20)
    def test_static(self):
        self.assertIn("EstateVision",self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code,200)
    def test_estimate(self):
        r=self.client.post("/api/predict",json=SAMPLE)
        self.assertEqual(r.status_code,200,r.text)
        d=r.json();self.assertGreater(d["price"],0);self.assertEqual(len(d["predictions"]),5)
        self.assertLessEqual(d["interval"][0],d["price"]);self.assertGreaterEqual(d["interval"][1],d["price"])
        self.assertAlmostEqual(d["ratio"],SAMPLE["rooms"]/SAMPLE["area"])
        self.assertEqual(d["dataset_kind"],"synthetic")
    def test_reject_invalid_area(self):
        self.assertEqual(self.client.post("/api/predict",json={**SAMPLE,"area":0}).status_code,422)
    def test_reject_noninteger_rooms(self):
        self.assertEqual(self.client.post("/api/predict",json={**SAMPLE,"rooms":5.5}).status_code,422)
    def test_rooms_consistency(self):
        self.assertEqual(self.client.post("/api/predict",json={**SAMPLE,"rooms":1}).status_code,422)
    def test_training_range_warning(self):
        r=self.client.post("/api/predict",json={**SAMPLE,"latitude":0})
        self.assertIn("latitude",r.json()["warnings"])
    def test_batch_isolated(self):
        r=self.client.post("/api/batch",json={"properties":[SAMPLE,{**SAMPLE,"area":0}]})
        self.assertEqual(r.status_code,200);self.assertIn("result",r.json()["results"][0]);self.assertIn("error",r.json()["results"][1])
    def test_batch_limit(self):
        self.assertEqual(self.client.post("/api/batch",json={"properties":[SAMPLE]*51}).status_code,422)
    def test_real_metrics(self):
        d=self.client.get("/api/metrics").json()
        self.assertEqual(d["train_rows"]+d["test_rows"]+d["calibration_rows"],d["rows"])
        self.assertTrue(0<=d["observed_test_coverage"]<=1)
        self.assertEqual(len(d["metrics"]),5)
if __name__=="__main__": unittest.main()
