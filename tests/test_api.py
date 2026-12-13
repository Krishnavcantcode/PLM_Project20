"""API tests (Studio 10): health, input validation, and a valid recommendation."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_rejects_negative_stock():
    r = client.post("/recommend-order", json={"store_id": "CA_3", "item_id": "FOODS_3_090", "on_hand": -5})
    assert r.status_code == 422


def test_rejects_unknown_store():
    r = client.post("/recommend-order", json={"store_id": "XX_9", "item_id": "FOODS_3_090", "on_hand": 5})
    assert r.status_code == 422


def test_recommendation_is_valid():
    r = client.post("/recommend-order", json={"store_id": "CA_3", "item_id": "FOODS_3_090", "on_hand": 0,
                                              "as_of_date": "2016-04-01"})
    assert r.status_code == 200
    d = r.json()
    assert isinstance(d["recommended_order_units"], int) and d["recommended_order_units"] > 0
    assert len(client.get("/forecast", params={"store_id": "CA_3", "item_id": "FOODS_3_090",
                                               "as_of_date": "2016-04-01"}).json()["days"]) == 7


def test_stockout_history_does_not_crash():
    # FOODS_3_120 at CA_2 had stock-outs before this date, so some lag features are blank (censored)
    r = client.post("/recommend-order", json={"store_id": "CA_2", "item_id": "FOODS_3_120", "on_hand": 20,
                                              "as_of_date": "2016-04-01"})
    assert r.status_code == 200
