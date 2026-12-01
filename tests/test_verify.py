"""验单接口端到端：出单附带证明、验单、换批后验旧单、原批找不到、同号异价、篡改拒绝。"""

import json
from pathlib import Path

import pytest

from server import create_app

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=tmp_path / "quotes.db", samples_dir=SAMPLES_DIR)
    app.config.update(TESTING=True)
    return app.test_client()


def load_sample(name):
    return json.loads((SAMPLES_DIR / name).read_text(encoding="utf-8"))


def get_proof(client, flows=(10000, -5000, 2000, 8000)):
    r = client.post("/api/valuation", json={"flows": list(flows)})
    assert r.status_code == 200
    return r.get_json()["proof"]


def test_valuation_response_carries_proof(client):
    proof = get_proof(client)
    assert proof["kind"] == "bond-pv-proof" and proof["version"] == 1
    assert proof["batch_id"] == 1
    assert len(proof["bonds"]) == 6
    assert proof["flows"] == [10000, -5000, 2000, 8000]
    for end in (proof["lower"], proof["upper"]):
        assert end["value_exact"] and len(end["curve_exact"]) == 4
        assert all(w["weight"] for w in end["weights"])


def test_verify_ok(client):
    proof = get_proof(client)
    r = client.post("/api/verify", json=proof)
    assert r.status_code == 200
    data = r.get_json()
    assert data["ok"] and data["batch_id"] == 1 and data["batch_status"] == "active"


def test_verify_old_proof_after_batch_change(client):
    """换批后仍可验旧单：批 1 的证明在批 2 生效后依然验得过的。"""
    proof = get_proof(client)  # 批 1 的估值证明
    r = client.post("/api/batches", json=load_sample("quotes_sample_v2.json"))
    assert r.get_json()["batch_id"] == 2
    assert client.get("/api/batch").get_json()["batch"]["id"] == 2
    r = client.post("/api/verify", json=proof)
    assert r.status_code == 200
    data = r.get_json()
    assert data["ok"] and data["batch_id"] == 1
    assert data["batch_status"] == "superseded"


def test_verify_batch_not_found(client):
    """原批找不到：拒绝。"""
    proof = get_proof(client)
    proof["batch_id"] = 999
    r = client.post("/api/verify", json=proof)
    assert r.status_code == 404
    assert "原批找不到" in r.get_json()["error"]


def test_verify_same_id_different_bonds_rejected(client, tmp_path):
    """同号异价：批号相同但债券明细不同，拒绝。"""
    proof = get_proof(client)  # 本库批 1 = 样例 v1 报价
    # 另一个库：批 1 是 v2 报价（批号相同、明细不同）
    app2 = create_app(db_path=tmp_path / "other.db", samples_dir=SAMPLES_DIR, seed=False)
    c2 = app2.test_client()
    r = c2.post("/api/batches", json=load_sample("quotes_sample_v2.json"))
    assert r.get_json()["batch_id"] == 1
    r = c2.post("/api/verify", json=proof)
    assert r.status_code == 409
    assert "不符" in r.get_json()["error"]
    # 同库内篡改证明所附明细（改一分钱）同样拒绝
    proof2 = get_proof(client)
    proof2["bonds"][0]["bid"] += 1
    r = client.post("/api/verify", json=proof2)
    assert r.status_code == 409
    assert "不符" in r.get_json()["error"]


def test_verify_tampered_arithmetic_rejected(client):
    """界值被改动：精确验算不通过。"""
    proof = get_proof(client)
    num, den = proof["upper"]["value_exact"].split("/")
    proof["upper"]["value_exact"] = f"{int(num) + 1}/{den}"
    r = client.post("/api/verify", json=proof)
    assert r.status_code == 422
    assert not r.get_json()["ok"]


def test_verify_malformed_rejected(client):
    assert client.post("/api/verify", data="not json").status_code == 400
    assert client.post("/api/verify", json={"kind": "x"}).status_code == 400
    proof = get_proof(client)
    del proof["lower"]
    assert client.post("/api/verify", json=proof).status_code == 400
