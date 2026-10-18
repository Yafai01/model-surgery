"""GET /api/scans/{id}/tensor-bytes: bounded, read-only access to one tensor's bytes for the value viewer."""

import struct

import pytest
from fastapi.testclient import TestClient
from helpers import llama_like_gguf

from model_surgery.api import create_app
from model_surgery.config import Settings

H = {"X-Model-Surgery": "1"}


@pytest.fixture
def setup(tmp_path):
    s = Settings(data_dir=tmp_path / "data", extra_allowed_hosts=["testserver"])
    c = TestClient(create_app(s))
    p = llama_like_gguf(tmp_path / "m.gguf", n_layers=1)
    scan = c.post("/api/scan", json={"path": str(p)}, headers=H).json()
    norm = next(t for t in scan["tensors"] if t["name"] == "blk.0.attn_norm.weight")
    values = [float(i) - 31.5 for i in range(64)]
    with open(p, "r+b") as fh:  # the fixture's data section is zeros; give this tensor known values
        fh.seek(norm["offset"])
        fh.write(struct.pack("<64f", *values))
    return c, scan, norm, values, p


def url(scan, name, start, end):
    return f"/api/scans/{scan['id']}/tensor-bytes?name={name}&start={start}&end={end}"


def test_returns_exact_bytes_of_the_requested_range(setup):
    c, scan, norm, values, _ = setup
    r = c.get(url(scan, norm["name"], 0, norm["n_bytes"]))
    assert r.status_code == 200 and r.headers["content-type"] == "application/octet-stream"
    assert list(struct.unpack("<64f", r.content)) == values
    part = c.get(url(scan, norm["name"], 16, 32))
    assert list(struct.unpack("<4f", part.content)) == values[4:8]


def test_range_must_stay_inside_the_tensor(setup):
    c, scan, norm, _, _ = setup
    assert c.get(url(scan, norm["name"], 0, norm["n_bytes"] + 4)).status_code == 400
    assert c.get(url(scan, norm["name"], 8, 8)).status_code == 400
    assert c.get(url(scan, norm["name"], -1, 8)).status_code == 422
    assert c.get(url(scan, "no.such.tensor", 0, 4)).status_code == 404
    assert c.get(f"/api/scans/nope/tensor-bytes?name=x&start=0&end=4").status_code == 404


def test_changed_file_is_refused(setup):
    c, scan, norm, _, p = setup
    with open(p, "ab") as fh:
        fh.write(b"\0" * 32)
    r = c.get(url(scan, norm["name"], 0, 16))
    assert r.status_code == 409 and "changed" in r.json()["detail"]


def test_read_cap(setup, monkeypatch):
    import model_surgery.api as api

    c, scan, norm, _, _ = setup
    monkeypatch.setattr(api, "MAX_TENSOR_READ", 16)
    assert c.get(url(scan, norm["name"], 0, 32)).status_code == 413
    assert c.get(url(scan, norm["name"], 0, 16)).status_code == 200


def test_allowed_roots_are_enforced(tmp_path):
    (tmp_path / "models").mkdir()
    p = llama_like_gguf(tmp_path / "models" / "m.gguf", n_layers=1)
    s =Settings(data_dir=tmp_path / "data", extra_allowed_hosts=["testserver"])
    c = TestClient(create_app(s))
    scan = c.post("/api/scan", json={"path": str(p)}, headers=H).json()
    s.allowed_roots = [tmp_path / "elsewhere"]  # roots tightened after the scan was taken
    norm = next(t for t in scan["tensors"] if t["name"] == "blk.0.attn_norm.weight")
    assert c.get(url(scan, norm["name"], 0, 16)).status_code == 403
