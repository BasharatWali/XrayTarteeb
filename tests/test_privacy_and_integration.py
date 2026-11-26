import json
from datetime import timedelta

import pytest

from xraytarteeb.integrations.fhir import TASK_PRIORITY, to_bundle
from xraytarteeb.integrations.sinks import JsonlSink, RemoteSinkBlockedError, WebhookSink, is_local_url
from xraytarteeb.io import Pseudonymizer
from xraytarteeb.schemas import Priority, Review, ReviewDecision

from .conftest import RAW_PATIENT_ID, chest_like, dicom_bytes, png_bytes


def test_pseudonym_is_stable_and_keyed():
    a, b = Pseudonymizer(b"k" * 32), Pseudonymizer(b"j" * 32)
    assert a.ref("123") == a.ref("123") != a.ref("124")
    assert a.ref("123") != b.ref("123")
    assert a.ref(None) is None


def test_raw_patient_id_never_leaves_memory(service, settings, tmp_path):
    sink = JsonlSink(tmp_path / "events.jsonl")
    service.sinks = [sink]
    out = service.process(dicom_bytes(chest_like()), channel="test")
    r = out.result
    assert r.study.subject_ref and r.study.subject_ref.startswith("sub-")
    texts = [
        r.model_dump_json(),
        json.dumps(to_bundle(r)),
        (settings.data_dir / "audit.jsonl").read_text(),
        (tmp_path / "events.jsonl").read_text(),
    ]
    for t in texts:
        assert RAW_PATIENT_ID not in t
        assert "Test^Patient" not in t


def test_sink_refuses_public_address():
    with pytest.raises(RemoteSinkBlockedError):
        WebhookSink("http://8.8.8.8/hook", {}, 1.0, allow_remote=False)
    WebhookSink("http://127.0.0.1:9/hook", {}, 1.0, allow_remote=False)
    assert is_local_url("http://10.1.2.3/x") and not is_local_url("http://8.8.8.8/x")


def test_fhir_priority_order_matches_internal_order():
    fhir_order = ["routine", "urgent", "asap", "stat"]
    by_rank = sorted(Priority, key=lambda p: p.rank)
    fhir_ranks = [fhir_order.index(TASK_PRIORITY[p]) for p in by_rank]
    assert fhir_ranks == sorted(fhir_ranks, reverse=True)


def test_fhir_bundle_links_study(engine):
    r = engine.triage(dicom_bytes(chest_like())).result
    b = to_bundle(r, transaction=True)
    kinds = [e["resource"]["resourceType"] for e in b["entry"]]
    assert kinds == ["Observation", "Task"]
    obs, task = (e["resource"] for e in b["entry"])
    assert obs["derivedFrom"][0]["identifier"]["value"] == f"urn:oid:{r.study.study_instance_uid}"
    assert task["groupIdentifier"]["value"] == "ACC123"
    assert obs["status"] == "preliminary"
    assert all(e["request"]["method"] == "PUT" for e in b["entry"])


def test_worklist_orders_and_ages(service):
    outs = [service.process(png_bytes(chest_like()), "a.png"), service.process(b"bad", "b.png")]
    items = service.worklist.items()
    assert [i.priority.rank for i in items] == sorted(i.priority.rank for i in items)
    routine = [o.result for o in outs if o.result.priority is Priority.ROUTINE]
    if routine:
        later = routine[0].created_at + timedelta(minutes=service.worklist.max_wait + 1)
        aged = {i.result_id: i for i in service.worklist.items(now=later)}[routine[0].result_id]
        assert aged.overdue and aged.effective_priority is Priority.HIGH


def test_review_feeds_stats(service):
    r = service.process(png_bytes(chest_like()), "a.png").result
    assert service.review(r.result_id, Review(decision=ReviewDecision.TB_SUSPECTED, reviewer="dr1"))
    assert service.worklist.items() == []
    st = service.worklist.stats()
    assert st["reviewed"] == 1 and st["tb_prioritised"]["n"] == 1


def test_api_end_to_end(service, monkeypatch):
    from fastapi.testclient import TestClient

    from xraytarteeb.api.server import create_app

    monkeypatch.setenv("XRT_API_KEY", "secret")
    client = TestClient(create_app(service=service))
    assert client.get("/health").status_code == 200
    assert client.get("/v1/info").status_code == 401
    h = {"X-API-Key": "secret"}
    files = [("files", ("a.png", png_bytes(chest_like()), "image/png")),
             ("files", ("b.dcm", dicom_bytes(chest_like(), view="LL"), "application/dicom"))]
    res = client.post("/v1/triage", files=files, headers=h)
    assert res.status_code == 200
    body = res.json()
    assert len(body) == 2 and RAW_PATIENT_ID not in res.text
    rid = body[0]["result_id"]
    assert client.get(f"/v1/results/{rid}", headers=h).json()["result_id"] == rid
    assert client.get(f"/v1/results/{rid}/fhir", headers=h).json()["resourceType"] == "Bundle"
    assert client.get(f"/v1/results/{rid}/image.png", headers=h).headers["content-type"] == "image/png"
    assert len(client.get("/v1/worklist", headers=h).json()) == 2
    rv = client.post(f"/v1/results/{rid}/review", json={"decision": "normal", "reviewer": "dr1"}, headers=h)
    assert rv.status_code == 200
    assert client.get("/v1/stats", headers=h).json()["reviewed"] == 1


def test_events_drop_source_file_names(service, tmp_path):
    service.sinks = [JsonlSink(tmp_path / "ev.jsonl")]
    service.process(png_bytes(chest_like()), "Khan_Ahmed_cxr.png")
    assert "Khan_Ahmed" not in (tmp_path / "ev.jsonl").read_text()


def test_not_assessed_ages_like_routine(service):
    bad = service.process(b"bad", "b.png").result
    later = bad.created_at + timedelta(minutes=service.worklist.max_wait + 1)
    item = {i.result_id: i for i in service.worklist.items(now=later)}[bad.result_id]
    assert item.overdue and item.effective_priority is Priority.HIGH


def test_new_urgent_study_is_never_hidden_by_backlog(service):
    from xraytarteeb.schemas import ModelInfo, TriageResult

    info = ModelInfo(package_version="t", backbone="fake")
    for _ in range(300):
        service.worklist.add(TriageResult(priority=Priority.ROUTINE, rank_score=0.1, model=info))
    urgent = TriageResult(priority=Priority.URGENT, rank_score=0.9, model=info)
    service.worklist.add(urgent)
    assert service.worklist.items(limit=5)[0].result_id == urgent.result_id


def test_api_refuses_to_start_without_key(service, monkeypatch):
    from xraytarteeb.api.server import create_app

    monkeypatch.delenv("XRT_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        create_app(service=service)


def test_abnormal_ages_like_routine(service):
    from xraytarteeb.schemas import ModelInfo, TriageResult

    r = TriageResult(priority=Priority.ABNORMAL, rank_score=0.8, model=ModelInfo(package_version="t", backbone="fake"))
    service.worklist.add(r)
    later = r.created_at + timedelta(minutes=service.worklist.max_wait + 1)
    item = {i.result_id: i for i in service.worklist.items(now=later)}[r.result_id]
    assert item.overdue and item.effective_priority is Priority.HIGH
