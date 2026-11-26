import numpy as np
import pytest
import yaml

from xraytarteeb.engine import CalibrationMismatchError, TriageEngine
from xraytarteeb.preprocess import heatmap_to_image, to_square
from xraytarteeb.schemas import Priority

from .conftest import FakeBackbone, chest_like, dicom_bytes, make_head, png_bytes


def test_heatmaps_are_off_by_default(engine):
    out = engine.triage(png_bytes(chest_like()), "a.png")
    assert out.heatmap is None and out.result.heatmap_target is None and out.overlay() is None


def test_triage_png_returns_scores_and_heatmap(settings):
    settings.explain.enabled, settings.explain.target = True, "tb"
    eng = TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(), load_defaults=False)
    out = eng.triage(png_bytes(chest_like()), "a.png")
    r = out.result
    assert r.priority in (Priority.URGENT, Priority.HIGH, Priority.ROUTINE)
    assert 0 <= r.tb_score <= 1
    assert len(r.findings) == 3
    assert out.heatmap is not None and out.heatmap.shape == out.image.shape
    assert out.overlay().shape == (*out.image.shape, 3)
    assert r.heatmap_target == "TB score"


def test_auto_heatmap_only_for_prioritised_studies(settings):
    settings.explain.enabled = True
    settings.triage.abnormality_threshold = 1.01  # TB is the only route up
    up = TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(high=0.0, urgent=1.0),
                      load_defaults=False).triage(png_bytes(chest_like()), "a.png")
    assert up.result.priority is Priority.HIGH
    assert up.heatmap is not None and up.result.heatmap_target == "TB score"
    routine = TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(high=1.0, urgent=1.0),
                           load_defaults=False).triage(png_bytes(chest_like()), "a.png")
    assert routine.result.priority is Priority.ROUTINE
    assert routine.heatmap is None and routine.result.heatmap_target is None


def test_explain_off_has_no_heatmap(engine):
    out = engine.triage(png_bytes(chest_like()), "a.png", explain=False)
    assert out.heatmap is None


def test_scores_identical_with_and_without_explain(engine):
    data = png_bytes(chest_like())
    a = engine.triage(data, "a.png", explain=True).result
    b = engine.triage(data, "a.png", explain=False).result
    assert a.tb_score == pytest.approx(b.tb_score)


def test_corrupt_upload_is_not_assessed(engine):
    r = engine.triage(b"garbage", "x.jpg").result
    assert r.priority is Priority.NOT_ASSESSED
    assert r.quality_flags[0].code == "decode_error"


@pytest.mark.parametrize("kw,code", [
    ({"age": "008Y"}, "age_out_of_scope"),
    ({"view": "LL"}, "lateral_view"),
    ({"modality": "CT"}, "unsupported_modality"),
])
def test_out_of_scope_dicoms_are_not_assessed(engine, kw, code):
    r = engine.triage(dicom_bytes(chest_like(), **kw)).result
    assert r.priority is Priority.NOT_ASSESSED
    assert code in [f.code for f in r.quality_flags]
    assert r.tb_score is None


def test_low_resolution_blocked(engine):
    r = engine.triage(png_bytes(chest_like(100, 100)), "small.png").result
    assert "low_resolution" in [f.code for f in r.quality_flags]


def test_blank_image_blocked(engine):
    r = engine.triage(png_bytes(np.full((300, 300), 0.5)), "blank.png").result
    assert "low_contrast" in [f.code for f in r.quality_flags]


def test_batch_is_sorted_by_priority(engine):
    outs = engine.triage_many([png_bytes(chest_like()), b"bad", png_bytes(chest_like(400, 300))])
    ranks = [o.result.priority.rank for o in outs]
    assert ranks == sorted(ranks)


def test_finding_logit_head(settings):
    settings.explain.enabled = True
    eng = TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(high=0.0, input="finding_logits"),
                       load_defaults=False)
    out = eng.triage(png_bytes(chest_like()), "a.png")
    assert 0 <= out.result.tb_score <= 1
    assert out.heatmap is not None


def test_finding_logit_head_with_wrong_label_order_rejected(settings):
    head = make_head(input="finding_logits", labels=["Nodule", "Effusion", "Pneumothorax"])
    with pytest.raises(ValueError):
        TriageEngine(settings, backbone=FakeBackbone(), tb_head=head, load_defaults=False)


def test_feature_check_blocks_unfamiliar_images(settings):
    import torch

    from xraytarteeb.models import FeatureReference
    from xraytarteeb.preprocess import to_tensor

    bb = FakeBackbone()
    with torch.no_grad():
        ref_feats = np.stack([bb.run(to_tensor(chest_like(300 + 7 * i, 280), 32)[0]).pooled[0].numpy()
                              for i in range(20)])
    ref = FeatureReference.fit(ref_feats, "fake", settings.model.square)
    eng = TriageEngine(settings, backbone=bb, tb_head=make_head(), feature_ref=ref, load_defaults=False)

    ok = eng.triage(png_bytes(chest_like()), "cxr.png").result
    assert "not_chest_xray" not in [f.code for f in ok.quality_flags]

    checker = (np.indices((320, 320)).sum(0) // 40 % 2).astype(float)
    odd = eng.triage(png_bytes(checker), "odd.png").result
    assert odd.priority is Priority.NOT_ASSESSED
    assert [f.code for f in odd.quality_flags] == ["not_chest_xray"]
    assert odd.tb_score is None


def test_feature_ref_json_roundtrip(tmp_path):
    from xraytarteeb.models import FeatureReference

    x = np.random.default_rng(0).normal(size=(50, 8)).astype(np.float32)
    x[:, 0] = 0  # a dead feature must not break the distance
    ref = FeatureReference.fit(x, "fake", "crop")
    assert np.isfinite(ref.distance(x)).all()
    ref.save(tmp_path / "r.json")
    r2 = FeatureReference.load(tmp_path / "r.json")
    assert r2.threshold == pytest.approx(ref.threshold)
    assert np.allclose(r2.distance(x), ref.distance(x))


def test_head_for_other_backbone_rejected(settings):
    with pytest.raises(ValueError):
        TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(backbone="other"), load_defaults=False)


def test_site_calibration_overrides_thresholds(settings, tmp_path):
    cal = {"site": "Test Hospital", "created_at": "2026-11-14T00:00:00", "backbone": "fake",
           "square": settings.model.square, "tb_head_version": "test",
           "tb_head_fingerprint": make_head().fingerprint, "target_sensitivity": 0.9, "tb_threshold": 0.3,
           "tb_urgent_threshold": 0.7, "n_images": 200, "n_positive": 80}
    p = tmp_path / "cal.yaml"
    p.write_text(yaml.safe_dump(cal))
    settings.site_calibration = p
    eng = TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(), load_defaults=False)
    assert (eng.thresholds.tb_high, eng.thresholds.tb_urgent) == (0.3, 0.7)
    assert "Test Hospital" in eng.thresholds.source
    assert eng.model_info().calibration.startswith("Test Hospital")


def test_site_calibration_for_other_head_rejected(settings, tmp_path):
    # same version string, different weights: must still be rejected
    cal = {"site": "X", "created_at": "2026-11-14", "backbone": "fake", "square": settings.model.square,
           "tb_head_version": "test", "tb_head_fingerprint": make_head(high=0.1).fingerprint[::-1],
           "target_sensitivity": 0.9, "tb_threshold": 0.3, "tb_urgent_threshold": 0.7,
           "n_images": 1, "n_positive": 1}
    p = tmp_path / "cal.yaml"
    p.write_text(yaml.safe_dump(cal))
    settings.site_calibration = p
    with pytest.raises(CalibrationMismatchError):
        TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(), load_defaults=False)


@pytest.mark.parametrize("shape,mode", [((300, 200), "pad"), ((200, 300), "pad"), ((300, 200), "crop"),
                                        ((200, 300), "crop")])
def test_heatmap_maps_back_to_image(shape, mode):
    sq, m = to_square(np.zeros(shape, np.float32), mode)
    assert sq.shape[0] == sq.shape[1]
    assert heatmap_to_image(np.ones((7, 7)), m).shape == shape


@pytest.mark.parametrize("inp", ["pooled", "finding_logits"])
def test_tb_head_json_roundtrip(tmp_path, inp):
    from xraytarteeb.models import TBHead

    h = make_head(input=inp)
    h.save(tmp_path / "h.json")
    h2 = TBHead.load(tmp_path / "h.json")
    x = np.random.default_rng(0).normal(size=(4, len(h.coef))).astype(np.float32)
    assert np.allclose(h.score_numpy(x), h2.score_numpy(x))
    assert (h2.input, h2.labels) == (h.input, h.labels)


@pytest.mark.parametrize("data,name", [
    (png_bytes(np.tile(chest_like(1, 400), (1, 13))[:, :5000]), "thin.png"),   # 1 x 5000 px
    (dicom_bytes(chest_like()).replace(b"DICM", b"DICM"), "ok.dcm"),            # control
])
def test_odd_inputs_never_raise(engine, data, name):
    r = engine.triage(data, name).result
    assert r.priority in Priority


def test_dicom_with_zero_window_width_is_assessed(engine):
    import io

    import pydicom

    ds = pydicom.dcmread(io.BytesIO(dicom_bytes(chest_like())))
    ds.WindowCenter, ds.WindowWidth = 2048, 0
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    r = engine.triage(buf.getvalue(), "w0.dcm").result
    assert "decode_error" not in [f.code for f in r.quality_flags]


def test_missing_file_is_not_assessed(engine, tmp_path):
    r = engine.triage(tmp_path / "nope.png").result
    assert r.priority is Priority.NOT_ASSESSED and r.quality_flags[0].code == "decode_error"
    assert str(tmp_path) not in r.quality_flags[0].message


def test_general_mode_recorded_on_results(settings):
    settings.triage.mode = "general"
    eng = TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(), load_defaults=False)
    r = eng.triage(png_bytes(chest_like()), "a.png").result
    assert r.mode == "general"
    assert r.priority in (Priority.URGENT, Priority.HIGH, Priority.ABNORMAL, Priority.ROUTINE)
    bad = eng.triage(b"x", "b.png").result
    assert bad.mode == "general" and bad.priority is Priority.NOT_ASSESSED
