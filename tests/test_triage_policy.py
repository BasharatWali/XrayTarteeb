import pytest

from xraytarteeb.schemas import Priority, QualityFlag
from xraytarteeb.triage import Thresholds, TriagePolicy


def policy(**kw):
    th = dict(tb_high=0.5, tb_urgent=0.9, abnormality=0.75, finding_flag=0.75, critical=0.85,
              critical_findings=["Pneumothorax"], abnormality_findings=["Effusion", "Pneumothorax", "Nodule"])
    th.update(kw)
    return TriagePolicy(Thresholds(**th))


LOW = {"Effusion": 0.2, "Pneumothorax": 0.1, "Nodule": 0.3}


def test_priority_order_never_puts_unassessed_below_routine():
    ranks = sorted(Priority, key=lambda p: p.rank)
    assert ranks == [Priority.URGENT, Priority.HIGH, Priority.NOT_ASSESSED, Priority.ABNORMAL, Priority.ROUTINE]


def test_blocking_flag_withholds_scores():
    flag = QualityFlag(code="lateral_view", message="lateral", blocking=True)
    d = policy().decide(0.99, LOW, [flag])
    assert d.priority is Priority.NOT_ASSESSED
    assert d.rank_score is None and d.findings == []


def test_non_blocking_flag_does_not_block():
    flag = QualityFlag(code="ap_view", message="AP", blocking=False)
    assert policy().decide(0.6, LOW, [flag]).priority is Priority.HIGH


def test_tb_urgent_and_high():
    assert policy().decide(0.95, LOW, []).priority is Priority.URGENT
    assert policy().decide(0.6, LOW, []).priority is Priority.HIGH
    assert policy().decide(0.4, LOW, []).priority is Priority.ROUTINE


def test_critical_finding_is_urgent_even_with_low_tb():
    d = policy().decide(0.1, {**LOW, "Pneumothorax": 0.9}, [])
    assert d.priority is Priority.URGENT
    assert any("Pneumothorax" in r for r in d.reasons)


def test_abnormality_raises_to_high():
    d = policy().decide(0.1, {**LOW, "Effusion": 0.8}, [])
    assert d.priority is Priority.HIGH
    assert d.abnormality_score == pytest.approx(0.8)
    assert [f.label for f in d.findings if f.flagged] == ["Effusion"]


def test_routine_is_never_called_normal():
    d = policy().decide(0.1, LOW, [])
    assert d.priority is Priority.ROUTINE
    assert any("not a normal result" in r for r in d.reasons)


def test_abnormality_only_mode_without_tb_head():
    p = policy(tb_high=None, tb_urgent=None)
    assert p.decide(None, {**LOW, "Effusion": 0.8}, []).priority is Priority.HIGH
    assert p.decide(None, LOW, []).priority is Priority.ROUTINE


def test_inconsistent_thresholds_rejected():
    with pytest.raises(ValueError):
        policy(tb_high=0.8, tb_urgent=0.5)


# ---- general mode -------------------------------------------------------------------------

TIERS = {"Pneumothorax": "critical", "Effusion": "urgent", "Nodule": "non_urgent", "Fracture": "ignore"}


def general(**kw):
    return policy(mode="general", urgency_tiers=TIERS, **kw)


QUIET = {"Pneumothorax": 0.1, "Effusion": 0.2, "Nodule": 0.3, "Fracture": 0.2}


@pytest.mark.parametrize("scores,expected", [
    ({**QUIET, "Pneumothorax": 0.9}, Priority.URGENT),
    ({**QUIET, "Effusion": 0.8}, Priority.HIGH),
    ({**QUIET, "Nodule": 0.8}, Priority.ABNORMAL),
    ({**QUIET, "Fracture": 0.99}, Priority.ROUTINE),  # ignored tier never moves a film up
    (QUIET, Priority.ROUTINE),
])
def test_general_mode_tiers(scores, expected):
    d = general().decide(0.1, scores, [])
    assert d.priority is expected
    if expected is not Priority.ROUTINE:
        assert any("draft mapping" in r for r in d.reasons)


def test_general_mode_keeps_tb_as_urgent_or_high():
    assert general().decide(0.95, QUIET, []).priority is Priority.URGENT
    assert general().decide(0.6, QUIET, []).priority is Priority.HIGH


def test_general_mode_blocking_flag_still_not_assessed():
    flag = QualityFlag(code="lateral_view", message="lateral", blocking=True)
    assert general().decide(0.99, {**QUIET, "Pneumothorax": 0.99}, [flag]).priority is Priority.NOT_ASSESSED


def test_general_mode_ranks_within_tier_by_triggering_finding():
    a = general().decide(0.1, {**QUIET, "Effusion": 0.95}, [])
    b = general().decide(0.1, {**QUIET, "Effusion": 0.80}, [])
    assert a.priority is b.priority is Priority.HIGH and a.rank_score > b.rank_score


def test_tb_mode_unchanged_by_tiers():
    # the same scores in TB mode follow the original rules (no ABNORMAL level)
    d = policy().decide(0.1, {"Effusion": 0.2, "Pneumothorax": 0.1, "Nodule": 0.8}, [])
    assert d.priority is Priority.HIGH


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        policy(mode="severity")
