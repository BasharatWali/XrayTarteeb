"""FHIR R4 output: an Observation with the AI scores and a Task carrying the
reading priority, linked to the imaging study by its DICOM Study Instance UID.

The bundle carries no patient resource. The receiving system already knows the
patient from the study/accession it ordered.
"""

from __future__ import annotations

import uuid

from ..schemas import Priority, TriageResult

CODE_SYSTEM = "urn:xraytarteeb:codes"

# FHIR request-priority order: routine < urgent < asap < stat
TASK_PRIORITY = {
    Priority.URGENT: "stat",
    Priority.HIGH: "asap",
    Priority.NOT_ASSESSED: "urgent",
    Priority.ABNORMAL: "routine",
    Priority.ROUTINE: "routine",
}


def _study_ref(r: TriageResult) -> dict | None:
    uid = r.study.study_instance_uid
    if not uid:
        return None
    return {"type": "ImagingStudy", "identifier": {"system": "urn:dicom:uid", "value": f"urn:oid:{uid}"}}


def _quantity_component(code: str, display: str, value: float) -> dict:
    return {
        "code": {"coding": [{"system": CODE_SYSTEM, "code": code, "display": display}]},
        "valueQuantity": {"value": value, "unit": "score", "system": "http://unitsofmeasure.org", "code": "1"},
    }


def to_observation(r: TriageResult) -> dict:
    components = []
    if r.tb_score is not None:
        components.append(_quantity_component("tb-score", "AI TB triage score", r.tb_score))
    if r.abnormality_score is not None:
        components.append(_quantity_component("abnormality-score", "AI abnormality score", r.abnormality_score))
    for f in r.flagged_findings:
        components.append(_quantity_component(f"finding-{f.label.lower().replace(' ', '-')}", f.label, f.score))

    obs = {
        "resourceType": "Observation",
        "id": r.result_id,
        "status": "preliminary",
        "category": [{"coding": [{
            "system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "imaging"}]}],
        "code": {
            "coding": [{"system": CODE_SYSTEM, "code": "cxr-ai-triage", "display": "AI chest X-ray triage"}],
            "text": "AI chest X-ray triage (not a diagnosis)",
        },
        "effectiveDateTime": r.created_at.isoformat(),
        "valueCodeableConcept": {
            "coding": [{"system": CODE_SYSTEM, "code": f"priority-{r.priority.value}"}],
            "text": r.priority.value,
        },
        "component": components,
        "device": {"display": f"XrayTarteeb {r.model.package_version} ({r.model.backbone}, "
                              f"{r.model.tb_head or 'no TB head'}, {r.model.calibration})"},
        "note": [{"text": r.disclaimer}, *({"text": reason} for reason in r.reasons)],
    }
    if ref := _study_ref(r):
        obs["derivedFrom"] = [ref]
    if r.study.subject_ref:
        obs["subject"] = {"identifier": {"system": "urn:xraytarteeb:pseudonym", "value": r.study.subject_ref}}
    return obs


def to_task(r: TriageResult, observation_id: str) -> dict:
    task = {
        "resourceType": "Task",
        "id": uuid.uuid5(uuid.NAMESPACE_URL, f"task:{r.result_id}").hex,
        "status": "requested",
        "intent": "order",
        "priority": TASK_PRIORITY[r.priority],
        "code": {"text": "Radiologist read of chest X-ray"},
        "authoredOn": r.created_at.isoformat(),
        "reasonReference": {"reference": f"Observation/{observation_id}"},
    }
    if ref := _study_ref(r):
        task["focus"] = ref
    if r.study.accession_number:
        task["groupIdentifier"] = {"type": {"text": "Accession number"}, "value": r.study.accession_number}
    return task


def to_bundle(r: TriageResult, transaction: bool = False) -> dict:
    obs = to_observation(r)
    task = to_task(r, obs["id"])
    entries = []
    for res in (obs, task):
        e = {"fullUrl": f"urn:uuid:{res['id']}", "resource": res}
        if transaction:
            e["request"] = {"method": "PUT", "url": f"{res['resourceType']}/{res['id']}"}
        entries.append(e)
    return {"resourceType": "Bundle", "type": "transaction" if transaction else "collection", "entry": entries}
