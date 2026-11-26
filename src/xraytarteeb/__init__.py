"""XrayTarteeb: on-premise chest X-ray triage (TB and other abnormalities).

Triage aid only. It reorders the reading queue and never makes a diagnosis.
"""

__version__ = "0.1.0"

_LAZY = {
    "Settings": "xraytarteeb.config",
    "TriageEngine": "xraytarteeb.engine",
    "TriageOutput": "xraytarteeb.engine",
    "TriageService": "xraytarteeb.service",
    "TriageResult": "xraytarteeb.schemas",
    "Priority": "xraytarteeb.schemas",
}


def __getattr__(name):  # keep `import xraytarteeb` light; torch loads on first use
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(name)


__all__ = ["__version__", *_LAZY]
