"""Event sinks: where a finished result is announced to the rest of the system.

By default sinks may only target loopback or private-network addresses, so a
typo in the config cannot send results to an outside server. The address is
re-checked on every send, environment proxies are ignored and redirects are
refused, so DNS changes, proxies or redirects cannot route results elsewhere.
Exported results drop the source file name (it can contain a patient name)
unless privacy.export_source_names is true.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from ..config import SinkConfig
from ..schemas import TriageResult
from .fhir import to_bundle

log = logging.getLogger(__name__)


class RemoteSinkBlockedError(ValueError):
    pass


class ResultSink(Protocol):
    def emit(self, result: TriageResult) -> None: ...


def is_local_url(url: str) -> bool:
    host = urlparse(url).hostname
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    addrs = {ipaddress.ip_address(i[4][0]) for i in infos}
    return all(a.is_private or a.is_loopback or a.is_link_local for a in addrs)


def for_export(result: TriageResult, include_source_name: bool = False) -> TriageResult:
    if include_source_name or result.study.source_name is None:
        return result
    return result.model_copy(update={"study": result.study.model_copy(update={"source_name": None})})


class JsonlSink:
    def __init__(self, path: Path, include_source_name: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.include_source_name = include_source_name
        self._lock = threading.Lock()

    def emit(self, result: TriageResult) -> None:
        line = for_export(result, self.include_source_name).model_dump_json()
        with self._lock, open(self.path, "a") as fh:
            fh.write(line + "\n")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirects are not followed by XrayTarteeb sinks",
                                     headers, fp)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


class _HttpSink:
    content_type = "application/json"

    def __init__(self, url: str, headers: dict[str, str], timeout_s: float, allow_remote: bool,
                 include_source_name: bool = False):
        self.url, self.headers, self.timeout = url, headers, timeout_s
        self.allow_remote, self.include_source_name = allow_remote, include_source_name
        self._check()

    def _check(self) -> None:
        if not self.allow_remote and not is_local_url(self.url):
            raise RemoteSinkBlockedError(
                f"Sink URL {self.url} does not resolve to a private or loopback address. "
                "Set privacy.allow_remote_sinks: true only if this is intended."
            )

    def _post(self, url: str, body: dict) -> None:
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": self.content_type, **self.headers},
        )
        try:
            self._check()  # DNS may have changed since start-up
            with _OPENER.open(req, timeout=self.timeout) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001 - a sink failure must not lose the result
            log.error("sink %s failed: %s", type(self).__name__, type(e).__name__)

    def _export(self, result: TriageResult) -> TriageResult:
        return for_export(result, self.include_source_name)


class WebhookSink(_HttpSink):
    def emit(self, result: TriageResult) -> None:
        payload = self._export(result).model_dump(mode="json")
        self._post(self.url, {"event": "xraytarteeb.triage.completed", "result": payload})


class FhirSink(_HttpSink):
    content_type = "application/fhir+json"

    def emit(self, result: TriageResult) -> None:
        self._post(self.url.rstrip("/"), to_bundle(self._export(result), transaction=True))


def build_sinks(configs: list[SinkConfig], data_dir: Path, allow_remote: bool,
                include_source_names: bool = False) -> list[ResultSink]:
    sinks: list[ResultSink] = []
    for c in configs:
        if c.kind == "jsonl":
            sinks.append(JsonlSink(c.path or data_dir / "events.jsonl", include_source_names))
        elif c.kind == "webhook":
            sinks.append(WebhookSink(c.url, c.headers, c.timeout_s, allow_remote, include_source_names))
        elif c.kind == "fhir":
            sinks.append(FhirSink(c.url, c.headers, c.timeout_s, allow_remote, include_source_names))
    return sinks
