"""DICOM C-STORE receiver: PACS or X-ray units route chest films here.

Each received image is written to a spool folder before it is acknowledged,
then processed on a worker thread, so a slow model never stalls the sending
device and nothing acknowledged is lost if the service stops. Spooled files
left from a previous run are processed on start-up. Only CR and DX storage
classes are accepted.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from pathlib import Path

from ..service import TriageService

log = logging.getLogger(__name__)

SUCCESS, OUT_OF_RESOURCES, CANNOT_STORE = 0x0000, 0xA700, 0xC000
MAX_PENDING = 1000


def serve_dicom(service: TriageService, ae_title: str = "XRAYTARTEEB", host: str = "0.0.0.0", port: int = 11112):
    from pydicom.uid import (
        ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless, JPEGLosslessSV1,
    )
    from pynetdicom import AE, evt
    from pynetdicom.sop_class import (
        ComputedRadiographyImageStorage,
        DigitalXRayImageStorageForPresentation,
        DigitalXRayImageStorageForProcessing,
        Verification,
    )

    spool = Path(service.settings.data_dir) / "dicom_spool"
    spool.mkdir(parents=True, exist_ok=True)
    jobs: queue.Queue[Path | None] = queue.Queue()
    for leftover in sorted(spool.glob("*.dcm")):
        jobs.put(leftover)
        log.info("re-queued a spooled study from a previous run")

    def worker():
        while (path := jobs.get()) is not None:
            try:
                out = service.process(path.read_bytes(), filename=None, channel="dicom")
                log.info("triaged result %s priority=%s", out.result.result_id, out.result.priority.value)
                path.unlink(missing_ok=True)
            except Exception as e:  # noqa: BLE001 - keep the spooled file for the next start
                log.error("failed to process a received image (kept in spool): %s", type(e).__name__)
            finally:
                jobs.task_done()

    def on_store(event):
        if jobs.qsize() >= MAX_PENDING:
            return OUT_OF_RESOURCES  # the sender will retry later
        path = spool / f"{uuid.uuid4().hex}.dcm"
        tmp = path.with_suffix(".part")
        try:
            # encoded_dataset() writes the received bytes as a DICOM file without re-encoding
            tmp.write_bytes(event.encoded_dataset())
            tmp.replace(path)
        except Exception as e:  # noqa: BLE001
            log.error("could not spool a received image: %s", type(e).__name__)
            tmp.unlink(missing_ok=True)
            return CANNOT_STORE
        jobs.put(path)
        return SUCCESS

    syntaxes = [ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEGLosslessSV1, JPEG2000Lossless]
    ae = AE(ae_title=ae_title)
    for cls in (ComputedRadiographyImageStorage, DigitalXRayImageStorageForPresentation,
                DigitalXRayImageStorageForProcessing):
        ae.add_supported_context(cls, syntaxes)
    ae.add_supported_context(Verification)

    threading.Thread(target=worker, daemon=True, name="xrt-dicom-worker").start()
    log.info("DICOM listener %s on %s:%d", ae_title, host, port)
    ae.start_server((host, port), block=True, evt_handlers=[(evt.EVT_C_STORE, on_store)])
