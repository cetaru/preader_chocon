"""License plate recognition using fast-alpr, with Argentine plate validation."""

import logging
import re
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

# Argentine formats: Mercosur (AB123CD) and legacy (ABC123).
MERCOSUR_RE = re.compile(r"^[A-Z]{2}\d{3}[A-Z]{2}$")
LEGACY_RE = re.compile(r"^[A-Z]{3}\d{3}$")


@dataclass
class PlateRead:
    plate: str
    confidence: float
    valid: bool


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def validate_argentine_plate(text: str) -> bool:
    return bool(MERCOSUR_RE.match(text) or LEGACY_RE.match(text))


class PlateRecognizer:
    """Wrapper around fast_alpr.ALPR. Models are downloaded on first use."""

    def __init__(self, config):
        # Imported lazily: fast_alpr pulls onnxruntime + opencv, which takes
        # a moment and is not needed for config validation or queue retries.
        from fast_alpr import ALPR

        self.config = config
        log.info(
            "Loading ALPR models (detector=%s, ocr=%s)...",
            config.detector_model, config.ocr_model,
        )
        self.alpr = ALPR(
            detector_model=config.detector_model,
            ocr_model=config.ocr_model,
        )
        log.info("ALPR models loaded")

    def read_plates(self, jpeg_bytes: bytes) -> list:
        """Run ALPR on a JPEG image, returning plate reads sorted by confidence."""
        import cv2

        img_array = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            log.error("Could not decode JPEG image")
            return []

        results = self.alpr.predict(frame)
        reads = []
        for result in results:
            ocr = result.ocr
            if ocr is None or not ocr.text:
                continue
            plate = normalize_plate(ocr.text)
            if not plate:
                continue
            # confidence may be a per-character list depending on the OCR model
            raw_conf = ocr.confidence
            confidence = float(np.mean(raw_conf)) if isinstance(raw_conf, (list, tuple, np.ndarray)) else float(raw_conf)
            if confidence < self.config.min_confidence:
                log.info("Discarding low-confidence read %s (%.2f)", plate, confidence)
                continue
            reads.append(
                PlateRead(
                    plate=plate,
                    confidence=confidence,
                    valid=validate_argentine_plate(plate),
                )
            )
        reads.sort(key=lambda r: r.confidence, reverse=True)
        return reads
