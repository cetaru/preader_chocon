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
    height: int = 0  # plate box height in pixels (bigger = closer to the camera)


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def validate_argentine_plate(text: str) -> bool:
    return bool(MERCOSUR_RE.match(text) or LEGACY_RE.match(text))


class PlateRecognizer:
    """Wrapper around fast_alpr.ALPR. Models are downloaded on first use."""

    def __init__(self, config):
        # Imported lazily: fast_alpr pulls onnxruntime + opencv, which takes
        # a moment and is not needed for config validation or queue retries.
        import onnxruntime as ort
        from fast_alpr import ALPR

        self.config = config
        threads = getattr(config, "threads", 0)
        log.info(
            "Loading ALPR models (detector=%s, ocr=%s, threads=%s)...",
            config.detector_model, config.ocr_model, threads or "auto",
        )

        def session_options():
            opts = ort.SessionOptions()
            if threads:
                opts.intra_op_num_threads = threads
                opts.inter_op_num_threads = 1
            return opts

        self.alpr = ALPR(
            detector_model=config.detector_model,
            ocr_model=config.ocr_model,
            detector_sess_options=session_options(),
            ocr_sess_options=session_options(),
        )
        log.info("ALPR models loaded")

    def read_plates(self, jpeg_bytes: bytes, roi: "tuple | None" = None) -> list:
        """Run ALPR on a JPEG image, returning plate reads sorted by confidence.

        `roi` = (x1, y1, x2, y2) fractions of the frame; only that area is analysed,
        so the detector sees the plate at a higher effective resolution.
        """
        import cv2

        img_array = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            log.error("Could not decode JPEG image")
            return []

        if roi is not None:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = roi
            frame = frame[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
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
            box = result.detection.bounding_box
            reads.append(
                PlateRead(
                    plate=plate,
                    confidence=confidence,
                    valid=validate_argentine_plate(plate),
                    height=int(box.y2 - box.y1),
                )
            )
        reads.sort(key=lambda r: r.confidence, reverse=True)
        return reads


SAME_VEHICLE_MAX_EDITS = 2  # reads this close to the best one belong to the same plate


def _edit_distance(a: str, b: str) -> int:
    from .dedup import edit_distance
    return edit_distance(a, b)


def select_best_reads(frame_reads: list) -> list:
    """Merge reads from several frames of one event into the final result.

    `frame_reads` is a list of (frame_index, [PlateRead, ...]). Returns at most
    one (frame_index, PlateRead). The event is treated as one vehicle:

    1. the anchor is the best read (Argentine format first, then confidence);
    2. reads within SAME_VEHICLE_MAX_EDITS of it are OCR variants of that plate
       and are voted character by character, weighted by confidence (the vote
       wins only if it is a valid plate, or the anchor is not);
    3. the returned frame is the one where that plate looks biggest, so the
       stored photo shows the vehicle as close as it got.
    """
    anchor = None
    for idx, reads in frame_reads:
        for read in reads:
            if anchor is None or (read.valid, read.confidence) > (anchor.valid, anchor.confidence):
                anchor = read
    if anchor is None:
        return []
    group = [(idx, r) for idx, reads in frame_reads for r in reads
             if _edit_distance(r.plate, anchor.plate) <= SAME_VEHICLE_MAX_EDITS]

    text = anchor.plate
    same_len = [r for _, r in group if len(r.plate) == len(anchor.plate)]
    if len(same_len) >= 3:  # with 1-2 reads the vote just returns the anchor
        voted = ""
        for pos in range(len(anchor.plate)):
            weight = {}
            for r in same_len:
                weight[r.plate[pos]] = weight.get(r.plate[pos], 0.0) + r.confidence
            voted += max(weight, key=weight.get)
        if validate_argentine_plate(voted) or not anchor.valid:
            text = voted
    exact = [r.confidence for _, r in group if r.plate == text]
    confidence = max(exact) if exact else sum(r.confidence for _, r in group) / len(group)
    idx, biggest = max(group, key=lambda g: (g[1].height, g[1].confidence))
    return [(idx, PlateRead(plate=text, confidence=confidence,
                            valid=validate_argentine_plate(text), height=biggest.height))]
