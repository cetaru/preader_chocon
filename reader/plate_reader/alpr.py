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
    bottom: int = 0  # plate box bottom edge in full-frame pixels (lower = bigger y)


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def validate_argentine_plate(text: str) -> bool:
    return bool(MERCOSUR_RE.match(text) or LEGACY_RE.match(text))


# Characters the OCR confuses between letters and digits, by the kind of slot
# they fall in. Used only to repair reads that are one or two such swaps away
# from a valid Argentine plate.
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "Z": "2",
            "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
FORMAT_SLOTS = {7: "LLDDDLL", 6: "LLLDDD"}  # Mercosur, legacy
MAX_FORMAT_FIXES = 2
MIN_FORMAT_FIX_CONFIDENCE = 0.8  # below this the "plate" may be a sticker or sign


def fix_plate_format(text: str, confidence: float) -> "str | None":
    """Return `text` repaired to an Argentine format, or None if it can't be.

    Only letter/digit look-alike swaps in the wrong kind of slot are fixed, at
    most MAX_FORMAT_FIXES of them, and only for confident reads.
    """
    slots = FORMAT_SLOTS.get(len(text))
    if not slots or confidence < MIN_FORMAT_FIX_CONFIDENCE:
        return None
    out, fixes = [], 0
    for ch, slot in zip(text, slots):
        if slot == "L" and ch.isdigit():
            ch, fixes = TO_LETTER.get(ch), fixes + 1
        elif slot == "D" and ch.isalpha():
            ch, fixes = TO_DIGIT.get(ch), fixes + 1
        if ch is None or fixes > MAX_FORMAT_FIXES:
            return None
        out.append(ch)
    fixed = "".join(out)
    return fixed if fixes and validate_argentine_plate(fixed) else None


# Plate box shape limits (width / height and height in pixels). Real plates
# measured 1.7-3.5 wide per unit of height and under ~60 px tall; signs and
# the booth on cam-60 came out as tall narrow boxes.
MIN_PLATE_ASPECT = 1.4
MAX_PLATE_ASPECT = 5.0
MAX_PLATE_HEIGHT = 150


def plausible_plate_box(width: float, height: float) -> bool:
    if height <= 0:
        return False
    return MIN_PLATE_ASPECT <= width / height <= MAX_PLATE_ASPECT and height <= MAX_PLATE_HEIGHT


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

        y_offset = 0
        if roi is not None:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = roi
            y_offset = int(y1 * h)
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
            width, height = box.x2 - box.x1, box.y2 - box.y1
            if not plausible_plate_box(width, height):
                log.info("Discarding %s: box %dx%d px is not plate-shaped", plate, width, height)
                continue
            valid = validate_argentine_plate(plate)
            if not valid:
                fixed = fix_plate_format(plate, confidence)
                if fixed:
                    log.info("Format fix %s -> %s (%.2f)", plate, fixed, confidence)
                    plate, valid = fixed, True
            reads.append(
                PlateRead(
                    plate=plate,
                    confidence=confidence,
                    valid=valid,
                    height=int(height),
                    bottom=int(box.y2 + y_offset),
                )
            )
        reads.sort(key=lambda r: r.confidence, reverse=True)
        return reads


def plate_direction(heights: list) -> str:
    """Direction of travel relative to the camera from plate heights over time.

    "acerca" if the plate grows (vehicle approaching), "aleja" if it shrinks,
    "quieto" if it barely changes, "" with too few frames to tell.
    """
    heights = [h for h in heights if h > 0]
    if len(heights) < 3:
        return ""
    third = max(1, len(heights) // 3)
    first = sum(heights[:third]) / third
    last = sum(heights[-third:]) / third
    if last >= first * 1.15:
        return "acerca"
    if last <= first / 1.15:
        return "aleja"
    return "quieto"


DIR_GROWTH = 1.15   # plate this much bigger/smaller = moving
DIR_SHIFT = 0.3     # bottom edge moved this many plate heights = moving


def plate_direction_v2(samples: list, burst: int) -> str:
    """Direction from plate size AND vertical position, usable with 2 frames.

    `samples` = one (height, bottom) per analysed frame in time order, with
    height 0 where the plate was not seen; the first `burst` are the event's
    burst, the rest follow-up shots. An approaching vehicle grows and moves
    down the image; a receding one shrinks and moves up. With a single
    sighting, a plate that only shows up at the end of the burst was too far
    before (approaching) and one seen only at the start then lost is leaving.
    Returns "acerca", "aleja", "quieto" or "" when it cannot tell, and ""
    when size and position disagree.
    """
    seen = [(i, h, b) for i, (h, b) in enumerate(samples) if h > 0]
    if not seen:
        return ""
    if len(seen) == 1:
        i = seen[0][0]
        if burst >= 3 and i == burst - 1 and len(samples) == burst:
            return "acerca"
        if burst >= 3 and i == 0 and all(h == 0 for h, _ in samples[1:]):
            return "aleja"
        return ""
    (_, h0, b0), (_, h1, b1) = seen[0], seen[-1]
    votes = set()
    if h1 >= h0 * DIR_GROWTH:
        votes.add("acerca")
    elif h1 <= h0 / DIR_GROWTH:
        votes.add("aleja")
    shift = (b1 - b0) / max(1, (h0 + h1) / 2)  # in plate heights
    if shift > DIR_SHIFT:
        votes.add("acerca")
    elif shift < -DIR_SHIFT:
        votes.add("aleja")
    if len(votes) > 1:
        return ""
    return votes.pop() if votes else "quieto"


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
