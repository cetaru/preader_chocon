"""Suppress repeated reads of the same plate, tolerating small OCR variations.

A vehicle that stops at the gate triggers many events, and the OCR may read the
same plate slightly differently each time (AG082VK / AG082VM). Two reads on the
same camera count as the same plate when:
  - they are identical, or
  - they differ by one character (substitution, insertion or deletion), or
  - they differ by two characters and at least one read is low-confidence (< 0.8).
Plates shorter than 5 characters only match exactly. Every duplicate refreshes
the entry, so a vehicle that keeps being read stays suppressed.
"""

LOW_CONFIDENCE = 0.8
MIN_FUZZY_LENGTH = 5


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (strings here are at most ~8 characters)."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def is_same_plate(a: str, conf_a: float, b: str, conf_b: float) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < MIN_FUZZY_LENGTH:
        return False
    d = edit_distance(a, b)
    return d <= 1 or (d == 2 and min(conf_a, conf_b) < LOW_CONFIDENCE)


class PlateDeduper:
    def __init__(self, window_seconds: float):
        self.window = window_seconds
        self._seen = {}  # camera -> list of [plate, confidence, last_seen]

    def find_duplicate(self, camera: str, plate: str, confidence: float, now: float):
        """Return the already-saved plate this read duplicates, or None.

        A duplicate refreshes the matched entry's timestamp.
        """
        entries = [e for e in self._seen.get(camera, []) if now - e[2] < self.window]
        self._seen[camera] = entries
        for entry in entries:
            if is_same_plate(entry[0], entry[1], plate, confidence):
                entry[2] = now
                return entry[0]
        return None

    def add(self, camera: str, plate: str, confidence: float, now: float):
        self._seen.setdefault(camera, []).append([plate, confidence, now])
