"""Compare trigger/reading strategies on the sequences recorded by shadow mode.

For every sequence in shadow/<camera>/<YYYYmmdd-HHMMSS>/ it runs:

  real   What the live service actually read (shadow/<camera>/baseline.jsonl).
  A      The current flow, simulated on the recorded frames: on each event
         (respecting the cooldown) 4 frames over ~1.2 s, best single read.
  B      Tracking: every recorded frame (or --fps), reads grouped per vehicle
         and voted character by character.
  B+fmt  B, with the vote constrained to the Argentine formats (AB123CD / ABC123):
         a digit where a letter must go is mapped (0->O, 8->B, 5->S...) and back.
  C+fmt  Local motion zone: only frames where a moving blob is inside the ROI,
         cropped around the blob (higher effective resolution), voted as B+fmt.

For B, B+fmt and C+fmt each vehicle also gets a direction relative to the
camera: "acerca" (plate grows over the sequence: front plate, approaching),
"aleja" (shrinks: rear plate, moving away), "quieto" or "?" (too few reads).
Both cameras see traffic in both directions; they sit back to back on the same
gate, so direction maps to movement (--entering, default: a car approaching
cam-60 or moving away from cam-50 is entering the property). A car may wait
minutes for the guard before crossing, hence the default 10-minute window;
reads from the two cameras that disagree on the movement are never linked.

Cross-camera vote: vehicles from different cameras whose plates are within 2
edits are taken as the same passage when the gap between the last read on one
camera and the first on the other is at most --cross-window seconds; all their
reads are then voted together (with +fmt). The summary lists the passages whose
combined plate differs from a camera's own, whether both cameras agree on the
movement, and the distribution of gaps (to tune the window).

There is no ground truth, so the report counts valid plates per strategy and
the HTML report (--html) shows each plate's best crop to check by eye.

ALPR results are cached per sequence (replay_cache.json), so reruns are fast.
The script runs at low priority with few threads so the live service keeps up.

Usage (on the Pi, from /opt/plate/reader):
    sudo -u plate ./venv/bin/python tools/replay_shadow.py --html /tmp/replay.html
    ... --since 20261208 --hours 8-20 --camera cam-50 --threads 2
"""

import argparse
import base64
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plate_reader.alpr import normalize_plate, validate_argentine_plate  # noqa: E402
from plate_reader.dedup import edit_distance, is_same_plate  # noqa: E402

CACHE_VERSION = 1
BURST_COUNT = 4
BURST_SPAN = 1.2          # seconds covered by the current flow's burst
EARLY_EXIT = 0.9          # current flow stops a burst at a valid read this good
MIN_CONF = 0.4            # current flow's min_confidence
CLUSTER_DISTANCE = 2      # reads within this edit distance belong to one vehicle

# Positional confusions used by +fmt (OCR swaps between look-alike characters).
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "J": "1",
            "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
FORMATS = {7: "LLDDDLL", 6: "LLLDDD"}  # Mercosur, legacy


# -- ALPR with caching -----------------------------------------------------

class Reader:
    def __init__(self, threads: int):
        import onnxruntime as ort
        from fast_alpr import ALPR

        def opts():
            o = ort.SessionOptions()
            o.intra_op_num_threads = threads
            o.inter_op_num_threads = 1
            return o

        self.alpr = ALPR(
            detector_model="yolo-v9-t-384-license-plate-end2end",
            ocr_model="global-plates-mobile-vit-v2-model",
            detector_sess_options=opts(), ocr_sess_options=opts(),
        )
        self.calls = 0
        self.seconds = 0.0

    def read(self, image, offset=(0, 0)) -> list:
        t = time.time()
        results = self.alpr.predict(image)
        self.calls += 1
        self.seconds += time.time() - t
        reads = []
        for r in results:
            if r.ocr is None or not r.ocr.text:
                continue
            text = normalize_plate(r.ocr.text)
            if not text:
                continue
            raw = r.ocr.confidence
            chars = [float(c) for c in raw] if isinstance(raw, (list, tuple, np.ndarray)) else [float(raw)] * len(text)
            chars = (chars + [chars[-1]] * len(text))[:len(text)] if chars else [0.0] * len(text)
            b = r.detection.bounding_box
            reads.append({
                "text": text, "conf": float(np.mean(chars)), "chars": [round(c, 3) for c in chars],
                "box": [int(b.x1) + offset[0], int(b.y1) + offset[1],
                        int(b.x2) + offset[0], int(b.y2) + offset[1]],
            })
        return reads


def roi_crop(img, roi):
    if not roi:
        return img, (0, 0)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = roi
    X1, Y1 = int(x1 * w), int(y1 * h)
    return img[Y1:int(y2 * h), X1:int(x2 * w)], (X1, Y1)


def motion_boxes(seq_dir: Path, files: list, roi) -> dict:
    """Largest moving blob per frame (full-res box) against the sequence's median background."""
    small = {}
    for f in files:
        g = cv2.imread(str(seq_dir / f), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if g is not None:
            small[f] = cv2.GaussianBlur(g, (5, 5), 0)
    if len(small) < 5:
        return {}
    sample = list(small.values())[:: max(1, len(small) // 30)]
    bg = np.median(np.stack(sample), axis=0).astype(np.uint8)
    h, w = bg.shape
    zone = np.zeros_like(bg)
    x1, y1, x2, y2 = roi or (0, 0, 1, 1)
    zone[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 1
    min_area = 0.004 * h * w
    out = {}
    for f, g in small.items():
        m = ((cv2.absdiff(g, bg) > 30) & (zone > 0)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.dilate(m, np.ones((7, 7), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, bw, bh = (int(v) * 4 for v in stats[i, :4])
        pad = int(0.2 * max(bw, bh))
        out[f] = [max(0, x - pad), max(0, y - pad), min(4 * w, x + bw + pad), min(4 * h, y + bh + pad)]
    return out


def analyse_sequence(seq_dir: Path, meta: dict, get_reader, roi) -> dict:
    """Run (or load from cache) ALPR on every frame, in ROI mode and blob mode."""
    cache_file = seq_dir / "replay_cache.json"
    key = json.dumps({"v": CACHE_VERSION, "roi": roi})
    if cache_file.exists():
        cache = json.loads(cache_file.read_text())
        if cache.get("key") == key:
            return cache
    reader = get_reader()
    files = [fr["file"] for fr in meta["frames"]]
    cache = {"key": key, "roi": {}, "blob": {}, "boxes": {}}
    for f in files:
        img = cv2.imread(str(seq_dir / f))
        if img is None:
            continue
        crop, off = roi_crop(img, roi)
        cache["roi"][f] = reader.read(crop, off)
    cache["boxes"] = motion_boxes(seq_dir, files, roi)
    for f, (x1, y1, x2, y2) in cache["boxes"].items():
        img = cv2.imread(str(seq_dir / f))
        if img is not None:
            cache["blob"][f] = reader.read(img[y1:y2, x1:x2], (x1, y1))
    cache_file.write_text(json.dumps(cache))
    return cache


# -- strategies --------------------------------------------------------------

def strategy_current(meta: dict, reads_by_file: dict, cooldown: float) -> list:
    """Simulate today's flow: per triggered event, best read of a 4-frame burst."""
    frames = meta["frames"]
    found = []
    last = -1e9
    for ev in meta["events"]:
        if ev["t"] - last < cooldown:
            continue
        last = ev["t"]
        burst = [fr for fr in frames if ev["t"] - 0.15 <= fr["t"] <= ev["t"] + BURST_SPAN][:BURST_COUNT]
        best = None
        for fr in burst:
            reads = [r for r in reads_by_file.get(fr["file"], []) if r["conf"] >= MIN_CONF]
            for r in reads:
                r = {**r, "valid": validate_argentine_plate(r["text"]), "file": fr["file"]}
                if best is None or (r["valid"], r["conf"]) > (best["valid"], best["conf"]):
                    best = r
            if any(validate_argentine_plate(r["text"]) and r["conf"] >= EARLY_EXIT for r in reads):
                break
        if best and not any(is_same_plate(p["plate"], p["conf"], best["text"], best["conf"]) for p in found):
            found.append({"plate": best["text"], "conf": best["conf"], "valid": best["valid"],
                          "support": 1, "file": best["file"], "box": best["box"]})
    return found


def to_format(text: str, fmt: str):
    """Map look-alike characters so text fits fmt (L=letter, D=digit); None if impossible."""
    if len(text) != len(fmt):
        return None
    out = []
    for ch, kind in zip(text, fmt):
        if kind == "L" and ch.isdigit():
            ch = TO_LETTER.get(ch)
        elif kind == "D" and ch.isalpha():
            ch = TO_DIGIT.get(ch)
        if ch is None:
            return None
        out.append(ch)
    return "".join(out)


def cluster(reads: list) -> list:
    """Group reads of the same vehicle (texts within CLUSTER_DISTANCE edits)."""
    reads = sorted((r for r in reads if r["conf"] >= MIN_CONF), key=lambda r: -r["conf"])
    clusters = []
    for r in reads:
        for c in clusters:
            if edit_distance(c[0]["text"], r["text"]) <= CLUSTER_DISTANCE:
                c.append(r)
                break
        else:
            clusters.append([r])
    return clusters


def direction(reads: list) -> str:
    """'acerca' if the plate grows over time, 'aleja' if it shrinks, 'quieto' if steady.

    Compares the median plate height of the first and last third of the reads;
    '?' when there are too few reads or they span too little time.
    """
    pts = sorted((r["t"], r["box"][3] - r["box"][1]) for r in reads if r.get("t") is not None)
    if len(pts) < 3 or pts[-1][0] - pts[0][0] < 0.75:
        return "?"
    k = max(1, len(pts) // 3)
    first = float(np.median([h for _, h in pts[:k]]))
    last = float(np.median([h for _, h in pts[-k:]]))
    if first <= 0:
        return "?"
    ratio = last / first
    return "acerca" if ratio >= 1.2 else "aleja" if ratio <= 0.83 else "quieto"


def vote(reads: list, use_format: bool) -> "dict | None":
    """Vote one plate from the reads of one vehicle, each character weighted by its confidence."""
    candidates = []
    if use_format:
        for fmt in FORMATS.values():
            mapped = [(to_format(r["text"], fmt), r) for r in reads]
            mapped = [(t, r) for t, r in mapped if t]
            if mapped:
                candidates.append(mapped)
    else:
        n = Counter(len(r["text"]) for r in reads).most_common(1)[0][0]
        candidates.append([(r["text"], r) for r in reads if len(r["text"]) == n])
    best = None
    for group in candidates:
        n = len(group[0][0])
        votes = [defaultdict(float) for _ in range(n)]
        for text, r in group:
            for i, ch in enumerate(text):
                votes[i][ch] += r["chars"][i] if i < len(r["chars"]) else r["conf"]
        plate = "".join(max(v, key=v.get) for v in votes)
        share = float(np.mean([max(v.values()) / sum(v.values()) for v in votes]))
        top = max((r for _, r in group), key=lambda r: r["conf"])
        res = {"plate": plate, "conf": share * float(np.mean([r["conf"] for _, r in group])),
               "valid": validate_argentine_plate(plate), "support": len(group),
               "file": top["file"], "box": top["box"]}
        if best is None or (res["valid"], res["support"], res["conf"]) > (best["valid"], best["support"], best["conf"]):
            best = res
    return best


def accepted(res: "dict | None") -> bool:
    return bool(res) and (res["support"] >= 2 or res["conf"] >= 0.9)


def cluster_and_vote(reads: list, use_format: bool) -> list:
    """One voted plate per vehicle seen in the reads, with its direction of travel."""
    results = []
    for c in cluster(reads):
        res = vote(c, use_format)
        if accepted(res):
            res["dir"] = direction(c)
            results.append(res)
    return results


def frame_reads(reads_by_file: dict, files: list, times: "dict | None" = None) -> list:
    times = times or {}
    return [{**r, "file": f, "t": times.get(f)} for f in files for r in reads_by_file.get(f, [])]


def cross_camera(rows: list, window: float) -> tuple:
    """Link vehicles seen by different cameras close in time and vote them together.

    Every vehicle cluster of B+fmt (accepted or not) is a candidate, so a weak
    read on one camera can be confirmed by the other. Returns one entry per
    linked passage: the per-camera votes and the combined vote. Pairs whose
    cameras disagree on the movement (one says entering, the other leaving) are
    not linked; their count is returned too.
    """
    items = []
    for row in rows:
        for c in row["_clusters"]:
            ts = [r["t"] for r in c if r.get("t") is not None]
            if not ts:
                continue
            res = vote(c, True)
            if res:
                items.append({"camera": row["camera"], "row": row, "reads": c, "t0": min(ts), "t1": max(ts),
                              "res": res, "dir": direction(c)})
    items.sort(key=lambda x: x["t0"])
    used = set()
    rejected = []
    passages = []
    for i, a in enumerate(items):
        if i in used:
            continue
        group = [a]
        for j in range(i + 1, len(items)):
            b = items[j]
            if j in used or b["t0"] - a["t1"] > window:
                continue
            if b["camera"] in {g["camera"] for g in group}:
                continue
            if not any(edit_distance(g["res"]["plate"], b["res"]["plate"]) <= CLUSTER_DISTANCE for g in group):
                continue
            # A car entering and leaving minutes later must not be linked:
            # both cameras of one passage have to agree on the movement.
            mb = movement(b["camera"], b["dir"])
            if mb != "?" and any(movement(g["camera"], g["dir"]) not in ("?", mb) for g in group):
                rejected.append((a, b))
                continue
            group.append(b)
            used.add(j)
        if len(group) < 2:
            continue
        used.add(i)
        combined = vote([r for g in group for r in g["reads"]], True)
        if not accepted(combined):
            continue
        group.sort(key=lambda g: g["t0"])
        gap = max(0.0, max(g["t0"] for g in group[1:]) - min(g["t1"] for g in group[:-1]))
        moves = {movement(g["camera"], g["dir"]) for g in group} - {"?"}
        move = moves.pop() if moves else "?"
        passages.append({"t": a["t0"], "cams": group, "combined": combined, "gap": gap, "move": move})
    return passages, len(rejected)


def subsample(meta: dict, fps: float) -> list:
    if not fps or fps >= meta.get("fps", 4):
        return [fr["file"] for fr in meta["frames"]]
    out, next_t = [], -1e9
    for fr in meta["frames"]:
        if fr["t"] >= next_t:
            out.append(fr["file"])
            next_t = fr["t"] + 1.0 / fps
    return out


def logged_results(baseline: list, meta: dict) -> list:
    end = meta.get("end", meta["start"]) + 5
    found = []
    for b in baseline:
        if meta["start"] - 1 <= b["t"] <= end and b.get("best"):
            best = max((r for r in b["reads"] if r["plate"] == b["best"]), key=lambda r: r["conf"], default=None)
            conf = best["conf"] if best else 0.0
            if not any(is_same_plate(p["plate"], p["conf"], b["best"], conf) for p in found):
                found.append({"plate": b["best"], "conf": conf,
                              "valid": validate_argentine_plate(b["best"]), "support": 1})
    return found


# -- report -------------------------------------------------------------------

STRATEGIES = ["real", "A", "B", "B+fmt", "C+fmt"]
CROSS_SEARCH = 1800  # seconds searched for candidate passages (gap statistics)
# camera -> direction relative to it that means "entering"; set by --entering
ENTERING = {"cam-60": "acerca", "cam-50": "aleja"}


def movement(camera: str, dir_: "str | None") -> str:
    """'entra' / 'sale' from the direction relative to a camera; '?' if unknown."""
    if camera not in ENTERING or dir_ not in ("acerca", "aleja"):
        return "?"
    return "entra" if dir_ == ENTERING[camera] else "sale"
DIR_MARK = {"acerca": "↓", "aleja": "↑", "quieto": "·"}


def thumb(seq_dir: Path, res: dict) -> str:
    if "file" not in res:
        return ""
    img = cv2.imread(str(seq_dir / res["file"]))
    if img is None:
        return ""
    x1, y1, x2, y2 = res["box"]
    pw, ph = (x2 - x1) // 2, (y2 - y1)
    crop = img[max(0, y1 - ph):y2 + ph, max(0, x1 - pw):x2 + pw]
    if crop.size == 0:
        return ""
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}">' if ok else ""


def write_html(path: Path, rows: list, summary: str, passages: list):
    def cell(seq_dir, row_camera, results):
        if not results:
            return '<td class="none">—</td>'
        parts = []
        for r in results:
            cls = "ok" if r["valid"] else "bad"
            arrow = {"acerca": " ↓ acerca", "aleja": " ↑ aleja", "quieto": " · quieto"}.get(r.get("dir"), "")
            move = movement(row_camera, r.get("dir"))
            arrow += f" ({move})" if move != "?" else ""
            parts.append(f'<div class="{cls}"><b>{r["plate"]}</b> {r["conf"]:.2f}'
                         f'{" ×" + str(r["support"]) if r["support"] > 1 else ""}{arrow}<br>{thumb(seq_dir, r)}</div>')
        return "<td>" + "".join(parts) + "</td>"

    head = "".join(f"<th>{s}</th>" for s in STRATEGIES)
    body = []
    for row in rows:
        body.append(f'<tr><td>{row["camera"]}<br>{row["name"]}<br>{row["frames"]} frames, '
                    f'{row["events"]} ev</td>' + "".join(cell(row["dir"], row["camera"], row[s]) for s in STRATEGIES) + "</tr>")
    cross = []
    for p in passages:
        cams = "".join(
            f'<td>{g["camera"]} {g["row"]["name"]}<br><b>{g["res"]["plate"]}</b> ×{g["res"]["support"]} {g["dir"]}'
            f'<br>{thumb(g["row"]["dir"], g["res"])}</td>' for g in p["cams"])
        c = p["combined"]
        cls = "ok" if c["valid"] else "bad"
        cross.append(f'<tr><td class="{cls}"><b>{c["plate"]}</b> {c["conf"]:.2f} ×{c["support"]}'
                     f'<br>{p["move"]} · hueco {p["gap"]:.1f} s</td>{cams}</tr>')
    cross_html = (f'<h2>Voto entre cámaras ({len(passages)} pasadas dentro de la ventana)</h2><table><tr><th>combinada</th>'
                  f'<th colspan="2">por cámara</th></tr>{"".join(cross)}</table>') if passages else ""
    path.write_text(f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Comparación modo sombra</title><style>
body{{font:14px system-ui,sans-serif;margin:16px;color:#222}} pre{{background:#f4f4f4;padding:12px}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:6px;vertical-align:top}}
.ok b{{color:#0a7a2f}} .bad b{{color:#b3261e}} .none{{color:#999;text-align:center}}
img{{max-width:260px;display:block;margin-top:4px}}
</style></head><body><h1>Comparación modo sombra</h1>
<p>real = lo que guardó el servicio · A = flujo actual simulado · B = seguimiento + votación ·
+fmt = votación forzada al formato argentino · C = recorte por zona de movimiento.
Verde: formato válido. ×N: lecturas que votaron. ↓ acerca: la patente crece (delantera) ·
↑ aleja: la patente achica (trasera).</p>
<pre>{summary}</pre>{cross_html}<h2>Secuencias</h2>
<table><tr><th>secuencia</th>{head}</tr>{"".join(body)}</table></body></html>""")


# -- main ---------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shadow-dir", default=str(Path(__file__).resolve().parent.parent / "shadow"))
    p.add_argument("--config", help="config.toml (for each camera's roi and cooldown)")
    p.add_argument("--camera", help="only this camera")
    p.add_argument("--since", help="only sequences from this date/time on (YYYYmmdd or YYYYmmdd-HHMMSS)")
    p.add_argument("--hours", default="8-20", help="local start hours to include, e.g. 8-20 (0-24 = all)")
    p.add_argument("--fps", type=float, default=0, help="frames per second used by B/C (default: all recorded)")
    p.add_argument("--threads", type=int, default=2, help="ONNX threads (keep low: the live service shares the CPU)")
    p.add_argument("--limit", type=int, default=0, help="process at most N sequences")
    p.add_argument("--html", help="write an HTML report with plate crops here")
    p.add_argument("--csv", help="write one row per sequence here")
    p.add_argument("--cross-window", type=float, default=600,
                   help="max gap (s) between the last read on one camera and the first on the other "
                        "to vote them as one passage")
    p.add_argument("--entering", default="cam-60=acerca,cam-50=aleja",
                   help="direction relative to each camera that means entering the property")
    args = p.parse_args()

    for item in args.entering.split(","):
        cam_name, _, dir_ = item.partition("=")
        if dir_ not in ("acerca", "aleja"):
            p.error("--entering: use camera=acerca or camera=aleja")
        ENTERING[cam_name.strip()] = dir_.strip()

    try:
        os.nice(19)
    except OSError:
        pass

    cams = {}
    if args.config or (Path(__file__).resolve().parent.parent / "config.toml").exists():
        from plate_reader.config import load_config
        try:
            cfg = load_config(args.config)
            cams = {c.name: c for c in cfg.cameras}
        except Exception as exc:  # config is optional: meta.json carries the roi
            print(f"(config not loaded: {exc})", file=sys.stderr)

    h0, h1 = (int(x) for x in args.hours.split("-"))
    root = Path(args.shadow_dir)
    seqs = []
    for d in sorted(root.glob("*/*")):
        if not d.is_dir() or not (d / "meta.json").exists():
            continue
        if args.camera and d.parent.name != args.camera:
            continue
        if args.since and d.name < args.since:
            continue
        hour = int(d.name[9:11])
        if not h0 <= hour < h1:
            continue
        seqs.append(d)
    if args.limit:
        seqs = seqs[: args.limit]
    if not seqs:
        print("No sequences match.")
        return 1

    baselines = {}
    for cam_dir in {d.parent for d in seqs}:
        f = cam_dir / "baseline.jsonl"
        baselines[cam_dir.name] = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []

    reader = None

    def get_reader():
        nonlocal reader
        if reader is None:
            reader = Reader(args.threads)
        return reader

    rows = []
    t_start = time.time()
    for i, d in enumerate(seqs, 1):
        meta = json.loads((d / "meta.json").read_text())
        cam = cams.get(meta["camera"])
        roi = list(cam.roi) if cam and cam.roi else meta.get("roi")
        cooldown = cam.cooldown_seconds if cam else 5.0
        cache = analyse_sequence(d, meta, get_reader, roi)
        files = subsample(meta, args.fps)
        times = {fr["file"]: fr["t"] for fr in meta["frames"]}
        roi_reads = frame_reads(cache["roi"], files, times)
        row = {
            "dir": d, "camera": meta["camera"], "name": d.name,
            "frames": len(meta["frames"]), "events": len(meta["events"]),
            "real": logged_results(baselines.get(meta["camera"], []), meta),
            "A": strategy_current(meta, cache["roi"], cooldown),
            "B": cluster_and_vote(roi_reads, use_format=False),
            "B+fmt": cluster_and_vote(roi_reads, use_format=True),
            "C+fmt": cluster_and_vote(frame_reads(cache["blob"], [f for f in files if f in cache["blob"]], times),
                                      use_format=True),
            "_clusters": cluster(roi_reads),
            "C_frames": sum(1 for f in files if f in cache["blob"]),
        }
        rows.append(row)
        print(f"[{i}/{len(seqs)}] {meta['camera']} {d.name}: " + "  ".join(
            f"{s}={','.join(r['plate'] + DIR_MARK.get(r.get('dir'), '') for r in row[s] if r['valid']) or '-'}"
            for s in STRATEGIES), flush=True)

    # -- summary
    lines = [f"{len(rows)} secuencias ({args.hours} h"
             f"{', desde ' + args.since if args.since else ''}{', ' + args.camera if args.camera else ''})", ""]
    lines.append(f"{'estrategia':10s} {'secuencias c/ patente válida':>30s} {'patentes válidas':>17s} {'inválidas':>10s}")
    for s in STRATEGIES:
        seq_ok = sum(1 for r in rows if any(x["valid"] for x in r[s]))
        n_valid = sum(sum(1 for x in r[s] if x["valid"]) for r in rows)
        n_bad = sum(sum(1 for x in r[s] if not x["valid"]) for r in rows)
        lines.append(f"{s:10s} {seq_ok:>22d} ({100 * seq_ok / len(rows):3.0f}%) {n_valid:>17d} {n_bad:>10d}")
    lines.append("")
    for s in ["B+fmt", "C+fmt"]:
        only_new = sum(1 for r in rows if any(x["valid"] for x in r[s]) and not any(x["valid"] for x in r["real"]))
        lost = sum(1 for r in rows if any(x["valid"] for x in r["real"]) and not any(x["valid"] for x in r[s]))
        lines.append(f"{s}: encuentra patente en {only_new} secuencias donde el servicio no; pierde {lost} que el servicio sí leyó")
    agree = sum(1 for r in rows for x in r["real"] if x["valid"]
                and any(y["plate"] == x["plate"] for y in r["B+fmt"]))
    disagree = sum(1 for r in rows for x in r["real"] if x["valid"]
                   and any(y["valid"] and y["plate"] != x["plate"] and edit_distance(y["plate"], x["plate"]) <= 2
                           for y in r["B+fmt"]))
    lines.append(f"real vs B+fmt en la misma secuencia: {agree} iguales, {disagree} difieren en 1-2 caracteres (revisar en el HTML)")
    multi = sum(1 for r in rows if sum(1 for x in r["B+fmt"] if x["valid"]) > 1)
    lines.append(f"secuencias con más de un vehículo (B+fmt): {multi}")
    dirs = Counter((r["camera"], x["dir"]) for r in rows for x in r["B+fmt"] if x["valid"])
    lines.append("sentido (B+fmt, patentes válidas): " + "; ".join(
        f"{cam}: " + ", ".join(f"{d} {dirs[(cam, d)]}" for d in ("acerca", "aleja", "quieto", "?") if dirs[(cam, d)])
        for cam in sorted({c for c, _ in dirs})))

    moves = Counter(movement(r["camera"], x["dir"]) for r in rows for x in r["B+fmt"] if x["valid"])
    lines.append(f"movimiento por cámara (B+fmt, válidas): entra {moves['entra']}, sale {moves['sale']}, sin determinar {moves['?']}")

    candidates, n_rejected = cross_camera(rows, max(CROSS_SEARCH, args.cross_window))
    passages = [p for p in candidates if p["gap"] <= args.cross_window]
    lines.append("")
    if len({r["camera"] for r in rows}) < 2:
        passages = []
        lines.append("voto entre cámaras: hace falta más de una cámara (sin --camera)")
    else:
        limits = [5, 20, 60, 300, 600, 1800]
        bins = Counter(next((f"<={x}" for x in limits if p["gap"] <= x), ">1800") for p in candidates)
        lines.append(f"hueco entre cámaras de la misma patente ({len(candidates)} candidatas, s): "
                     + ", ".join(f"{k}: {bins[k]}" for k in [f"<={x}" for x in limits] + [">1800"] if bins[k]))
        pm = Counter(p["move"] for p in passages)
        lines.append(f"pasadas (ventana {args.cross_window:.0f} s): entra {pm['entra']}, sale {pm['sale']}, "
                     f"sin determinar {pm['?']}; no vinculadas por sentido opuesto: {n_rejected}")
        changed = [p for p in passages if any(g["res"]["plate"] != p["combined"]["plate"] for g in p["cams"])]
        rescued = [p for p in passages if p["combined"]["valid"] and any(
            not (accepted(g["res"]) and g["res"]["valid"]) for g in p["cams"])]
        lines.append(f"voto entre cámaras: {len(passages)} pasadas vistas por ambas; "
                     f"en {len(changed)} el voto conjunto corrige a una cámara; "
                     f"en {len(rescued)} rescata una lectura débil o inválida")
        for p in changed[:15]:
            lines.append("   " + " + ".join(f"{g['camera']} {g['res']['plate']} ({g['dir']})" for g in p["cams"])
                         + f"  ->  {p['combined']['plate']} [{p['move']}, hueco {p['gap']:.1f} s]")
    n_frames = sum(r["frames"] for r in rows)
    lines.append("")
    lines.append(f"costo ALPR: A ≈ 4 frames/evento; B usa {sum(len(subsample(json.loads((r['dir'] / 'meta.json').read_text()), args.fps)) for r in rows)} frames; "
                 f"C solo {sum(r['C_frames'] for r in rows)} con movimiento en zona (de {n_frames})")
    if reader and reader.calls:
        lines.append(f"tiempo medio por llamada ALPR en esta corrida: {reader.seconds / reader.calls:.2f} s "
                     f"({args.threads} threads, {reader.calls} llamadas, {time.time() - t_start:.0f} s total)")
    summary = "\n".join(lines)
    print("\n" + summary)

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["camera", "sequence", "frames", "events"] + STRATEGIES)
            for r in rows:
                w.writerow([r["camera"], r["name"], r["frames"], r["events"]] + [
                    " ".join(f"{x['plate']}{'' if x['valid'] else '?'}{DIR_MARK.get(x.get('dir'), '')}" for x in r[s])
                    for s in STRATEGIES])
        print(f"CSV: {args.csv}")
    if args.html:
        write_html(Path(args.html), rows, summary, passages)
        print(f"HTML: {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
