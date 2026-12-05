"""Hikvision ISAPI client: event alertStream subscription and snapshot capture.

The DS-2CD1023G2-I pushes smart events (Motion Detection 2.0 with vehicle
target classification) through the ISAPI alert stream:

    GET /ISAPI/Event/notification/alertStream   (digest auth, multipart stream)

Each part of the multipart response contains an XML <EventNotificationAlert>
document. The exact eventType / detectionTarget values depend on firmware,
so filtering is configurable and a discovery mode logs raw events.
"""

import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import requests
from requests.auth import HTTPDigestAuth

log = logging.getLogger(__name__)

STREAM_READ_TIMEOUT = 60  # seconds without data before reconnecting
RECONNECT_MIN_DELAY = 2
RECONNECT_MAX_DELAY = 60

_XMLNS_RE = re.compile(r'\sxmlns="[^"]+"')


@dataclass
class CameraEvent:
    event_type: str
    detection_target: str
    description: str
    raw_xml: str


def parse_event_xml(xml_text: str) -> "CameraEvent | None":
    """Parse an <EventNotificationAlert> XML document into a CameraEvent."""
    # Strip the default namespace so element lookups stay simple.
    cleaned = _XMLNS_RE.sub("", xml_text, count=1)
    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        log.debug("Unparseable event XML: %.200s", xml_text)
        return None
    if root.tag != "EventNotificationAlert":
        return None

    def text_of(tag: str) -> str:
        el = root.find(f".//{tag}")
        return (el.text or "").strip() if el is not None else ""

    return CameraEvent(
        event_type=text_of("eventType"),
        detection_target=text_of("detectionTarget"),
        description=text_of("eventDescription"),
        raw_xml=xml_text,
    )


class HikvisionCamera:
    def __init__(self, config):
        self.config = config
        self.auth = HTTPDigestAuth(config.username, config.password)

    def snapshot(self) -> bytes:
        """Fetch a single JPEG frame from the camera."""
        url = f"{self.config.base_url}/ISAPI/Streaming/channels/{self.config.snapshot_channel}/picture"
        resp = requests.get(url, auth=self.auth, timeout=10)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "image" not in content_type:
            raise RuntimeError(f"Snapshot returned non-image content: {content_type}")
        return resp.content

    def snapshot_burst(self, count: int, interval: float) -> list:
        """Take `count` snapshots `interval` seconds apart.

        Failed shots are skipped; raises only if every attempt failed.
        """
        frames = []
        last_exc = None
        for i in range(max(1, count)):
            if i:
                time.sleep(interval)
            try:
                frames.append(self.snapshot())
            except Exception as exc:
                last_exc = exc
                log.warning("[%s] Burst snapshot %d/%d failed: %s",
                            self.config.name, i + 1, count, exc)
        if not frames:
            raise last_exc
        return frames

    def event_stream(self, stop_event):
        """Yield CameraEvent objects from the alertStream, reconnecting on failure.

        Runs until stop_event is set. Camera being offline just means
        retrying with backoff (this is the normal state during development).
        """
        url = f"{self.config.base_url}/ISAPI/Event/notification/alertStream"
        delay = RECONNECT_MIN_DELAY
        while not stop_event.is_set():
            try:
                log.info("[%s] Connecting to alert stream %s", self.config.name, url)
                with requests.get(
                    url,
                    auth=self.auth,
                    stream=True,
                    timeout=(10, STREAM_READ_TIMEOUT),
                ) as resp:
                    resp.raise_for_status()
                    delay = RECONNECT_MIN_DELAY
                    log.info("[%s] Alert stream connected", self.config.name)
                    yield from self._parse_multipart_stream(resp, stop_event)
            except (requests.RequestException, OSError) as exc:
                log.warning(
                    "[%s] Alert stream error (%s), reconnecting in %ds",
                    self.config.name, exc, delay,
                )
            if stop_event.wait(delay):
                return
            delay = min(delay * 2, RECONNECT_MAX_DELAY)

    def _parse_multipart_stream(self, resp, stop_event):
        """Extract XML event documents from the multipart alert stream.

        Instead of strictly parsing MIME boundaries (firmware quirks abound),
        scan the byte stream for complete <EventNotificationAlert> documents.
        """
        buffer = b""
        # Byte-wise iteration: a larger chunk_size buffers small event documents
        # until later traffic fills the chunk, delaying delivery; the stream is
        # only a few hundred bytes per event so per-byte cost is irrelevant.
        for chunk in resp.iter_content(chunk_size=1):
            if stop_event.is_set():
                return
            if not chunk:
                continue
            buffer += chunk
            while True:
                start = buffer.find(b"<EventNotificationAlert")
                if start == -1:
                    # Keep the tail in case a tag is split across chunks.
                    buffer = buffer[-256:]
                    break
                end = buffer.find(b"</EventNotificationAlert>", start)
                if end == -1:
                    buffer = buffer[start:]
                    if len(buffer) > 1_000_000:
                        log.warning("[%s] Discarding oversized event buffer", self.config.name)
                        buffer = b""
                    break
                doc = buffer[start : end + len(b"</EventNotificationAlert>")]
                buffer = buffer[end + len(b"</EventNotificationAlert>") :]
                event = parse_event_xml(doc.decode("utf-8", errors="replace"))
                if event is not None:
                    yield event

    def event_matches(self, event: CameraEvent) -> bool:
        """Decide whether an event should trigger a plate read."""
        cfg = self.config
        if cfg.event_types:
            if event.event_type.lower() not in {t.lower() for t in cfg.event_types}:
                return False
        if cfg.detection_targets and event.detection_target:
            if event.detection_target.lower() not in {t.lower() for t in cfg.detection_targets}:
                return False
        # videoloss heartbeats arrive constantly; never treat them as detections.
        if event.event_type.lower() == "videoloss":
            return False
        return True
