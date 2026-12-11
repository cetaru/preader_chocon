"""Configuration loading and validation for the plate reader service."""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib  # Python >= 3.11
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # Python 3.10

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"


@dataclass
class CameraConfig:
    name: str
    host: str
    username: str
    password: str
    snapshot_channel: int = 101
    # Event types accepted as "vehicle passed". Empty list = accept all
    # (useful until real payloads are known; adjust after --log-events).
    event_types: list = field(default_factory=lambda: ["VMD", "fielddetection", "vehicledetection"])
    # Only accept events whose detectionTarget matches (empty = don't filter by target).
    detection_targets: list = field(default_factory=lambda: ["vehicle"])
    cooldown_seconds: float = 5.0
    # Snapshots taken per event (the best ALPR read wins) and the pause between them.
    burst_count: int = 4
    burst_interval: float = 0.3
    # Follow-up: if the plate read in the burst is smaller than follow_min_height
    # pixels (vehicle still far), keep taking snapshots every follow_interval s
    # while it keeps growing, for at most follow_max_seconds. 0 disables it.
    follow_min_height: int = 40
    follow_interval: float = 0.4
    follow_max_seconds: float = 10.0
    # Region of interest as fractions of the frame: (x1, y1, x2, y2). Only this
    # area is passed to the plate detector (None = whole frame).
    roi: "tuple | None" = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}"


@dataclass
class PocketBaseConfig:
    url: str = "http://127.0.0.1:8090"
    collection: str = "plate_reads"
    identity: str = ""
    password: str = ""
    # Auth collection to authenticate against; "_superusers" for PB >= 0.23 admin.
    auth_collection: str = "_superusers"


@dataclass
class RemoteConfig:
    """Copy of every local plate read to a remote PocketBase (see remote_sync.py)."""
    enabled: bool = False
    url: str = ""
    collection: str = "plate_reads"
    identity: str = ""
    password: str = ""
    auth_collection: str = "readers"
    site: str = ""
    photos: bool = True
    since: str = ""          # only send local records created at/after this ("" = all)
    interval: float = 30.0   # seconds between sync passes


@dataclass
class PassagesConfig:
    """Group reads of both cameras into passages (see passages.py)."""
    enabled: bool = False
    window: float = 600.0     # max seconds between reads of one passage (guard wait)
    interval: float = 60.0    # seconds between grouping passes
    # Direction relative to each camera that means "entering the property".
    entering: dict = field(default_factory=lambda: {"cam-60": "acerca", "cam-50": "aleja"})
    remote_collection: str = "passages"  # on [pocketbase_remote], if enabled
    since: str = ""           # ignore reads created before this ("" = all)


@dataclass
class AlprConfig:
    detector_model: str = "yolo-v9-t-384-license-plate-end2end"
    ocr_model: str = "global-plates-mobile-vit-v2-model"
    min_confidence: float = 0.4
    # CPU threads per ONNX session. There is one ALPR worker per camera, so
    # cameras x threads should not exceed the CPU cores (4 on a Pi 4).
    threads: int = 2


@dataclass
class WebConfig:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8081
    snapshot_interval: float = 10.0


@dataclass
class CleanupConfig:
    # Disk usage thresholds (percent of the filesystem holding the install dir).
    high_watermark: float = 80.0  # start deleting old images above this
    low_watermark: float = 70.0   # stop once usage is back under this
    keep_latest_photos: int = 50  # newest photos are never deleted


@dataclass
class ShadowConfig:
    # Shadow mode: record frame sequences around events for offline evaluation
    # (see shadow.py). Does not change what the service reads or stores.
    enabled: bool = False
    dir: Path = Path("shadow")
    fps: float = 4.0
    seconds: float = 15.0      # keep recording this long after the last event
    max_seconds: float = 60.0  # hard cap per sequence
    max_mb: float = 3000.0     # oldest sequences are deleted above this


@dataclass
class AppConfig:
    cameras: list
    pocketbase: PocketBaseConfig
    remote: "RemoteConfig"
    passages: "PassagesConfig"
    alpr: AlprConfig
    web: WebConfig
    queue_dir: Path
    cleanup: CleanupConfig = field(default_factory=CleanupConfig)
    dedup_seconds: float = 300.0
    log_level: str = "INFO"
    # Snapshots of events where no plate was found are kept here for diagnosis.
    failed_dir: Path = Path("failed")
    failed_max_files: int = 300  # 0 disables saving; oldest files are pruned
    shadow: ShadowConfig = field(default_factory=ShadowConfig)


def load_config(path: "str | Path | None" = None) -> AppConfig:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            f"Copy config.example.toml to config.toml and edit it."
        )
    with open(config_path, "rb") as fh:
        raw = tomllib.load(fh)

    cameras = []
    for cam in raw.get("cameras", []):
        cameras.append(
            CameraConfig(
                name=cam["name"],
                host=cam["host"],
                username=cam.get("username", "admin"),
                password=_resolve_secret(cam.get("password", "")),
                snapshot_channel=cam.get("snapshot_channel", 101),
                event_types=cam.get("event_types", ["VMD", "fielddetection", "vehicledetection"]),
                detection_targets=cam.get("detection_targets", ["vehicle"]),
                cooldown_seconds=cam.get("cooldown_seconds", 5.0),
                burst_count=max(1, int(cam.get("burst_count", 4))),
                burst_interval=float(cam.get("burst_interval", 0.3)),
                follow_min_height=max(0, int(cam.get("follow_min_height", 40))),
                follow_interval=max(0.1, float(cam.get("follow_interval", 0.4))),
                follow_max_seconds=max(0.0, float(cam.get("follow_max_seconds", 10.0))),
                roi=_parse_roi(cam["name"], cam.get("roi")),
            )
        )
    if not cameras:
        raise ValueError("No cameras defined in config")

    rm_raw = raw.get("pocketbase_remote", {})
    remote = RemoteConfig(
        enabled=bool(rm_raw.get("enabled", False)),
        url=str(rm_raw.get("url", "")).rstrip("/"),
        collection=rm_raw.get("collection", "plate_reads"),
        identity=rm_raw.get("identity", ""),
        password=_resolve_secret(rm_raw.get("password", "")),
        auth_collection=rm_raw.get("auth_collection", "readers"),
        site=rm_raw.get("site", ""),
        photos=bool(rm_raw.get("photos", True)),
        since=str(rm_raw.get("since", "")),
        interval=max(5.0, float(rm_raw.get("interval", 30.0))),
    )
    if remote.enabled and not (remote.url and remote.identity and remote.password and remote.site):
        raise ValueError("[pocketbase_remote] needs url, identity, password and site when enabled")

    ps_raw = raw.get("passages", {})
    passages = PassagesConfig(
        enabled=bool(ps_raw.get("enabled", False)),
        window=max(30.0, float(ps_raw.get("window", 600.0))),
        interval=max(10.0, float(ps_raw.get("interval", 60.0))),
        entering=dict(ps_raw.get("entering", PassagesConfig().entering)),
        remote_collection=ps_raw.get("remote_collection", "passages"),
        since=str(ps_raw.get("since", "")),
    )
    for cam, d in passages.entering.items():
        if d not in ("acerca", "aleja"):
            raise ValueError(f"[passages] entering.{cam} must be 'acerca' or 'aleja'")

    pb_raw = raw.get("pocketbase", {})
    pocketbase = PocketBaseConfig(
        url=pb_raw.get("url", "http://127.0.0.1:8090").rstrip("/"),
        collection=pb_raw.get("collection", "plate_reads"),
        identity=pb_raw.get("identity", ""),
        password=_resolve_secret(pb_raw.get("password", "")),
        auth_collection=pb_raw.get("auth_collection", "_superusers"),
    )

    alpr_raw = raw.get("alpr", {})
    alpr = AlprConfig(
        detector_model=alpr_raw.get("detector_model", AlprConfig.detector_model),
        ocr_model=alpr_raw.get("ocr_model", AlprConfig.ocr_model),
        min_confidence=alpr_raw.get("min_confidence", AlprConfig.min_confidence),
        threads=max(1, int(alpr_raw.get("threads", AlprConfig.threads))),
    )

    web_raw = raw.get("web", {})
    web = WebConfig(
        enabled=web_raw.get("enabled", True),
        host=web_raw.get("host", "0.0.0.0"),
        port=web_raw.get("port", 8081),
        snapshot_interval=web_raw.get("snapshot_interval", 10.0),
    )

    cl_raw = raw.get("cleanup", {})
    cleanup = CleanupConfig(
        high_watermark=float(cl_raw.get("high_watermark", 80.0)),
        low_watermark=float(cl_raw.get("low_watermark", 70.0)),
        keep_latest_photos=int(cl_raw.get("keep_latest_photos", 50)),
    )
    if not 0 <= cleanup.low_watermark < cleanup.high_watermark <= 100:
        raise ValueError("cleanup: need 0 <= low_watermark < high_watermark <= 100")

    sh_raw = raw.get("shadow", {})
    shadow = ShadowConfig(
        enabled=bool(sh_raw.get("enabled", False)),
        dir=Path(sh_raw.get("dir", config_path.parent / "shadow")),
        fps=float(sh_raw.get("fps", 4.0)),
        seconds=float(sh_raw.get("seconds", 15.0)),
        max_seconds=float(sh_raw.get("max_seconds", 60.0)),
        max_mb=float(sh_raw.get("max_mb", 3000.0)),
    )
    if shadow.fps <= 0 or shadow.seconds <= 0 or shadow.max_seconds < shadow.seconds:
        raise ValueError("shadow: need fps > 0, seconds > 0 and max_seconds >= seconds")

    service_raw = raw.get("service", {})
    queue_dir = Path(service_raw.get("queue_dir", config_path.parent / "queue"))

    return AppConfig(
        cameras=cameras,
        pocketbase=pocketbase,
        remote=remote,
        passages=passages,
        alpr=alpr,
        web=web,
        queue_dir=queue_dir,
        cleanup=cleanup,
        dedup_seconds=service_raw.get("dedup_seconds", 300.0),
        log_level=service_raw.get("log_level", "INFO"),
        failed_dir=Path(service_raw.get("failed_dir", config_path.parent / "failed")),
        failed_max_files=int(service_raw.get("failed_max_files", 300)),
        shadow=shadow,
    )


def _resolve_secret(value: str) -> str:
    """Allow values like "env:VAR_NAME" to be read from the environment."""
    if value.startswith("env:"):
        return os.environ.get(value[4:], "")
    return value


def _parse_roi(camera: str, value) -> "tuple | None":
    """Validate roi = [x1, y1, x2, y2] given as fractions of the frame (0..1)."""
    if value is None:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"[{camera}] roi must be 4 numbers: [x1, y1, x2, y2]")
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"[{camera}] roi must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    return (x1, y1, x2, y2)
