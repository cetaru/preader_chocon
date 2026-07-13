"""Fake Hikvision camera for end-to-end testing without hardware.

Serves:
  - /ISAPI/Event/notification/alertStream : emits one vehicle event every N seconds
  - /ISAPI/Streaming/channels/101/picture : returns a fixed JPEG

Usage:
    python tools/simulate_camera.py --image test.jpg --port 8080 --interval 15
Then point a camera in config.toml to host = "127.0.0.1:8080" (no auth check).
"""

import argparse
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EVENT_XML = """<EventNotificationAlert version="2.0" xmlns="http://www.hikvision.com/ver20/XMLSchema">
<ipAddress>127.0.0.1</ipAddress>
<portNo>80</portNo>
<protocol>HTTP</protocol>
<macAddress>00:00:00:00:00:00</macAddress>
<channelID>1</channelID>
<dateTime>{ts}</dateTime>
<activePostCount>1</activePostCount>
<eventType>VMD</eventType>
<eventState>active</eventState>
<eventDescription>Motion alarm</eventDescription>
<detectionTarget>vehicle</detectionTarget>
</EventNotificationAlert>"""


class Handler(BaseHTTPRequestHandler):
    image_bytes = b""
    interval = 15

    def do_GET(self):
        if self.path.startswith("/ISAPI/Event/notification/alertStream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/mixed; boundary=boundary")
            self.end_headers()
            try:
                while True:
                    xml = EVENT_XML.format(ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
                    part = (
                        "--boundary\r\nContent-Type: application/xml\r\n"
                        f"Content-Length: {len(xml)}\r\n\r\n{xml}\r\n"
                    ).encode()
                    self.wfile.write(part)
                    self.wfile.flush()
                    print(f"[sim] Sent vehicle event, next in {self.interval}s")
                    time.sleep(self.interval)
            except (BrokenPipeError, ConnectionResetError):
                print("[sim] Client disconnected from alert stream")
        elif "/picture" in self.path:
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(self.image_bytes)))
            self.end_headers()
            self.wfile.write(self.image_bytes)
            print("[sim] Served snapshot")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="JPEG served as snapshot")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--interval", type=int, default=15, help="Seconds between events")
    args = parser.parse_args()

    Handler.image_bytes = Path(args.image).read_bytes()
    Handler.interval = args.interval
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[sim] Fake camera on http://127.0.0.1:{args.port}, event every {args.interval}s")
    server.serve_forever()


if __name__ == "__main__":
    main()
