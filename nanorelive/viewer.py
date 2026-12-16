"""Run a local single-user WebGPU viewer with a resident CUDA refiner."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time

import cv2
import numpy as np
import torch

from .codec import VideoCodec
from .demo import save_video
from .interactive import Scene, preview_bytes
from .training import load_models


WEB = Path(__file__).with_name("web")
STATIC = {"index.html": "text/html", "style.css": "text/css", "app.js": "text/javascript",
          "webgpu.js": "text/javascript", "order.js": "text/javascript", "view.js": "text/javascript",
          "webgpu.wgsl": "text/plain"}
FRAME_BYTES = 480 * 832 * 3


class Viewer:
    def __init__(self, weights, tae, examples):
        device = torch.device("cuda:0")
        self.builder, self.generator = load_models(weights, device)
        self.builder.decode_chunk_size = 8
        self.codec = VideoCodec.load(tae, device).requires_grad_(False)
        self.examples = examples
        self.scene = self.take = None
        self.version = self.revision = 0
        self.lock = threading.Lock()

    def open(self, raw):
        if raw:
            if len(raw) not in (FRAME_BYTES, 9 * FRAME_BYTES, 21 * FRAME_BYTES):
                raise ValueError("Choose a photo or a 9 / 21 frame clip")
            frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, 480, 832, 3)
            scene = Scene.build(self.builder, frames.permute(0, 3, 1, 2).contiguous())
        else:
            with np.load(self.examples / "cup.npz") as example:
                scene = Scene.build(self.builder, example=example)
        self.scene, self.take = scene, None
        self.version += 1
        self.revision = 0

    @torch.no_grad()
    def refine(self, request):
        if request["version"] != self.version or self.scene is None:
            raise ValueError("The scene changed. Reconnect before refining.")
        self.revision += 1
        self.take = None
        blocks = []
        start = time.perf_counter()
        stream = self.scene.refine(request["plan"], self.generator, self.codec,
                                   start_block=request.get("startBlock", 0))
        for frames in stream:
            blocks.append(frames)
            for image in frames.permute(0, 2, 3, 1).numpy():
                ok, data = cv2.imencode(".jpg", image[:, :, ::-1], [
                    cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
                ])
                if not ok:
                    raise RuntimeError("Could not encode the display frame")
                yield data.tobytes()
        self.take = torch.cat(blocks)
        print(f"Delivered {len(self.take)} frames in {time.perf_counter() - start:.2f} s", flush=True)


class Handler(BaseHTTPRequestHandler):
    def headers_for(self, kind, size=None):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def send(self, kind, body):
        self.headers_for(kind, len(body))
        self.wfile.write(body)

    def packet(self, data):
        self.wfile.write(struct.pack("<I", len(data)) + data)

    def do_GET(self):
        path = self.path[1:] or "index.html"
        if path in STATIC:
            self.send(STATIC[path], (WEB / path).read_bytes())
        elif path == "example.mp4":
            self.send("video/mp4", (self.server.viewer.examples / "two-cats.mp4").read_bytes())
        elif path == "favicon.ico":
            self.send("image/x-icon", b"")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.headers.get("X-Viewer") != "1":
            return self.send_error(403)
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 21 * FRAME_BYTES:
            return self.send_error(413)
        body = self.rfile.read(length)
        app = self.server.viewer
        try:
            with app.lock:
                if self.path in ("/open", "/reconnect"):
                    if self.path == "/open":
                        app.open(body)
                    if app.scene is None:
                        return self.send_error(409, "Open a scene first")
                    scene = app.scene
                    self.headers_for("application/octet-stream")
                    self.packet(json.dumps(dict(scene.metadata(), version=app.version)).encode())
                    for layer in scene.layers:
                        self.packet(preview_bytes(layer))
                    self.packet(scene.source.permute(0, 2, 3, 1).contiguous().numpy().tobytes())
                elif self.path == "/refine":
                    stream = app.refine(json.loads(body))
                    first = next(stream)
                    self.headers_for("application/octet-stream")
                    self.packet(json.dumps(dict(revision=app.revision)).encode())
                    self.packet(first)
                    for frame in stream:
                        self.packet(frame)
                    self.packet(b"")
                elif self.path == "/export":
                    req = json.loads(body)
                    if (app.take is None or req["version"] != app.version or req["revision"] != app.revision):
                        return self.send_error(409, "Refine the current take before saving it")
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / "replay.mp4"
                        save_video(app.take, app.scene.fps, path)
                        self.send("video/mp4", path.read_bytes())
                else:
                    self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, TypeError, IndexError) as error:
            self.send_error(400, str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tae", type=Path)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--examples", type=Path, default=Path("examples"))
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tae = args.tae or (args.weights or Path("weights")) / "taew2_1.pth"
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.viewer = Viewer(args.weights, tae, args.examples)
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
