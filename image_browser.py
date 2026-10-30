"""Local multi-dataset image review, with a preserved Nutrition5k overlap inspector."""

import argparse
import csv
import json
import shutil
import threading
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from image_browser_data import ReviewStore, load_library

ROOT = Path(__file__).resolve().parent


def load_dataset(source: Path):
    """Index official dishes and optional photos; never download or modify data."""
    labels = {}
    for path in sorted((source / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="") as stream:
            for row in csv.reader(stream):
                if not row or not row[0].startswith("dish_"):
                    continue
                labels[row[0]] = {
                    "calories": float(row[1]),
                    "mass": float(row[2]),
                    "fat": float(row[3]),
                    "carbs": float(row[4]),
                    "protein": float(row[5]),
                    "ingredients": [
                        {"id": row[i], "name": row[i + 1], "grams": float(row[i + 2])}
                        for i in range(6, len(row) - 2, 7)
                        if row[i].startswith("ingr_")
                    ],
                }
    split_ids = {
        split: set(
            (source / "dish_ids/splits" / f"rgb_{split}_ids.txt").read_text().split()
        )
        for split in ("train", "test")
    }
    overlap = sorted(split_ids["train"] & split_ids["test"])
    items, images, counts = [], {}, {}
    for split, ids in split_ids.items():
        available = 0
        for dish in sorted(ids):
            candidates = (
                source / "imagery/realsense_overhead" / dish / "rgb.png",
                source / "references" / f"{dish}.png",
                source / "images" / f"{dish}.png",
            )
            photo = next((path for path in candidates if path.is_file()), None)
            if photo is not None:
                images[dish] = photo
                available += 1
            items.append(
                {
                    "id": dish,
                    "split": split,
                    "has_image": photo is not None,
                    **labels.get(dish, {}),
                }
            )
        counts[split] = {"available": available, "total": len(ids)}
    return {"items": items, "counts": counts, "id_overlap": overlap}, images


def make_handler(dataset, images, library=None, reviews=None):
    library = library or {}
    image_index = {}
    for key, entry in library.items():
        for item in entry["items"]:
            if item["has_image"]:
                image_index[(key, item["id"])] = (
                    Path(item["image_path"]),
                    item.get("media_type") or "application/octet-stream",
                )
                if key == "nutrition5k":
                    images[item["id"]] = Path(item["image_path"])
    for item in dataset["items"]:
        item["has_image"] = item["id"] in images
    payload = json.dumps(dataset, separators=(",", ":"), allow_nan=False).encode()
    report_lock = threading.Lock()

    @lru_cache(maxsize=1)
    def ingredient_report():
        from ingredient_overlap import build_report

        return json.dumps(
            build_report(dataset), separators=(",", ":"), allow_nan=False
        ).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.respond(head=True)

        def do_GET(self):
            self.respond()

        def do_POST(self):
            if self.path != "/api/review" or reviews is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            origin = self.headers.get("Origin")
            if (
                origin and urlsplit(origin).netloc != self.headers.get("Host")
            ) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Invalid request length")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                entry = library.get(body.get("dataset_id"))
                if not entry or not entry["summary"]["available"]:
                    raise ValueError("Unknown dataset")
                saved = reviews.save(entry, body)
                self.send_json(saved)
            except (ValueError, TypeError, OSError) as error:
                self.send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)

        def respond(self, head=False):
            try:
                self.route(head)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def route(self, head):
            path = urlsplit(self.path).path
            assets = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/overlap": ("overlap.html", "text/html; charset=utf-8"),
                "/review.js": ("review.js", "text/javascript; charset=utf-8"),
                "/review.css": ("review.css", "text/css; charset=utf-8"),
            }
            if path in assets:
                name, media = assets[path]
                self.send_bytes(
                    (ROOT / "image_browser" / name).read_bytes(), media, head
                )
            elif path == "/api/datasets":
                self.send_json([entry["summary"] for entry in library.values()], head)
            elif path.startswith("/api/datasets/"):
                parts = [unquote(part) for part in path.strip("/").split("/")]
                entry = library.get(parts[2]) if len(parts) in (3, 4) else None
                if not entry or not entry["summary"]["available"]:
                    self.send_json(
                        {"error": "Dataset unavailable"}, head, HTTPStatus.NOT_FOUND
                    )
                    return
                if len(parts) == 3:
                    self.send_json(
                        {**entry, "reviews": reviews.get(entry) if reviews else {}},
                        head,
                    )
                elif parts[3] == "reviews":
                    self.send_json(
                        {
                            "dataset": entry["summary"],
                            "reviews": reviews.get(entry) if reviews else {},
                        },
                        head,
                    )
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            elif path == "/api/dataset":
                self.send_bytes(payload, "application/json; charset=utf-8", head)
            elif path == "/api/ingredients":
                with report_lock:
                    report = ingredient_report()
                self.send_bytes(report, "application/json; charset=utf-8", head)
            elif path.startswith("/image/"):
                parts = [
                    unquote(part) for part in path.removeprefix("/image/").split("/")
                ]
                if len(parts) == 2:
                    found = image_index.get(tuple(parts))
                elif len(parts) == 1:
                    photo = images.get(parts[0])
                    found = (photo, "image/png") if photo else None
                else:
                    found = None
                if found is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_image(*found, head=head)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def send_image(self, photo, media, head=False):
            try:
                stream = photo.open("rb")
            except FileNotFoundError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            with stream:
                stat = photo.stat()
                etag = f'"{stat.st_mtime_ns}-{stat.st_size}"'
                if self.headers.get("If-None-Match") == etag:
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", media)
                self.send_header("Content-Length", str(stat.st_size))
                self.send_header("Cache-Control", "private, max-age=3600")
                self.send_header("ETag", etag)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if not head:
                    shutil.copyfileobj(stream, self.wfile)

        def send_json(self, value, head=False, status=HTTPStatus.OK):
            self.send_bytes(
                json.dumps(value, separators=(",", ":"), allow_nan=False).encode(),
                "application/json; charset=utf-8",
                head,
                status,
            )

        def send_bytes(self, body, content_type, head=False, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if not head:
                self.wfile.write(body)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data/nutrition5k",
        help="Raw Nutrition5k metadata for the overlap inspector",
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/image-browser.toml"
    )
    args = parser.parse_args()
    library, review_path = load_library(args.config.resolve())
    try:
        dataset, images = load_dataset(args.data_dir.resolve())
    except (OSError, ValueError) as error:
        print(f"Nutrition5k overlap inspector unavailable: {error}", flush=True)
        dataset, images = {"items": [], "counts": {}, "id_overlap": []}, {}
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(dataset, images, library, ReviewStore(review_path)),
    )
    for entry in library.values():
        summary = entry["summary"]
        print(
            f"{summary['name']}: "
            + (
                f"{summary['included']} included / {summary['excluded']} excluded or alternate views; {summary['images_available']} local images"
                if summary["available"]
                else summary["error"]
            ),
            flush=True,
        )
    print(f"Dataset review: http://{args.host}:{server.server_port}", flush=True)
    print(f"Human review notes: {review_path} (source data unchanged)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
