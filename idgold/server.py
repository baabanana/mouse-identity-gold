"""`idgold server`: serve the check page and keep the progress in a file next to the work.

Standard library only. The page directory is served read-only (symlinks inside it are followed, so a `clips/` link works),
with HTTP Range support for video seeking. The only things written are the state file, its history folder and its
log (`<state>.log.jsonl`). Several people can check at once (docs/0002-multi-annotator.md):

    GET  /api/state[?mode=blind][&since=N]   the progress snapshot ({"rev": N, "unchanged": true} when it is still at N),
                                              or 404 {"server": "idgold", "rev": 0, "proto": 2} when nothing is saved yet
    GET  /api/state?rev=N                    version N of the file (history folder), 404 when it is not there
    POST /api/answers[?mode=blind]           per-question save {"key", "by", "client", "changes": {qid: {"base", "record", "msAdd"}}}
                                              -> {"ok", "rev", "savedAt", "results": {qid: {"status": saved|same|conflict, "record"}}}
    POST /api/presence[?mode=blind]          heartbeat / claim {"client", "by", "qid", "claim", "leaving"} -> {"ok", "rev", "people", ["holder"]}
    GET  /api/presence[?mode=blind]          {"rev", "people"} (read only)
    PUT  /api/state[?mode=blind]             old pages: {"baseRev", "snapshot"}; 200 when it changes nothing, else 409 and
                                              nothing is written (the attempted changes go to the log)

Blind-mode progress lives beside the main file as `<state stem>.blind.json`. Who looks at which question is kept in
memory only. There is no login: by default it only listens on 127.0.0.1 (reach it from another computer with an ssh tunnel).
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import sys
import threading
import time
from email.utils import formatdate
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote

from idgold import state as progress
from idgold.fileio import read_js

MAX_BODY = 32 * 1024 * 1024
LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "[::1]"}
MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".css": "text/css; charset=utf-8",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".csv": "text/csv; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def blind_path(state_path: Path) -> Path:
    """Where blind-mode progress lives: `<state stem>.blind.json` in the same folder."""
    state_path = Path(state_path)
    return state_path.with_name(state_path.stem + ".blind.json")


PRESENCE_TTL = 15.0      # seconds without a heartbeat before a page no longer counts as looking at its question
CLIENT_MAX = 64


class Presence:
    """Which page (client) looks at which question, per mode; in memory, expires after PRESENCE_TTL seconds.

    A claim (the page moved there by itself) is refused while another live page is on the question, so two pages
    never land on the same question by themselves; a page a person opened explicitly is registered anyway.
    """

    def __init__(self, ttl: float = PRESENCE_TTL, clock=time.monotonic):
        self.ttl = ttl
        self.clock = clock
        self.lock = threading.Lock()
        self.pages: dict[str, dict[str, dict[str, Any]]] = {"main": {}, "blind": {}}

    def _purge(self, mode: str, now: float) -> None:
        pages = self.pages[mode]
        for client in [c for c, e in pages.items() if now - e["seen"] > self.ttl]:
            del pages[client]

    def _people(self, mode: str) -> list[dict[str, Any]]:
        return [{"client": c, "by": e["by"], "qid": e["qid"], "since": e["since"]} for c, e in sorted(self.pages[mode].items(), key=lambda item: item[1]["since"])]

    def people(self, mode: str) -> list[dict[str, Any]]:
        with self.lock:
            self._purge(mode, self.clock())
            return self._people(mode)

    def beat(self, mode: str, client: str, by: str, qid: str | None, claim: bool = False, leaving: bool = False) -> dict[str, Any]:
        with self.lock:
            now = self.clock()
            self._purge(mode, now)
            pages = self.pages[mode]
            if leaving:
                pages.pop(client, None)
                return {"ok": True, "people": self._people(mode)}
            others = [{"client": c, "by": e["by"], "since": e["since"]} for c, e in pages.items() if c != client and qid is not None and e["qid"] == qid]
            mine = pages.get(client)
            if claim and others and not (mine is not None and mine["qid"] == qid):   # a page keeps what it already has
                holder = min(others, key=lambda e: e["since"])
                entry = pages.get(client)
                if entry is not None:
                    entry["seen"] = now
                return {"ok": False, "holder": {"by": holder["by"], "since": holder["since"]}, "people": self._people(mode)}
            entry = pages.get(client)
            if entry is None or entry["qid"] != qid:
                entry = {"by": by, "qid": qid, "since": progress.now_iso(), "seen": now}
                pages[client] = entry
            entry.update({"by": by, "seen": now})
            return {"ok": True, "others": others, "people": self._people(mode)}


def parse_range(header: str, size: int) -> tuple[int, int] | None | str:
    """(first, last) of a single byte range, None to ignore the header (serve everything), "bad" when unsatisfiable."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match or match.group(1) == match.group(2) == "":
        return None
    first, last = match.groups()
    if first == "":                      # suffix range: the last N bytes
        count = int(last)
        if count == 0 or size == 0:
            return "bad"
        return max(0, size - count), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size:
        return "bad"
    if end < start:
        return None
    return start, min(end, size - 1)


class GoldServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128  # the browser opens many connections at once (clip ranges, stills, saves); the default 5 resets some

    def __init__(self, address: tuple[str, int], page_dir: Path, state_path: Path, verbose: bool = False):
        self.page_dir = Path(page_dir)
        self.meta = progress.page_meta(self.page_dir)
        self.state_paths = {"main": Path(state_path), "blind": blind_path(state_path)}
        self.lock = threading.Lock()
        self.presence = Presence()
        self._rev_cache: dict[str, tuple[Any, int]] = {}
        self._ids_cache: dict[str, tuple[Any, set[str]]] = {}
        self.verbose = verbose
        self.restrict_host = address[0] in {"127.0.0.1", "localhost", "::1"}
        for mode, path in self.state_paths.items():  # refuse to start on a progress file of another page
            existing = progress.read_snapshot(path)
            if existing is not None:
                progress.check_key(existing, self.meta, mode)
        super().__init__(address, GoldHandler)

    def _stamp(self, path: Path) -> Any:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except FileNotFoundError:
            return None

    def current_rev(self, mode: str) -> int:
        """The progress file's rev, re-read only when the file changed on disk (heartbeats ask for it every few seconds)."""
        path = self.state_paths[mode]
        with self.lock:
            stamp = self._stamp(path)
            cached = self._rev_cache.get(mode)
            if cached and cached[0] == stamp:
                return cached[1]
            snapshot = progress.read_snapshot(path)
            rev = snapshot["rev"] if snapshot else 0
            self._rev_cache[mode] = (stamp, rev)
            return rev

    def question_ids(self, mode: str) -> set[str]:
        """Question ids a save may name: the page's (data.js); blind mode: blind.js when there is one."""
        source = self.page_dir / "blind.js" if mode == "blind" and (self.page_dir / "blind.js").is_file() else self.page_dir / "data.js"
        stamp = (source, self._stamp(source))
        cached = self._ids_cache.get(mode)
        if cached and cached[0] == stamp:
            return cached[1]
        data = read_js(source)
        ids = set(data.get("ids") or []) if source.name == "blind.js" else {q["id"] for q in data.get("questions", [])}
        self._ids_cache[mode] = (stamp, ids)
        return ids


class GoldHandler(BaseHTTPRequestHandler):
    server: GoldServer
    server_version = "idgold"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
        if self.server.verbose:
            sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    # ------------------------------------------------------------ helpers
    def _send(self, status: int, body: bytes = b"", content_type: str = "application/json", headers: dict[str, str] | None = None, head: bool = False, close: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if close:  # an unread request body is left on the connection
            self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if body and not head:
            self.wfile.write(body)

    def _json(self, status: int, value: Any, head: bool = False, close: bool = False) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), head=head, close=close)

    def _host_ok(self) -> bool:
        if not self.server.restrict_host:
            return True
        host = (self.headers.get("Host") or "").strip()
        name = host.rsplit(":", 1)[0] if not host.endswith("]") and ":" in host else host
        return name.lower() in LOOPBACK_NAMES

    def _split(self) -> tuple[str, dict[str, list[str]]]:
        path, _, query = self.path.partition("?")
        return unquote(path.split("#", 1)[0]), parse_qs(query)

    def _mode(self, query: dict[str, list[str]]) -> str | None:
        value = (query.get("mode") or ["main"])[0]
        return value if value in ("main", "blind") else None

    # ------------------------------------------------------------ routing
    def do_GET(self) -> None:
        self._dispatch(head=False)

    def do_HEAD(self) -> None:
        self._dispatch(head=True)

    def do_PUT(self) -> None:
        try:
            if not self._host_ok():
                self._json(HTTPStatus.FORBIDDEN, {"error": "host not allowed"}, close=True)
                return
            path, query = self._split()
            if path != "/api/state":
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"}, close=True)
                return
            self._put_state(query)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        try:
            if not self._host_ok():
                self._json(HTTPStatus.FORBIDDEN, {"error": "host not allowed"}, close=True)
                return
            path, query = self._split()
            if path == "/api/answers":
                self._post_answers(query)
            elif path == "/api/presence":
                self._post_presence(query)
            elif path == "/api/state":
                self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed"}, close=True)
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"}, close=True)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _method_not_allowed(self) -> None:
        self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed"}, close=True)

    do_DELETE = do_PATCH = do_OPTIONS = _method_not_allowed

    def _dispatch(self, head: bool) -> None:
        try:
            if not self._host_ok():
                self._json(HTTPStatus.FORBIDDEN, {"error": "host not allowed"}, head=head)
                return
            path, query = self._split()
            if path == "/api/state":
                self._get_state(query, head)
            elif path == "/api/presence":
                mode = self._mode(query)
                if mode is None:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "mode must be main or blind"}, head=head)
                else:
                    self._json(HTTPStatus.OK, {"rev": self._rev_or_none(mode), "people": self.server.presence.people(mode)}, head=head)
            elif path.startswith("/api/"):
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"}, head=head)
            else:
                self._static(path, head)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ------------------------------------------------------------ API
    def _get_state(self, query: dict[str, list[str]], head: bool) -> None:
        mode = self._mode(query)
        if mode is None:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "mode must be main or blind"}, head=head)
            return
        wanted = (query.get("rev") or [""])[0]
        if wanted.isdigit():                       # an earlier version, from the history folder (read only)
            with self.server.lock:
                current = progress.read_snapshot(self.server.state_paths[mode])
                found = current if current is not None and current["rev"] == int(wanted) else progress.history_snapshot(self.server.state_paths[mode], int(wanted))
            if found is None or found.get("key") != progress.key_for(self.server.meta, mode):
                self._json(HTTPStatus.NOT_FOUND, {"error": "no such version", "rev": int(wanted)}, head=head)
            else:
                found.setdefault("rev", int(wanted))
                self._json(HTTPStatus.OK, found, head=head)
            return
        with self.server.lock:
            try:
                snapshot = progress.read_snapshot(self.server.state_paths[mode])
            except progress.StateError as error:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)}, head=head)
                return
        if snapshot is None:
            self._json(HTTPStatus.NOT_FOUND, {"error": "no state saved yet", "server": "idgold", "rev": 0, "proto": 2}, head=head)
            return
        since = (query.get("since") or [""])[0]
        if since.isdigit() and int(since) == snapshot["rev"]:
            self._json(HTTPStatus.OK, {"rev": snapshot["rev"], "unchanged": True}, head=head)
        else:
            self._json(HTTPStatus.OK, snapshot, head=head)

    def _put_state(self, query: dict[str, list[str]]) -> None:
        mode = self._mode(query)
        if mode is None:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "mode must be main or blind"}, close=True)
            return
        origin = self.headers.get("Origin")
        if origin and re.sub(r"^[a-z]+://", "", origin) != (self.headers.get("Host") or ""):
            self._json(HTTPStatus.FORBIDDEN, {"error": "cross-origin write refused"}, close=True)
            return
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json"}, close=True)
            return
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            self._json(HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length required"}, close=True)
            return
        if length < 0 or length > MAX_BODY:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body too large"}, close=True)
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
            base_rev = body["baseRev"]
            snapshot = body["snapshot"]
            if isinstance(base_rev, bool) or not isinstance(base_rev, int) or base_rev < 0:
                raise ValueError("baseRev must be a non-negative integer")
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("state"), dict) or "key" not in snapshot:
                raise ValueError("snapshot must be {key, state}")
            snapshot = progress.parse_any(snapshot)
            progress.check_key(snapshot, self.server.meta, mode)
        except progress.StateError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except (ValueError, KeyError, TypeError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": f"bad request: {error}"})
            return
        snapshot.pop("rev", None)
        snapshot = progress.normalize(snapshot)
        path = self.server.state_paths[mode]
        with self.server.lock:
            try:
                same, info = progress.legacy_put(path, snapshot, base_rev)
            except (progress.StateError, OSError) as error:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})
                return
        if same:
            self._json(HTTPStatus.OK, {"ok": True, "rev": info["rev"], "savedAt": info["savedAt"], "unchanged": True})
            return
        sys.stderr.write(f"{progress.now_iso()} refused a whole-snapshot save from an old page ({mode}, baseRev {base_rev}, file rev {info['rev']}, {info['changes']} changed questions; see the log)\n")
        self._json(HTTPStatus.CONFLICT, {"error": "this page is an old version: reload it (several people can check at once now; nothing was written, the changes are in the log)",
                                         "reason": "old-page", "rev": info["rev"], "baseRev": base_rev, "savedAt": info["savedAt"]})

    # ------------------------------------------------------------ per-question saves and presence (docs/0002-multi-annotator.md)
    def _read_json_body(self) -> Any:
        """The JSON body of a write request, after the same checks as PUT; None when a response was already sent."""
        origin = self.headers.get("Origin")
        if origin and re.sub(r"^[a-z]+://", "", origin) != (self.headers.get("Host") or ""):
            self._json(HTTPStatus.FORBIDDEN, {"error": "cross-origin write refused"}, close=True)
            return None
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json"}, close=True)
            return None
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            self._json(HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length required"}, close=True)
            return None
        if length < 0 or length > MAX_BODY:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body too large"}, close=True)
            return None
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": f"bad request: {error}"})
            return None
        if not isinstance(body, dict):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "bad request: not a JSON object"})
            return None
        return body

    def _client_of(self, body: dict) -> str:
        client = body.get("client", "")
        if not isinstance(client, str) or len(client) > CLIENT_MAX:
            raise progress.StateError(f"client must be a string of at most {CLIENT_MAX} characters")
        return client

    def _rev_or_none(self, mode: str) -> int | None:
        try:
            return self.server.current_rev(mode)
        except (progress.StateError, OSError):
            return None

    def _post_answers(self, query: dict[str, list[str]]) -> None:
        mode = self._mode(query)
        if mode is None:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "mode must be main or blind"}, close=True)
            return
        body = self._read_json_body()
        if body is None:
            return
        key = progress.key_for(self.server.meta, mode)
        try:
            if body.get("key") != key:
                raise progress.StateError(f"progress key {body.get('key')!r} does not match the page (expected {key!r})")
            by = progress.check_name(body.get("by"))
            client = self._client_of(body)
            changes, invalid = progress.check_changes(body.get("changes"), self.server.question_ids(mode))
        except progress.StateError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        path = self.server.state_paths[mode]
        with self.server.lock:
            try:
                result = progress.save_answers(path, key, changes, by=by, client=client, invalid=invalid)
            except (progress.StateError, OSError) as error:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})
                return
        for status in ("conflict", "invalid"):
            names = [qid for qid, r in result["results"].items() if r["status"] == status]
            if names:
                sys.stderr.write(f"{progress.now_iso()} {mode}: {by}: {status} on {', '.join(names)} (rev {result['rev']}; see the log)\n")
        self._json(HTTPStatus.OK, {"ok": True, "rev": result["rev"], "savedAt": result["savedAt"], "results": result["results"]})

    def _post_presence(self, query: dict[str, list[str]]) -> None:
        mode = self._mode(query)
        if mode is None:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "mode must be main or blind"}, close=True)
            return
        body = self._read_json_body()
        if body is None:
            return
        try:
            client = self._client_of(body)
            if not client:
                raise progress.StateError("client is required")
            by = body.get("by") or ""
            by = progress.check_name(by) if by else ""
            qid = body.get("qid")
            if qid is not None and (not isinstance(qid, str) or qid not in self.server.question_ids(mode)):
                raise progress.StateError(f"unknown question {qid!r}")
        except progress.StateError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        answer = self.server.presence.beat(mode, client, by, qid, claim=body.get("claim") is True, leaving=body.get("leaving") is True)
        answer["rev"] = self._rev_or_none(mode)
        self._json(HTTPStatus.OK, answer)

    # ------------------------------------------------------------ static files
    def _static(self, path: str, head: bool) -> None:
        parts = [p for p in path.split("/") if p not in ("", ".")]
        if any(p == ".." or p.startswith(".") or "\x00" in p or "\\" in p for p in parts):
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"}, head=head)
            return
        full = self.server.page_dir.joinpath(*parts) if parts else self.server.page_dir / "index.html"
        if not full.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"}, head=head)
            return
        stat = full.stat()
        size = stat.st_size
        etag = f'"{stat.st_mtime_ns:x}-{size:x}"'
        headers = {"Accept-Ranges": "bytes", "ETag": etag, "Last-Modified": formatdate(stat.st_mtime, usegmt=True), "Cache-Control": "no-cache"}
        content_type = MIME.get(full.suffix.lower(), "application/octet-stream")
        range_header = self.headers.get("Range")
        if not range_header and self.headers.get("If-None-Match") == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            return
        selected = parse_range(range_header, size) if range_header else None
        if selected == "bad":
            self._send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", content_type, {**headers, "Content-Range": f"bytes */{size}"}, head=head)
            return
        if selected is None:
            first, last, status = 0, size - 1, HTTPStatus.OK
        else:
            first, last = selected  # type: ignore[misc]
            status = HTTPStatus.PARTIAL_CONTENT
            headers["Content-Range"] = f"bytes {first}-{last}/{size}"
        length = max(0, last - first + 1)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if head or length == 0:
            return
        with full.open("rb") as handle:
            handle.seek(first)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def make_server(page_dir: Path, state_path: Path, host: str = "127.0.0.1", port: int = 8768, verbose: bool = False) -> GoldServer:
    """A ready (bound, not yet serving) server; `port=0` picks a free port. Used by `run`, the browser test and scripts."""
    return GoldServer((host, port), Path(page_dir), Path(state_path), verbose=verbose)


def describe(server: GoldServer) -> str:
    host, port = server.server_address[:2]
    shown = host if host not in ("0.0.0.0", "") else "127.0.0.1"
    lines = [
        f"idgold server listening on http://{shown}:{port}/",
        f"  page : {server.page_dir.resolve()}",
        f"  state: {server.state_paths['main']}   (blind: {server.state_paths['blind']})",
        f"  open : http://{shown}:{port}/index.html   blind mode: http://{shown}:{port}/index.html?mode=blind",
    ]
    if server.restrict_host:
        lines.append(f"  from another computer: ssh -L {port}:127.0.0.1:{port} <user>@<this-host>   then open http://127.0.0.1:{port}/index.html there")
    else:
        lines.append(f"  WARNING: listening on {host}, there is no login: anyone who can reach this port can read the page and change the progress (an ssh tunnel to the default 127.0.0.1 is safer)")
    lines.append("  Ctrl-C to stop")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    try:
        server = make_server(args.page, args.state, args.host, args.port, args.verbose)
    except (progress.StateError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    def stop(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, stop)
    print(describe(server), flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        server.server_close()
    return 0


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "server",
        help="serve the check page and save progress to a file",
        description="Serve a check page directory and keep the progress in a state file (written atomically, every save also copied to <state>.history/). "
        "Blind-mode progress goes to <state stem>.blind.json. Usage: idgold server --page DIR --state FILE [--host 127.0.0.1] [--port 8768]",
    )
    parser.add_argument("--page", type=Path, required=True, help="page directory (index.html, data.js, frames.js, clips/)")
    parser.add_argument("--state", type=Path, required=True, help="progress file to read and keep (created on the first save)")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1; other addresses have no login)")
    parser.add_argument("--port", type=int, default=8768, help="port (default 8768; 0 picks a free one)")
    parser.add_argument("--verbose", action="store_true", help="log every request to stderr")
    parser.set_defaults(func=run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="idgold")
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["server", *(sys.argv[1:] if argv is None else argv)])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
