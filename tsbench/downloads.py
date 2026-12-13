"""Resumable, verified public ZIP downloads without a new dependency.

Partial files use ``<destination>.part`` with adjacent ``.part.meta.json``.
Validators and the actual local prefix length are used when resuming. A server
that ignores Range is handled by restarting its full body, never appending it.
Only a complete ZIP passing CRC and required-file checks replaces destination.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import requests

from .storage import replace_file


class DownloadError(RuntimeError):
    """An incomplete or invalid archive, with its partial path retained."""


class _ProtocolError(ValueError):
    pass


def _write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    replace_file(temporary, path)


@contextmanager
def _download_lock(destination, timeout=30):
    """Protect a cache entry from simultaneous downloader processes."""
    lock_path = destination.with_name(destination.name + ".download.lock")
    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        started = time.monotonic()
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() - started >= timeout:
                    raise DownloadError(
                        f"Another process is downloading {destination}; retry later"
                    ) from exc
                time.sleep(0.1)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def validate_archive(path, expected_filenames=None):
    """Read every entry for CRC verification and validate requested split names."""
    expected = {str(name).lower() for name in (expected_filenames or ())}
    with zipfile.ZipFile(path) as bundle:
        names = set()
        for item in bundle.infolist():
            portable = item.filename.replace("\\", "/")
            relative = PurePosixPath(portable)
            if relative.is_absolute() or ".." in relative.parts or ":" in portable:
                raise ValueError(f"Unsafe path in archive: {item.filename!r}")
            if item.is_dir():
                continue
            basename = relative.name.lower()
            if basename in names and basename in expected:
                raise ValueError(f"Ambiguous duplicate split in archive: {basename}")
            names.add(basename)
        missing = expected - names
        if missing:
            raise ValueError(f"Archive has no required files: {sorted(missing)}")
        bad_file = bundle.testzip()
        if bad_file:
            raise zipfile.BadZipFile(f"ZIP CRC check failed for {bad_file}")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _if_range(meta):
    etag = meta.get("etag")
    if etag and not etag.lstrip().startswith("W/"):
        return etag
    return meta.get("last_modified")


def _new_meta(url, response, total):
    return dict(
        url=url,
        final_url=getattr(response, "url", url) or url,
        etag=response.headers.get("ETag"),
        last_modified=response.headers.get("Last-Modified"),
        total_bytes=total,
        invalid=False,
    )


def _identity_changed(meta, response, total):
    if meta.get("total_bytes") is not None and total is not None and meta["total_bytes"] != total:
        return True
    for key, header in [("etag", "ETag"), ("last_modified", "Last-Modified")]:
        if meta.get(key) and response.headers.get(header) and meta[key] != response.headers[header]:
            return True
    return False


def download_archive(
    url,
    destination,
    expected_filenames=None,
    *,
    session=None,
    chunk_bytes=2 * 1024**2,
    max_retries=4,
    timeout=(20, 120),
    retry_delay=1.0,
    lock_timeout=30,
):
    """Download a valid ZIP atomically, retaining a resumable prefix on interruption.

    ``session`` can be an injected requests-compatible session for offline tests.
    HTTP Range responses require a valid Content-Range. Interrupted valid prefix
    bytes are kept even for KeyboardInterrupt. Cross-call resume requires a
    strong ETag or Last-Modified; without either, a safe restart is necessary.
    Existing valid ZIPs are verified and reused. Invalid existing destinations
    are left untouched until a correct replacement is ready.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if chunk_bytes < 1 or max_retries < 1:
        raise ValueError("chunk_bytes and max_retries must be positive")
    own_session = session is None
    client = session or requests.Session()
    try:
        with _download_lock(destination, timeout=lock_timeout):
            return _download_locked(
                url,
                destination,
                expected_filenames,
                client,
                chunk_bytes,
                max_retries,
                timeout,
                retry_delay,
            )
    finally:
        if own_session:
            client.close()


def _download_locked(
    url, destination, expected, client, chunk_bytes, max_retries, timeout, retry_delay
):
    if destination.is_file():
        try:
            digest = validate_archive(destination, expected)
            return dict(
                url=url,
                final_url=url,
                sha256=digest,
                total_bytes=destination.stat().st_size,
                reused=True,
                resumed=False,
                downloaded_bytes=0,
            )
        except (OSError, ValueError, zipfile.BadZipFile):
            pass  # Preserve a bad destination until the verified replacement exists.
    part = destination.with_name(destination.name + ".part")
    meta_path = destination.with_name(destination.name + ".part.meta.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            meta = {}
    except (OSError, ValueError):
        meta = {}
    # A complete local archive can be CRC-verified without a remote validator.
    # Keep it after an interruption between the last write and atomic rename.
    # Incomplete prefixes still require a validator before any bytes are appended.
    complete_local = (
        part.is_file()
        and meta.get("total_bytes") is not None
        and part.stat().st_size == meta["total_bytes"]
    )
    can_resume = (
        part.is_file()
        and meta.get("url") == url
        and not meta.get("invalid")
        and (_if_range(meta) or complete_local)
    )
    if not can_resume:
        part.write_bytes(b"")
        meta = dict(url=url, total_bytes=None, invalid=False)
        _write_json(meta_path, meta)
    initial_offset = part.stat().st_size
    downloaded = 0
    failures = 0
    invalid_archives = 0
    errors = []
    while True:
        offset = part.stat().st_size
        total = meta.get("total_bytes")
        if total is not None and offset == total:
            try:
                digest = validate_archive(part, expected)
            except (OSError, ValueError, zipfile.BadZipFile) as exc:
                failures += 1
                invalid_archives += 1
                errors.append(f"{type(exc).__name__}: {exc}")
                meta["invalid"] = True
                _write_json(meta_path, meta)
                if failures >= max_retries or invalid_archives >= max_retries:
                    break
                part.write_bytes(b"")
                meta = dict(url=url, total_bytes=None, invalid=False)
                _write_json(meta_path, meta)
                continue
            try:
                replace_file(part, destination)
                meta_path.unlink(missing_ok=True)
            except OSError as exc:
                raise DownloadError(
                    f"Archive was verified but could not replace {destination}; "
                    f"complete bytes retained in {part}: {exc}"
                ) from exc
            return dict(
                url=url,
                final_url=meta.get("final_url", url),
                etag=meta.get("etag"),
                last_modified=meta.get("last_modified"),
                sha256=digest,
                total_bytes=total,
                reused=False,
                resumed=bool(initial_offset),
                downloaded_bytes=downloaded,
            )
        if total is not None and offset > total:
            part.write_bytes(b"")
            meta = dict(url=url, total_bytes=None, invalid=False)
            _write_json(meta_path, meta)
            offset = 0
        request_end = offset + chunk_bytes - 1
        if meta.get("total_bytes") is not None:
            request_end = min(request_end, meta["total_bytes"] - 1)
        headers = {
            "Accept-Encoding": "identity",
            "Range": f"bytes={offset}-{request_end}",
            "User-Agent": "InceptionTime-dataset-downloader/1.0",
        }
        if offset and _if_range(meta):
            headers["If-Range"] = _if_range(meta)
        try:
            with client.get(url, stream=True, timeout=timeout, headers=headers) as response:
                if response.status_code == 416:
                    match = re.fullmatch(
                        r"bytes \*/(\d+)", response.headers.get("Content-Range", "")
                    )
                    if match and offset == int(match.group(1)):
                        meta["total_bytes"] = offset
                        _write_json(meta_path, meta)
                        continue
                    raise _ProtocolError(
                        "Range rejected; response does not confirm a complete local prefix"
                    )
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity").lower() not in {
                    "",
                    "identity",
                }:
                    raise _ProtocolError(
                        "Archive response was content-encoded despite identity request"
                    )
                if response.status_code == 206:
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                    )
                    if not match:
                        raise _ProtocolError("Missing or invalid Content-Range")
                    first, last, total = map(int, match.groups())
                    if first != offset or last < first or last > request_end or last >= total:
                        raise _ProtocolError(
                            "Content-Range does not match the requested archive prefix"
                        )
                    if offset and _identity_changed(meta, response, total):
                        # A changed representation cannot be appended to old bytes.
                        part.write_bytes(b"")
                        meta = _new_meta(url, response, total)
                        _write_json(meta_path, meta)
                        failures += 1
                        if failures >= max_retries:
                            errors.append("Remote archive kept changing during download")
                            break
                        continue
                    expected_bytes = last - first + 1
                    mode = "ab"
                elif response.status_code == 200:
                    # Servers without ranges (or changed If-Range validators) send
                    # a complete new representation, which must replace the prefix.
                    value = response.headers.get("Content-Length")
                    total = int(value) if value is not None else None
                    expected_bytes = total
                    mode = "wb"
                else:
                    raise _ProtocolError(f"Unexpected archive HTTP status {response.status_code}")
                meta = _new_meta(url, response, total)
                _write_json(meta_path, meta)  # Persist identity before writing any bytes.
                written = 0
                with part.open(mode) as output:
                    for block in response.iter_content(64 * 1024):
                        if not block:
                            continue
                        if expected_bytes is not None and written + len(block) > expected_bytes:
                            raise _ProtocolError("Archive body exceeds declared range/length")
                        output.write(block)
                        written += len(block)
                        downloaded += len(block)
                if expected_bytes is not None and written != expected_bytes:
                    raise _ProtocolError("Archive body ended before declared range/length")
                if response.status_code == 200 and total is None:
                    meta["total_bytes"] = part.stat().st_size
                    _write_json(meta_path, meta)
                failures = 0
        except (requests.RequestException, OSError, ValueError) as exc:
            failures += 1
            errors.append(f"{type(exc).__name__}: {exc}")
            if failures >= max_retries:
                break
            if retry_delay:
                time.sleep(min(retry_delay * failures, 10))
    raise DownloadError(
        f"Could not download a verified archive from {url}. "
        f"Partial bytes retained in {part} ({part.stat().st_size} bytes). "
        "Run the same command to resume, or supply the original TRAIN/TEST .ts files. "
        + " | ".join(errors[-max_retries:])
    )
