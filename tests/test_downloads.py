"""Offline HTTP simulations: interruption, range handling and ZIP validation."""

import io
import json
import re
import zipfile

import pytest
import requests

from tsbench.downloads import DownloadError, download_archive, validate_archive

URL = "https://example.invalid/Coffee.zip"
SPLITS = ["Coffee_TRAIN.ts", "Coffee_TEST.ts"]


def archive_bytes(extra=b""):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as bundle:
        for split in SPLITS:
            bundle.writestr(split, "@classLabel true A B\n@data\n1,2:A\n")
        bundle.writestr("extra.bin", extra)
    return output.getvalue()


class Response:
    def __init__(self, data, status, headers, fail_after=None):
        self.data, self.status_code, self.headers = data, status, headers
        self.fail_after = fail_after
        self.url = URL

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, _):
        if self.fail_after is not None:
            yield self.data[: self.fail_after]
            raise requests.ConnectionError("simulated interrupted connection")
        yield self.data


class Server:
    def __init__(
        self, data, *, ignore_range=False, interruptions=0, etag='"v1"', malformed_range=False
    ):
        self.data = data
        self.ignore_range = ignore_range
        self.interruptions = interruptions
        self.etag = etag
        self.malformed_range = malformed_range
        self.calls = []

    def get(self, url, *, headers, **_):
        assert url == URL
        self.calls.append(headers.copy())
        first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"]).groups())
        last = min(last, len(self.data) - 1)
        if self.ignore_range:
            data, status = self.data, 200
            result_headers = {"Content-Length": str(len(data)), "ETag": self.etag}
        else:
            data, status = self.data[first : last + 1], 206
            result_headers = {
                "Content-Range": f"bytes {first}-{last}/{len(self.data)}",
                "ETag": self.etag,
            }
            if self.malformed_range:
                result_headers["Content-Range"] = f"bytes {first + 1}-{last}/{len(self.data)}"
        failure = min(13, len(data)) if self.interruptions else None
        self.interruptions = max(0, self.interruptions - 1)
        return Response(data, status, result_headers, fail_after=failure)


def test_chunked_archive_is_verified_and_cached_without_network(tmp_path):
    data = archive_bytes(b"x" * 500)
    destination = tmp_path / "Coffee.zip"
    server = Server(data)
    result = download_archive(
        URL, destination, SPLITS, session=server, chunk_bytes=73, retry_delay=0
    )
    assert destination.read_bytes() == data
    assert result["total_bytes"] == len(data)
    assert result["downloaded_bytes"] == len(data)
    assert result["sha256"] == validate_archive(destination, SPLITS)
    assert len(server.calls) > 1
    assert server.calls[1]["If-Range"] == '"v1"'
    assert not destination.with_name("Coffee.zip.part").exists()
    assert not destination.with_name("Coffee.zip.part.meta.json").exists()
    server.calls.clear()
    cached = download_archive(URL, destination, SPLITS, session=server)
    assert cached["reused"] is True
    assert server.calls == []


def test_interrupted_prefix_resumes_in_a_later_invocation(tmp_path):
    data = archive_bytes(b"x" * 100)
    destination = tmp_path / "Coffee.zip"
    first_server = Server(data, interruptions=1)
    with pytest.raises(DownloadError, match="Partial bytes retained"):
        download_archive(
            URL,
            destination,
            SPLITS,
            session=first_server,
            chunk_bytes=73,
            max_retries=1,
            retry_delay=0,
        )
    part = destination.with_name("Coffee.zip.part")
    assert part.read_bytes() == data[:13]
    assert not destination.exists()
    server = Server(data)
    result = download_archive(
        URL, destination, SPLITS, session=server, chunk_bytes=73, retry_delay=0
    )
    assert server.calls[0]["Range"] == "bytes=13-85"
    assert server.calls[0]["If-Range"] == '"v1"'
    assert result["resumed"] is True
    assert destination.read_bytes() == data


def test_server_ignoring_range_replaces_prefix_instead_of_appending(tmp_path):
    data = archive_bytes()
    destination = tmp_path / "Coffee.zip"
    destination.with_name("Coffee.zip.part").write_bytes(b"wrong old prefix")
    destination.with_name("Coffee.zip.part.meta.json").write_text(
        json.dumps(
            {
                "url": URL,
                "etag": '"v1"',
                "total_bytes": len(data),
                "invalid": False,
            }
        ),
        encoding="utf-8",
    )
    result = download_archive(
        URL, destination, SPLITS, session=Server(data, ignore_range=True), retry_delay=0
    )
    assert destination.read_bytes() == data
    assert result["sha256"] == validate_archive(destination, SPLITS)


def test_changed_remote_etag_restarts_before_appending(tmp_path):
    data = archive_bytes()
    destination = tmp_path / "Coffee.zip"
    destination.with_name("Coffee.zip.part").write_bytes(b"old archive data")
    destination.with_name("Coffee.zip.part.meta.json").write_text(
        json.dumps(
            {
                "url": URL,
                "etag": '"old"',
                "total_bytes": len(data),
                "invalid": False,
            }
        ),
        encoding="utf-8",
    )
    server = Server(data, etag='"new"')
    download_archive(URL, destination, SPLITS, session=server, retry_delay=0)
    assert server.calls[0]["Range"].startswith("bytes=16-")
    assert server.calls[1]["Range"].startswith("bytes=0-")
    assert destination.read_bytes() == data


def test_complete_partial_without_validator_is_verified_and_finalized_offline(tmp_path):
    data = archive_bytes()
    destination = tmp_path / "Coffee.zip"
    destination.with_name("Coffee.zip.part").write_bytes(data)
    destination.with_name("Coffee.zip.part.meta.json").write_text(
        json.dumps(
            {
                "url": URL,
                "total_bytes": len(data),
                "invalid": False,
            }
        ),
        encoding="utf-8",
    )
    server = Server(data)
    result = download_archive(URL, destination, SPLITS, session=server)
    assert destination.read_bytes() == data
    assert result["resumed"] is True
    assert result["downloaded_bytes"] == 0
    assert server.calls == []


def test_incomplete_partial_without_validator_restarts_at_zero(tmp_path):
    data = archive_bytes()
    destination = tmp_path / "Coffee.zip"
    destination.with_name("Coffee.zip.part").write_bytes(b"old prefix")
    destination.with_name("Coffee.zip.part.meta.json").write_text(
        json.dumps(
            {
                "url": URL,
                "total_bytes": len(data),
                "invalid": False,
            }
        ),
        encoding="utf-8",
    )
    server = Server(data)
    download_archive(URL, destination, SPLITS, session=server, retry_delay=0)
    assert server.calls[0]["Range"].startswith("bytes=0-")
    assert destination.read_bytes() == data


def test_invalid_content_range_cannot_append_unverified_bytes(tmp_path):
    destination = tmp_path / "Coffee.zip"
    with pytest.raises(DownloadError, match="Content-Range"):
        download_archive(
            URL,
            destination,
            SPLITS,
            session=Server(archive_bytes(), malformed_range=True),
            max_retries=2,
            retry_delay=0,
        )
    assert not destination.exists()
    assert destination.with_name("Coffee.zip.part").read_bytes() == b""


def test_invalid_zip_does_not_replace_existing_destination(tmp_path):
    destination = tmp_path / "Coffee.zip"
    destination.write_bytes(b"keep this preexisting file")
    with pytest.raises(DownloadError, match="verified archive"):
        download_archive(
            URL, destination, SPLITS, session=Server(b"not a zip"), max_retries=2, retry_delay=0
        )
    assert destination.read_bytes() == b"keep this preexisting file"


def test_ambiguous_duplicate_splits_are_rejected(tmp_path):
    destination = tmp_path / "ambiguous.zip"
    with zipfile.ZipFile(destination, "w") as bundle:
        for split in SPLITS:
            bundle.writestr("first/" + split, "first")
        bundle.writestr("second/" + SPLITS[0], "different")
    with pytest.raises(ValueError, match="Ambiguous duplicate split"):
        validate_archive(destination, SPLITS)
