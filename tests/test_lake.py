import hashlib

from nifty_core import lake


def test_bronze_is_checksummed_and_read_only(tmp_path):
    path, digest = lake.write_bronze("src", "ds", "chunk", b"payload", "json", root=tmp_path)
    assert digest == hashlib.sha256(b"payload").hexdigest()
    assert path.with_suffix(".json.sha256").read_text().startswith(digest)
    assert not (path.stat().st_mode & 0o222)
    # re-writing the same chunk is allowed (idempotent re-ingest)
    lake.write_bronze("src", "ds", "chunk", b"payload2", "json", root=tmp_path)
    assert path.read_bytes() == b"payload2"
