"""Stage selected files from the official Kaggle ZIP using storage byte ranges."""

import io
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests


class ArchiveReader(io.RawIOBase):
    def __init__(self, url, size, *, block_size=16 * 1024 * 1024):
        origin = urlparse(url)
        if origin.scheme != "https" or origin.hostname != "storage.googleapis.com" or not origin.query:
            raise ValueError("Expected a signed Google Storage archive")
        self.url = url
        self.size = size
        self.block_size = block_size
        self.position = 0
        self.block_start = 0
        self.block = b""
        self.session = requests.Session()

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence]
        position = base + offset
        if position < 0:
            raise ValueError("Cannot seek before the archive start")
        self.position = position
        return position

    def read(self, length=-1):
        stop = self.size if length < 0 else min(self.position + length, self.size)
        chunks = []
        while self.position < stop:
            offset = self.position - self.block_start
            if not 0 <= offset < len(self.block):
                start = self.position
                end = min(start + self.block_size, self.size) - 1
                self.block = self.fetch(start, end)
                self.block_start = start
                offset = 0
            chunk = self.block[offset:offset + stop - self.position]
            chunks.append(chunk)
            self.position += len(chunk)
        return b"".join(chunks)

    def fetch(self, start, end):
        expected = f"bytes {start}-{end}/{self.size}"
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        for attempt in range(3):
            delay = 1 << attempt
            try:
                with self.session.get(self.url, headers=headers, stream=True, allow_redirects=False,
                                      timeout=(15, 60)) as response:
                    status = response.status_code
                    if status == 206 and response.headers.get("Content-Range") == expected:
                        chunk = response.content
                        if len(chunk) == end - start + 1:
                            return chunk
                        failure = "Truncated archive range"
                    elif status in (429, 500, 502, 503, 504):
                        failure = f"Archive range transfer failed (HTTP {status})"
                        retry_after = response.headers.get("Retry-After", "")
                        if retry_after.isdecimal():
                            delay = int(retry_after)
                    else:
                        raise OSError(f"Unexpected archive range response (HTTP {status})")
            except requests.RequestException as exc:
                failure = f"Archive transfer failed ({type(exc).__name__})"
            if attempt == 2 or delay > 60:
                raise OSError(failure)
            time.sleep(delay)

    def close(self):
        self.session.close()
        super().close()


def select_members(archive, task_ids):
    snapshots = {f"snapshots/{issue}.tgz" for issue in task_ids}
    members = [member for member in archive.infolist() if member.filename in snapshots
               or (Path(member.filename).parent.as_posix() == "wheels" and member.filename.endswith(".whl"))]
    filenames = {member.filename for member in members}
    if len(filenames) != len(members) or not snapshots <= filenames or filenames == snapshots:
        raise ValueError("The published archive has missing or repeated QUICK_20 inputs")
    return sorted(members, key=lambda member: member.header_offset)


def stage(spec, destination):
    with ArchiveReader(spec["url"], spec["size"]) as reader, zipfile.ZipFile(reader) as archive:
        members = select_members(archive, spec["task_ids"])
        for count, member in enumerate(members, 1):
            output = destination / member.filename
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name + ".part")
            try:
                # Reading through ZipExtFile verifies the published entry CRC.
                with archive.open(member) as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            if count % 10 == 0 or count == len(members):
                print(f"Staged {count}/{len(members)} published competition inputs", flush=True)


if __name__ == "__main__":
    plan = Path(sys.argv[1])
    spec = json.loads(plan.read_bytes())
    plan.unlink()
    stage(spec, Path(sys.argv[2]))
