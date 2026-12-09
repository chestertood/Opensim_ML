"""Pull only the drop-jump (DJ) trials out of the 6.7 GB Figshare zip with HTTP Range reads.

Dataset: Motion capture data of six jump-landing tasks, fatigued and non-fatigued, after ACL injury
(Sci Data 2025, doi:10.6084/m9.figshare.28890545.v1, CC BY 4.0).

    python fetch_dj.py list            # list DJ entries
    python fetch_dj.py get s01 [s02]   # extract those subjects' DJ + static.c3d to data_acl_landing/
    TASK=CMJ python fetch_dj.py get s01   # same for another task
"""
import io
import os
import sys
import urllib.request
import zipfile

URL = "https://ndownloader.figshare.com/files/54041180"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_acl_landing")


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range, enough for zipfile."""

    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}))
        self.url = r.geturl()  # signed S3 URL after redirect
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = [off, self.pos + off, self.size + off][whence]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        try:
            data = self._get(self.pos, end)
        except urllib.error.HTTPError as e:  # signed S3 URL expired -> sign again once
            if e.code != 403:
                raise
            self.url = RemoteFile(URL).url
            data = self._get(self.pos, end)
        self.pos += len(data)
        return data

    def _get(self, a, b):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
        return urllib.request.urlopen(req).read()


TASK = os.environ.get("TASK", "DJ")  # DJ, CMJ, SLH, MRH, COH


def dj_entries(z):
    return [i for i in z.infolist() if f"_{TASK}_" in os.path.basename(i.filename) or f"/{TASK}." in i.filename]


if __name__ == "__main__":
    z = zipfile.ZipFile(RemoteFile(URL))  # ponytail: one HTTP request per read, fine for a few trials
    items = dj_entries(z)
    if sys.argv[1:2] == ["list"]:
        print(len(z.infolist()), "entries total,", len(items), "DJ")
        for i in items:
            print(f"{i.file_size / 1e6:8.2f} MB  {i.filename}")
    elif sys.argv[1:2] == ["get"]:
        subjects = sys.argv[2:]
        for i in items + [i for i in z.infolist() if i.filename.endswith("/static.c3d")]:
            if any(f"/sub{s[1:]}/" in i.filename for s in subjects):
                dst = os.path.join(OUT, i.filename.replace("/", os.sep))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(z.read(i))  # zipfile checks CRC, so a bad range read fails loudly
                print("saved", dst)
    else:
        print(__doc__)
