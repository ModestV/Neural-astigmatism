"""Скачивание HF-датасета по списку файлов с повтором (без логина)."""

import json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

repo, out = sys.argv[1], sys.argv[2]
cur = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
files = []
while cur:
    r = urllib.request.urlopen(cur)
    files += [x for x in json.load(r) if x["type"] == "file"]
    m = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "")
    cur = m.group(1) if m else None
print(len(files), "files", flush=True)


def get(f):
    dst = os.path.join(out, f["path"])
    if os.path.exists(dst) and os.path.getsize(dst) == f["size"]:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for t in range(6):
        try:
            urllib.request.urlretrieve(
                f"https://huggingface.co/datasets/{repo}/resolve/main/{f['path']}", dst
            )
            if os.path.getsize(dst) == f["size"]:
                return
        except Exception as e:
            print("retry", f["path"], e, flush=True)
            time.sleep(3)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(get, files))
print("DONE", flush=True)
