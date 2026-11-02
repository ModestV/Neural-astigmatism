"""Докачка файла Google Drive кусками по Range с повтором (при Quota exceeded приходит HTML)."""

import os, sys, time, urllib.request

fid, dst, total = sys.argv[1], sys.argv[2], int(sys.argv[3])
url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
CH = 8 * 1024 * 1024
fails = 0
while True:
    have = os.path.getsize(dst) if os.path.exists(dst) else 0
    if have >= total:
        print("DONE", have, flush=True)
        break
    end = min(have + CH, total) - 1
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-{end}"})
    try:
        data = urllib.request.urlopen(req, timeout=120).read()
        if data[:15] == b"<!DOCTYPE html>" or len(data) != end - have + 1:
            raise RuntimeError("bad chunk %d" % len(data))
        with open(dst, "ab") as f:
            f.write(data)
        fails = 0
        print(have + len(data), flush=True)
    except Exception as e:
        fails += 1
        print("retry", fails, e, flush=True)
        if fails > 40:
            sys.exit(1)
        time.sleep(10)
