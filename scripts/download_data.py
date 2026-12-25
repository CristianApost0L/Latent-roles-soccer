"""Download the public SkillCorner and Metrica tracking data (about 1 GB).

    python scripts/download_data.py raw_data
"""
import os
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SKC = "opendata/master/data/matches/{0}/{0}_"
SKC_META = "https://raw.githubusercontent.com/SkillCorner/" + SKC + "match.json"
SKC_TRACK = "https://media.githubusercontent.com/media/SkillCorner/" + SKC + "tracking_extrapolated.jsonl"
METRICA = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_{0}/{1}"
IDS = ["2017461", "2015213", "2013725", "2011166", "2006229",
       "1996435", "1953632", "1925299", "1899585", "1886347"]


def fetch(job):
    url, path = job
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(path + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
        size, expected = f.tell(), r.headers.get("Content-Length")
    if expected and int(expected) != size:
        raise IOError(f"{path}: got {size} bytes, expected {expected}")
    os.replace(path + ".part", path)
    print(path, f"{size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "raw_data"
    jobs = []
    for m in IDS:
        jobs.append((SKC_META.format(m), f"{root}/skillcorner/{m}_match.json"))
        jobs.append((SKC_TRACK.format(m), f"{root}/skillcorner/{m}_tracking_extrapolated.jsonl"))
    for g in (1, 2):
        for side in ("Home", "Away"):
            name = f"Sample_Game_{g}_RawTrackingData_{side}_Team.csv"
            jobs.append((METRICA.format(g, name), f"{root}/metrica/{name}"))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, jobs))
