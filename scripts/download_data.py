"""Download the public SkillCorner, Metrica and DFL tracking data (about 3.6 GB).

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
# DFL / IDSSE (Bassek et al., 2025, doi 10.1038/s41597-025-04505-y), CC-BY 4.0
DFL = "https://huggingface.co/datasets/pysport/idsse-data/resolve/main/{0}_{1}.xml"
DFL_IDS = ["DFL-COM-000001_DFL-MAT-J03WMX", "DFL-COM-000001_DFL-MAT-J03WN1",
           "DFL-COM-000002_DFL-MAT-J03WOH", "DFL-COM-000002_DFL-MAT-J03WOY",
           "DFL-COM-000002_DFL-MAT-J03WPY", "DFL-COM-000002_DFL-MAT-J03WQQ",
           "DFL-COM-000002_DFL-MAT-J03WR9"]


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
    for m in DFL_IDS:
        short = m[-6:]
        jobs.append((DFL.format("DFL_02_01_matchinformation", m), f"{root}/dfl/{short}_match.xml"))
        jobs.append((DFL.format("DFL_04_03_positions_raw_observed", m), f"{root}/dfl/{short}_positions.xml"))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, jobs))
