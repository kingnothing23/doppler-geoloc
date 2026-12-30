"""Extract the aircraft clips of the chosen sessions from audio.zip into
aerosonicdb/clips/<loc>_<session>/ and write a clip list with UTC start times.
Run from the repository root:  python aerosonicdb/extract_sessions.py
"""
import csv, os, zipfile, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__))
SESS = {("1", "5"), ("2", "18"), ("2", "24"), ("0", "12"), ("0", "10"), ("0", "2")}
rows = [r for r in csv.DictReader(open(os.path.join(HERE, "sample_meta.csv")))
        if r["class"] == "1" and (r["location"], r["session"]) in SESS]
z = zipfile.ZipFile(os.path.join(HERE, "audio.zip"))
names = {os.path.basename(n): n for n in z.namelist()}
out = []
for r in rows:
    local = dt.datetime.strptime(r["date"] + " " + r["time"], "%Y-%m-%d %H-%M-%S")
    off = dt.timedelta(hours=10, minutes=30) if local < dt.datetime(2023, 4, 2, 3) else dt.timedelta(hours=9, minutes=30)
    utc = local - off
    d = os.path.join(HERE, "clips", f"loc{r['location']}_s{int(r['session']):02d}")
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, r["filename"])
    if not os.path.exists(dst):
        with open(dst, "wb") as f:
            f.write(z.read(names[r["filename"]]))
    out.append({"session": f"loc{r['location']}_s{int(r['session']):02d}", "file": os.path.relpath(dst, HERE),
                "utc_start": utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "hex_id": r["hex_id"].lower(),
                "typedesig": r["typedesig"], "subclass": r["subclass"], "offset": r["offset"],
                "duration": r["duration"], "altitude_ft": r["altitude"]})
with open(os.path.join(HERE, "clips", "clips.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
print(len(out), "clips extracted")
