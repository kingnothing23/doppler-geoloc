"""Aircraft type -> engine class, for weighting passes by how tonal they are.

Build the table once with:  python -m doppler_geo.aircraft_db --download
(writes data/aircraft_class.csv.gz; without it every aircraft is "unknown",
and the confidence verdict can never say "located").

Built from the open tar1090-db (Mictronics database):
  aircraft.csv.gz      icao24;registration;typecode;...
  icao_aircraft_types2.js (gzip json)  typecode -> [name, ICAO desc e.g. 'L2T', wtc]
ICAO desc: 1st letter L/S/A/G/H/T (landplane, seaplane, amphibian, gyro,
helicopter, tiltrotor), digit = engines, last letter P/T/J/E (piston,
turboprop/turboshaft, jet, electric).

Classes used here:
  H  helicopter / gyro / tiltrotor   -> strong rotor tones (blade passage)
  P  piston propeller                -> strong tones
  T  turboprop                       -> strong tones
  J  jet                             -> mostly broadband, weak lines far away
  ?  unknown
"""
import csv, gzip, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(HERE, "..", "data", "aircraft_class.csv.gz")

# relative weight of a pass in the matched-filter score, by class
CLASS_WEIGHT = {"H": 1.0, "P": 1.0, "T": 1.0, "J": 0.3, "?": 0.6}
TONAL = {"H", "P", "T"}


def desc_to_class(desc: str) -> str:
    if not desc or len(desc) < 3:
        return "?"
    if desc[0] in "HGT":
        return "H"
    e = desc[-1]
    return {"P": "P", "T": "T", "J": "J", "E": "P"}.get(e, "?")


def build(aircraft_csv_gz, types_js_gz, out=DEFAULT_DB):
    types = json.loads(gzip.open(types_js_gz).read())
    n = 0
    with gzip.open(aircraft_csv_gz, "rt", errors="replace") as fi, \
            gzip.open(out, "wt", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["icao24", "typecode", "class"])
        for row in csv.reader(fi, delimiter=";"):
            if len(row) < 3 or not row[2]:
                continue
            tc = row[2].strip().upper()
            t = types.get(tc)
            cl = desc_to_class(t[1]) if isinstance(t, list) and len(t) > 1 else "?"
            if tc in ("BALL", "GLID", "ULAC", "GYRO"):
                cl = {"GYRO": "H"}.get(tc, "?")
            w.writerow([row[0].strip().lower(), tc, cl])
            n += 1
    return n


_cache = {}


def load(path=DEFAULT_DB):
    """icao24 (lowercase hex) -> (typecode, class)."""
    if path not in _cache:
        d = {}
        if not os.path.exists(path):
            import warnings
            warnings.warn(f"{path} not found: aircraft types unknown. "
                          "Build it with:  python -m doppler_geo.aircraft_db --download")
        if os.path.exists(path):
            with gzip.open(path, "rt") as f:
                r = csv.reader(f)
                next(r)
                for icao, tc, cl in r:
                    d[icao] = (tc, cl)
        _cache[path] = d
    return _cache[path]


def classify(icao24, db=None):
    db = load() if db is None else db
    return db.get(str(icao24).lower(), ("", "?"))


AIRCRAFT_URL = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/csv/aircraft.csv.gz"
TYPES_URL = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/master/db/icao_aircraft_types2.js"


def download_and_build(out=DEFAULT_DB):
    """Fetch the two tar1090-db files and build data/aircraft_class.csv.gz.
    The database itself is not shipped with this repository."""
    import tempfile, urllib.request
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        a, t = os.path.join(d, "aircraft.csv.gz"), os.path.join(d, "types.js")
        urllib.request.urlretrieve(AIRCRAFT_URL, a)
        urllib.request.urlretrieve(TYPES_URL, t)
        return build(a, t, out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1 or sys.argv[1] == "--download":
        print(download_and_build(), "aircraft ->", os.path.abspath(DEFAULT_DB))
    else:
        print(build(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else DEFAULT_DB), "aircraft")
