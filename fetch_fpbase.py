import json, re, sys, time
import requests, pandas as pd

URL = "https://www.fpbase.org/api/proteins/?format=json"
HDR = {"User-Agent": "Mozilla/5.0 (compatible; research-fetch/1.0)"}
AA = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

def fetch():
    err = None
    for i in range(3):
        try:
            r = requests.get(URL, headers=HDR, timeout=120)
            r.raise_for_status()
            return r.content, r.json()
        except Exception as e:
            err = e; print("attempt", i + 1, "failed:", repr(e), file=sys.stderr); time.sleep(5)
    sys.exit(f"FETCH FAILED: {err!r}")

def num(x):
    try:
        v = float(x); return v if v == v else None
    except (TypeError, ValueError):
        return None

raw, data = fetch()
open("data/fpbase_raw.json", "wb").write(raw)
rows = []
for p in data:
    seq = (p.get("seq") or "").strip().upper()
    if not AA.match(seq): continue
    states = p.get("states") or []
    # pick first state that has a numeric em_max
    st = next((s for s in states if num(s.get("em_max")) is not None), None)
    if st is None: continue
    qy, ec, br = num(st.get("qy")), num(st.get("ext_coeff")), num(st.get("brightness"))
    if br is None and qy is not None and ec is not None: br = qy * ec / 1000
    rows.append(dict(name=p.get("name"), seq=seq, ex_max=num(st.get("ex_max")), em_max=num(st.get("em_max")),
                     qy=qy, ext_coeff=ec, brightness=br))
df = pd.DataFrame(rows).drop_duplicates("seq").reset_index(drop=True)
df.to_csv("data/fp_dataset.csv", index=False)
print("raw proteins", len(data), "rows", len(df), "with brightness", int(df.brightness.notna().sum()))
