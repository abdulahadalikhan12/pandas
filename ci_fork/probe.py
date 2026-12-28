"""usage: probe.py dump FILE | probe.py compare OLD NEW"""
import itertools, pickle, sys, warnings
import numpy as np
import pandas as pd
import pandas._testing as tm

def data():
    base = [5, 3, 3, 9, 1, 7]
    out = {}
    for dt in ["int8","int16","int32","int64","uint8","uint16","uint32","uint64","float32","float64","complex128",
               "Int8","Int64","UInt8","Float32","Float64","int64[pyarrow]","double[pyarrow]"]:
        out[dt] = pd.Series(base, dtype=dt)
    for dt in ["float32","float64","Int64","Float64","int64[pyarrow]","double[pyarrow]"]:
        s = pd.Series(base, dtype=dt).copy(); s.iloc[3] = None; out[dt + "+na"] = s
    out["inf"] = pd.Series([np.inf, np.inf, 1.0, -np.inf, np.nan, 2.0])
    for u in ["s","ms","us","ns"]:
        d = pd.Series(pd.to_datetime(["2020-01-01","2020-01-03",None,"2020-02-01","2020-01-09","2021-01-01"])).dt.as_unit(u)
        out[f"dt64[{u}]"] = d
        out[f"td64[{u}]"] = d - pd.Timestamp("2020-01-01").as_unit(u)
        out[f"dt64tz[{u}]"] = d.dt.tz_localize("US/Eastern")
    out["period"] = pd.Series(pd.period_range("2020", periods=6, freq="M"))
    out["object_int"] = pd.Series(base, dtype=object)
    out["object_bool"] = pd.Series([True, False, True, True, False, False], dtype=object)
    out["str"] = pd.Series(list("abcdef"))
    out["sparse_int"] = pd.Series(pd.arrays.SparseArray(base))
    return out

def boolish():
    v = [True, False, False, True, True, False]
    out = {dt: pd.Series(v, dtype=dt) for dt in ["bool","boolean","bool[pyarrow]"]}
    out["sparse_bool"] = pd.Series(pd.arrays.SparseArray(v))
    out["categorical_bool"] = pd.Series(pd.Categorical(v))
    out["empty_bool"] = pd.Series([], dtype=bool)
    out["empty_boolean"] = pd.Series([], dtype="boolean")
    return out

def run(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = f()
        except Exception as e:
            r = f"{type(e).__name__}: {e}"
    return r, sorted({f"{x.category.__name__}: {x.message}" for x in w})

def results(d):
    keys = {"plain": [0,1,0,1,0,0], "na": [0,1,0,np.nan,0,1], "one": [0]*6}
    res = {}
    for (n, s), (k, key), p, sel in itertools.product(d.items(), keys.items(), [-7,-2,-1,0,1,2,7], ["series","frame","dup","mixed"]):
        key = key[:len(s)]
        s = s.rename("x"); s.attrs = {"k": 1}
        if sel == "series": o = s
        elif sel == "frame": o = s.to_frame()
        elif sel == "dup": o = pd.concat([s, s], axis=1)
        else: o = pd.DataFrame({"x": s, "i": np.arange(len(s)), "f": np.arange(len(s)) * 0.5})
        o.attrs = {"k": 1}
        r, w = run(lambda: o.groupby(key).diff(p))
        res[n, k, p, sel] = (r, w, None if isinstance(r, str) else dict(r.attrs))
    return res

def same(a, b):
    if a[1:] != b[1:] or type(a[0]) is not type(b[0]): return False
    if isinstance(a[0], str): return a[0] == b[0]
    try: tm.assert_equal(a[0], b[0], check_exact=True)
    except AssertionError: return False
    return True

if sys.argv[1] == "dump":
    with open(sys.argv[2], "wb") as f: pickle.dump((results(data()), results(boolish())), f)
else:
    (o, ob), (n, nb) = (pickle.load(open(p, "rb")) for p in sys.argv[2:4])
    bad = [k for k in o if not same(o[k], n[k])]
    print(f"NON-BOOLEAN: {len(o)} cases, {len(bad)} differ between old and new code")
    for k in bad[:20]: print("  DIFF", k, "\n   old", o[k], "\n   new", n[k])
    show = lambda r: r[0] if isinstance(r[0], str) else f"{r[0].tolist()} {r[0].dtype}"
    for name, s in boolish().items():
        for p in [1, 0, -1]:
            key = name, "one", p, "series"
            print(f"{name:17} periods={p:2}\n   old      {show(ob[key])}\n   new      {show(nb[key])}\n   ungrouped {show(run(lambda: s.diff(p)))}")
    # against Series.diff group by group
    chk = miss = 0
    for name in ["bool","boolean","bool[pyarrow]","empty_bool","empty_boolean"]:
        s = boolish()[name]
        for k, p in itertools.product(["plain","one"], [-7,-2,-1,0,1,2,7]):
            key = pd.Series({"plain":[0,1,0,1,0,0],"one":[0]*6}[k][:len(s)], dtype="int64")
            exp = pd.concat([s[key == g].diff(p) for g in key.unique()]).sort_index() if len(s) else s.diff(p)
            for sel in ["series","frame","dup","mixed"]:
                r = nb[name,k,p,sel][0]; chk += 1
                if isinstance(r, str): miss += 1; print("  RAISED", name, k, p, sel, r); continue
                cols = [r] if sel == "series" else [r.iloc[:, i] for i in range(2 if sel == "dup" else 1)]
                for c in cols:
                    ok = c.dtype == exp.dtype and [repr(x) for x in c] == [repr(x) for x in exp] and nb[name,k,p,sel][2] == {"k": 1}
                    if not ok: miss += 1; print("  MISMATCH", name, k, p, sel, c.tolist(), c.dtype, "expected", exp.tolist(), exp.dtype, nb[name,k,p,sel][1:])
    print(f"BOOLEAN: {chk} cases against Series.diff within each group (values, types, dtype, attrs), {miss} mismatches")
    warned = {w for k in nb for w in nb[k][1]}; print("warnings with the new code:", warned or "none")
    sys.exit(bool(bad or miss))
