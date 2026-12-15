"""TabPFN's lead over TabJoint on TabICL prior tables against real tables."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "results/tabjoint_gpu")
from summarise import leads, read  # noqa: E402

S = Path(sys.argv[1])
probe = {}
for path in sorted(S.glob("shard*.json")):
    probe.update(read(path))
real_base = read(Path("results/real_baselines/evaluation.json"))
real_tuned = read(Path("results/tabjoint_gpu/tuned/real.json"))
keep = lambda d: {k: v for k, v in d.items() if k.split("/")[2] in ("64", "256")}  # noqa: E731


def table_leads(cells, model, rival="tabpfn", query="joint"):
    out = defaultdict(list)
    for k, v in cells.items():
        out[k.split("/")[0]].append(v["loglik"][rival][query] - v["loglik"][model][query])
    return {t: st.mean(x) for t, x in out.items()}


def over_copula(cells, model, query="joint"):
    return table_leads(cells, "copula" if False else model, rival="copula", query=query)


result = {}
for query in ("joint", "given", "single"):
    icl = table_leads(probe, "tabjoint", query=query)
    icl_causal = table_leads(probe, "causal", query=query)
    real = leads(keep(real_tuned), "tabjoint_tuned_single", keep(real_base), query)
    result[query] = {
        "tabicl tables": len(icl),
        "TabPFN lead over TabJoint, TabICL tables": round(st.median(icl.values()), 4),
        "TabPFN lead over causal head, TabICL tables": round(st.median(icl_causal.values()), 4),
        "TabPFN lead over TabJoint, real tables": round(st.median(real.values()), 4),
        "TabICL quartiles": [round(float(q), 3) for q in np.quantile(list(icl.values()), [0.25, 0.75])],
        "real quartiles": [round(float(q), 3) for q in np.quantile(list(real.values()), [0.25, 0.75])],
        "TabICL tables within 0.05": sum(v <= 0.05 for v in icl.values()),
        "TabJoint lead over copula, TabICL": round(st.median(
            (-x for x in table_leads(probe, "tabjoint", rival="copula", query=query).values())), 4),
    }
    if query == "joint":
        result["per table"] = {"tabicl": {k: round(v, 3) for k, v in icl.items()},
                               "real": {k: round(v, 3) for k, v in real.items()}}
print(json.dumps({k: v for k, v in result.items() if k != "per table"}, indent=1))
(S / "compare.json").write_text(json.dumps(result, indent=1))
