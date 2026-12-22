"""Paired packet bootstrap and numerical checks on the saved simulation."""
import json

import numpy as np
from benchmark import OUT, SEED


def main():
    report = {}
    packets = {}
    rng = np.random.default_rng(SEED + 3)
    idx = rng.integers(512, size=(5000,512))
    for key in ["uniform_16","dual5_16","dual45_16","wrong_tissue"]:
        d = np.genfromtxt(OUT/(key+".csv"), delimiter=",",names=True)
        assert len(d)==512
        packets[key] = d
        report[key] = {}
        for label,metric in [
            ("rmse", (d["mean"]-d["truth"])**2),
            ("correct", d["k_true"]==d["k_mode"]),
            ("covered", (d["q025"]<=d["truth"]) & (d["q975"]>=d["truth"]))]:
            values = metric[idx].mean(axis=1)
            if label == "rmse":
                values = np.sqrt(values)
            report[key][label] = np.quantile(values,[.025,.975]).tolist()
    a, b = packets["uniform_16"],packets["dual45_16"]
    np.testing.assert_array_equal(a["truth"],b["truth"])
    np.testing.assert_array_equal(b["raw_kasai"],packets["wrong_tissue"]["raw_kasai"])
    diff = ((b["k_true"]==b["k_mode"]).astype(float)-(a["k_true"]==a["k_mode"]))
    report["paired_change_alias_accuracy"] = np.quantile(
        diff[idx].mean(axis=1), [.025,.975]).tolist()
    print(json.dumps(report,indent=2))
    (OUT/"bootstrap95.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
