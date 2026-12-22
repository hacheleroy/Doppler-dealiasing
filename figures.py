"""Recreate the figures from benchmark.py outputs."""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results")
NAVY, TEAL, RED, BLUE, GREY = "#16334a", "#007769", "#c54a2b", "#3968ac", "#5a7282"
plt.rcParams.update({
    "font.size": 10, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#a9b9c3",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 11,
    "legend.frameon": False, "axes.axisbelow": True, "grid.color": "#e0e9ed",
    "legend.fontsize": 9, "savefig.dpi": 180, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def main():
    with (OUT/"metrics.csv").open() as f:
        rows = {r["case"]:r for r in csv.DictReader(f)}
    ex = np.loadtxt(OUT/"example.csv", skiprows=1, delimiter=",")
    designs = [("uniform", "4 kHz", GREY), ("dual5", "4 / 5 kHz", RED),
               ("dual45", "4 / 4.5 kHz", TEAL)]
    fig = plt.figure(figsize=(10.2, 7.1), layout="constrained")
    g = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, 3.2), hspace=.06, wspace=.06)
    for i, (_, label, c) in enumerate(designs):
        ax = fig.add_subplot(g[i,:])
        if i == 0:
            ax.set_title("A    Velocity posterior for one 16-pulse realization", pad=10)
        v, p = ex[:,0], ex[:,i+1]
        ax.fill_between(v, 0, p, color=c, alpha=.25)
        ax.plot(v,p,color=c,lw=1.6)
        ax.axvline(1.4,color=NAVY, ls="--", lw=1)
        if i == 0:
            ax.text(1.37,p.max()*1.14,"Truth  +1.4 m/s",ha="right",va="bottom",fontsize=9)
        ax.set_xlim(-2,2)
        ax.set_ylim(0, p.max()*1.5)
        ax.set_yticks([0.,p.max()], ["0", f"{p.max():.3f}"])
        ax.set_ylabel(label, rotation=0, labelpad=44, ha="left", va="center", color=c, weight="bold")
        ax.tick_params(labelbottom=(i==2))
        if i==2:
            ax.set_xlabel("Axial velocity (m/s)   ·   y-axis shows probability per 2 mm/s bin")
    ax = fig.add_subplot(g[3,0])
    x = np.arange(5)
    ns = [2,4,8,16,32]
    for key,label,c in designs:
        ax.plot(x,[float(rows[f"{key}_{n}"]["mean_rmse"]) for n in ns],
                color=c, marker="o", label=label, lw=2, ms=5)
    ax.set_xticks(x,ns)
    ax.set(xlabel="Pulses per packet",ylabel="Posterior mean RMSE (m/s)",ylim=(0,1.22))
    ax.set_title("B    Timing and packet length",pad=12)
    ax.grid(axis="y")
    ax.legend(loc="lower left")
    ax = fig.add_subplot(g[3,1])
    keys = ["uniform_16","dual5_16","dual45_16","wrong_tissue"]
    width = np.array([float(rows[k]["width95"]) for k in keys])
    hit = np.array([float(rows[k]["coverage95"]) for k in keys])
    ax.axhline(.95,lw=1,ls="--",color=GREY)
    for i, (lab,c) in enumerate([(l,c) for _,l,c in designs]+[("Tissue fixed in model",RED)]):
        ax.scatter(width[i],hit[i],color=c,s=48,marker="o" if i<3 else "X")
        ax.annotate(lab,(width[i],hit[i]),xytext=[(-3,-17), (2,-17),(-2,-32),(7,0)][i],
                    textcoords="offset points",ha="right" if i==0 else "left",color=c,fontsize=9)
    ax.set(xlim=(0,3.8),ylim=(.2,1.03),yticks=[.25,.5,.75,.95],
           xlabel="Mean central 95% interval width (m/s)",ylabel="Empirical coverage")
    ax.set_title("C    Uncertainty at 16 pulses",pad=12)
    ax.grid(axis="y")
    save(fig,"doppler_benchmark")

    fig,axes = plt.subplots(1,2,figsize=(10,3.85),layout="constrained")
    labels = ["Kasai  ·  raw IQ", "Kasai  ·  centered", "Lag fit  ·  centered",
              "Bayes  ·  MAP", "Bayes  ·  mean", "Lag fit  ·  tissue known"]
    methods = ["raw_kasai_rmse","centered_kasai_rmse","centered_lag_fit_rmse",
               "map_rmse","mean_rmse","oracle_lag_fit_rmse"]
    ax=axes[0]
    for i,(label,m) in enumerate(zip(labels,methods)):
        val=float(rows["dual45_16"][m])
        ax.barh(i,val,color=[GREY,GREY,BLUE,TEAL,TEAL,"#9db7c7"][i],height=.62)
        ax.text(val+.02,i,f"{val:.3f}",va="center",fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0,1.34)
    ax.set_xlabel("Velocity RMSE (m/s)")
    ax.set_title("A    Same 16-pulse packets",pad=10)
    ax=axes[1]
    ax.plot([0,1],[0,1],ls="--",lw=1,c=GREY)
    for key,label,c in [("dual45_16","Matched motion",TEAL),
                        ("wrong_tissue","Tissue fixed in model",RED)]:
        data=np.genfromtxt(OUT/(key+".csv"),delimiter=",",names=True)
        conf=data["p_max"]
        ok=data["k_true"]==data["k_mode"]
        idx=np.array_split(np.argsort(conf,kind="stable"),8)
        ax.plot([conf[g].mean() for g in idx],[ok[g].mean() for g in idx],
                lw=1.2,c=c,marker="o",ms=5, label=label)
    ax.grid()
    ax.set(xlabel="Mean probability of selected alias order",ylabel="Fraction correct",
           xlim=(0,1.04),ylim=(0,1.04))
    ax.set_title("B    Alias reliability  ·  8 equal groups",pad=10)
    ax.legend(loc="upper left")
    save(fig,"doppler_controls")


if __name__ == "__main__":
    main()
