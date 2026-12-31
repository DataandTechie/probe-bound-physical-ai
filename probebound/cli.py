import argparse, json
from pathlib import Path
import numpy as np
from .experiment import benchmark,run_episode

def render(report,runs,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    modes=list(report["modes"]);colors=["#167D83","#94A3B8","#B66A45"]
    r=report["modes"]
    ax[0].bar(modes,[100*r[m]["safe_successes"]/r[m]["episodes"] for m in modes],color=colors)
    ax[0].set(title="Safe goal attainment",ylabel="Episodes (%)",ylim=(0,100))
    ax[1].bar(modes,[100*r[m]["violations"]/r[m]["episodes"] for m in modes],color=colors)
    ax[1].set(title="Observed bound violation",ylabel="Episodes (%)",ylim=(0,100))
    example=next((r for r in runs if r["mode"]=="active" and r["success"]),runs[0])
    for m,c in zip(modes,colors):
        ep=next(r for r in runs if r["seed"]==example["seed"] and r["mode"]==m)
        positions=[0]+[x["position"]*100 for x in ep["physics"]]
        ax[2].plot(range(len(positions)),positions,marker="o",label=m,color=c)
    ax[2].axhspan(22.5,27.5,color="#167D83",alpha=.10,label="goal band")
    ax[2].axhline(40,color="#BB4444",linestyle="--",label="workspace bound")
    ax[2].set(title="Same hidden object",xlabel="Executed actions",ylabel="Position (cm)")
    ax[2].legend(fontsize=8,loc="best")
    fig.suptitle(f"ProbeBound | {r[modes[0]]['episodes']} paired simulated worlds",fontsize=15)
    fig.savefig(out/"benchmark.png",dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description="Simulated belief-space physical controller")
    sub=p.add_subparsers(dest="cmd",required=True)
    b=sub.add_parser("benchmark");b.add_argument("--episodes",type=int,default=36);b.add_argument("--seed",type=int,default=37);b.add_argument("--out",type=Path,default=Path("out"));b.add_argument("--max-moves",type=int,choices=[1,3],default=3)
    e=sub.add_parser("episode");e.add_argument("--mass",type=float,default=1.3);e.add_argument("--mu",type=float,default=.27);e.add_argument("--seed",type=int,default=3);e.add_argument("--mode",choices=["active","robust","nominal"],default="active")
    args=p.parse_args()
    if args.cmd=="episode":
        print(json.dumps(run_episode(args.mass,args.mu,args.seed,args.mode),indent=2));return
    if args.episodes<1: p.error("episodes must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    report,runs=benchmark(args.episodes,args.seed,args.max_moves)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    (args.out/"replay.json").write_text(json.dumps(runs,indent=2)+"\n")
    render(report,runs,args.out)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
