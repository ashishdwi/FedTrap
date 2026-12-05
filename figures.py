"""Draw the four result figures of the paper into figures/.

Usage:  python figures.py [results_dir]
"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import analysis as an, os
from sklearn.decomposition import PCA
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
                     "font.family": "serif", "pdf.fonttype": 42})
RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = "figures/"; os.makedirs(OUT, exist_ok=True)
df, raw = an.load_results(RES)
B = df[(df.method != "fedtrap") | (df.variant == "full")]
def pick(ds, m, a, eps, seed=0, alpha=0.5):
    c = B[(B.dataset == ds) & (B.method == m) & (B.attack == a) & np.isclose(B.eps, eps) & (B.seed == seed) & (B.noisy_frac == 0)]
    if ds == "cifar10": c = c[c.alpha == alpha]
    return raw[c.iloc[0].run_id] if len(c) else None
C, N = an.METHOD_COLOR, an.METHOD_NAME

# Fig: prototype trajectories (CIFAR-10, steering, seed 0)
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ax, m, title in [(axes[0], "fedproto", "(a) FedProto (no defence)"), (axes[1], "fedtrap", "(b) FedTRAP")]:
    r = pick("cifar10", m, "steer", 0.2); tr = r["traj"]; mal = set(r["malicious"])
    pts = [np.array(t["global"]) for t in tr if t["global"]] + [np.array(v) for t in tr for v in t["clients"].values()]
    pca = PCA(2).fit(np.stack(pts))
    for k in sorted({int(k) for t in tr for k in t["clients"]}):
        seq = np.array([t["clients"][str(k)] for t in tr if str(k) in t["clients"]])
        q = pca.transform(seq)
        ax.plot(q[:, 0], q[:, 1], color="#d62728" if k in mal else "0.72", lw=1.1 if k in mal else 0.5, zorder=3 if k in mal else 1)
    gq = pca.transform(np.stack([np.array(t["global"]) for t in tr if t["global"]]))
    ax.plot(gq[:, 0], gq[:, 1], color="#1f77b4", lw=2.0, zorder=4)
    ax.scatter(gq[-1, 0], gq[-1, 1], color="#1f77b4", s=18, zorder=5)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
from matplotlib.lines import Line2D
axes[1].legend([Line2D([], [], color="0.72"), Line2D([], [], color="#d62728"), Line2D([], [], color="#1f77b4", lw=2)],
               ["honest clients", "malicious clients", "global prototype"], fontsize=7, frameon=False, loc="best")
fig.savefig(OUT + "fig_trajectories.pdf"); plt.close(fig)

# Fig: robustness vs malicious fraction
sub = B[(B.dataset == "cifar10") & (B.alpha == 0.5) & (B.noisy_frac == 0) & (B.seed == 0)]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
clean = sub[sub.attack == "none"].groupby("method").acc_proto.mean()
for ax, a, t in [(axes[0], "steer", "(a) Trajectory steering"), (axes[1], "adaptive", "(b) Adaptive attack")]:
    for m in ["fedproto", "krum", "geomed", "fedtrap"]:
        s = sub[(sub.attack == a) & (sub.method == m)].groupby("eps").acc_proto.mean()
        s = pd_s = __import__("pandas").concat([__import__("pandas").Series({0.0: clean[m]}), s]).sort_index()
        ax.plot(s.index * 100, s.values, marker="o", ms=3, lw=2 if m == "fedtrap" else 1.1, color=C[m], label=N[m])
    ax.set_title(t); ax.set_xlabel("Malicious clients (%)"); ax.set_ylabel("Accuracy (%)"); ax.set_xticks([0, 10, 20, 30, 40])
axes[0].legend(fontsize=7, frameon=False, loc="lower left")
fig.savefig(OUT + "fig_eps_sweep.pdf"); plt.close(fig)

# Fig: accuracy over rounds + trust trajectories
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
for m in an.METHOD_ORDER:
    r = pick("cifar10", m, "steer", 0.2)
    if r:
        h = r["history"]
        axes[0].plot([x["round"] for x in h], [x["acc_proto"] * 100 for x in h], marker="o", ms=2.5,
                     lw=2 if m == "fedtrap" else 1, color=C[m], label=N[m])
axes[0].set_title("(a) Accuracy, CIFAR-10"); axes[0].set_xlabel("Round"); axes[0].set_ylabel("Accuracy (%)")
axes[0].legend(fontsize=5.5, frameon=False)
for ax, ds, eps, t in [(axes[1], "cifar10", 0.2, "(b) Trust, CIFAR-10"), (axes[2], "fedisic2019", 0.22, "(c) Trust, Fed-ISIC2019")]:
    r = pick(ds, "fedtrap", "steer", eps); T = np.array(r["trust_history"]); mal = set(r["malicious"])
    for k in range(T.shape[1]):
        ax.plot(np.arange(1, len(T) + 1), T[:, k], color="#d62728" if k in mal else "0.6", lw=1.2 if k in mal else 0.6)
    ax.axhline(0.6, ls="--", lw=0.8, color="k"); ax.set_ylim(0, 1.05)
    ax.set_title(t); ax.set_xlabel("Round"); ax.set_ylabel("Trust")
fig.savefig(OUT + "fig_rounds_trust.pdf"); plt.close(fig)

# Fig: count dilemma (CIFAR-10) and held-out CIFAR-100
df=an.load_results(RES)[0]; df=df[df.variant.isin(['','full'])]
fig,axes=plt.subplots(1,2,figsize=(7.0,2.8),gridspec_kw=dict(width_ratios=[1,1.35]))
# (a) count dilemma scatter, CIFAR-10 seeds 0-2
c=df[(df.dataset=='cifar10')&(df.alpha==0.5)&(df.noisy_frac==0)&(df.seed<=2)&(df.eps.isin([0,0.2]))]
c=c.groupby(['method','attack','seed']).acc_proto.mean().groupby(['method','attack']).mean().unstack()
ax=axes[0]
lab={'fedproto':'FedProto','fedproto_uniform':'Unweighted mean','geomed':'Geo. median','geomed_w':'Count-wtd GM','clip_geomed':'Count-capped GM',
 'cclip':'Centered clip.','bulyan':'Bulyan','flame':'FLAME','median':'Median','trimmed':'Trimmed mean','krum':'Multi-Krum','fedtrap':'FedTRAP'}
for m in lab:
    if m not in c.index or m=='foolsgold': continue
    x=c.loc[m,'none']; y=c.loc[m,['classswap','steer','adaptive']].min()
    col='#1f77b4' if m=='fedtrap' else ('#d62728' if m in('fedproto','geomed_w') else '0.45')
    ax.scatter(x,y,s=40 if m=='fedtrap' else 18,color=col,zorder=3)
    off={'fedtrap':(-12,-12),'fedproto':(-34,-3),'geomed_w':(-58,4),'clip_geomed':(-30,-11)}
    if m in off: ax.annotate(lab[m],(x,y),xytext=off[m],textcoords='offset points',fontsize=6.5,color=col)
ax.annotate('8 robust aggregators\n(no counts, clipping,\nBulyan, FLAME, ...)',(63.1,59.6),xytext=(14,-48),textcoords='offset points',fontsize=6.5,color='0.45',ha='center',arrowprops=dict(arrowstyle='-',color='0.6',lw=0.5))
ax.set_xlabel('Accuracy without attack (%)'); ax.set_ylabel('Worst accuracy under attack (%)')
ax.set_title('(a) Count dilemma, CIFAR-10')
# (b) CIFAR-100 bars
d=df[df.dataset=='cifar100'].groupby(['method','attack','seed']).acc_proto.mean().groupby(['method','attack']).agg(['mean','std'])
atts=['none','signflip','classswap','steer','adaptive','scoreaware']; xl=['None','Sign-\nflip','Class-\nswap','Steer-\ning','Adap-\ntive','Score-\naware']
ms=['fedproto','krum','geomed','cclip','fedtrap']; ml=['FedProto','Multi-Krum','Geo. median','Centered clip.','FedTRAP']
cols=['#d62728','0.75','0.55','0.35','#1f77b4']
ax=axes[1]; w=0.16; xs=np.arange(len(atts))
for i,(m,l,cc) in enumerate(zip(ms,ml,cols)):
    v=[d.loc[(m,a),'mean'] for a in atts]; e=[d.loc[(m,a),'std'] for a in atts]
    ax.bar(xs+(i-2)*w,v,w,yerr=e,color=cc,label=l,error_kw=dict(lw=0.6,capsize=1))
ax.set_xticks(xs); ax.set_xticklabels(xl,fontsize=7); ax.set_ylim(10,36); ax.set_ylabel('Accuracy (%)')
ax.set_title('(b) Held-out CIFAR-100 (3 seeds)'); ax.legend(fontsize=6.5,frameon=False,ncol=5,loc='upper center',bbox_to_anchor=(0.5,-0.12))
fig.tight_layout(); fig.savefig(OUT + 'fig_dilemma_c100.pdf'); plt.close(fig)
print("figures written to", OUT)
