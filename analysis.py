"""Turn the per-run JSON files into journal tables (CSV + LaTeX), figures (PDF + PNG) and a results-section draft."""
import os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHOD_ORDER = ["fedproto", "fedproto_uniform", "clip_mean", "median", "trimmed", "krum", "bulyan", "geomed", "geomed_w",
                "clip_geomed", "cclip", "foolsgold", "flame", "fedtrap"]
METHOD_COLOR = {"fedproto": "#1f77b4", "median": "#ff7f0e", "trimmed": "#2ca02c", "krum": "#9467bd",
                "geomed": "#8c564b", "fedtrap": "#d62728", "fedproto_uniform": "#17becf", "clip_mean": "#7f7f7f",
                "geomed_w": "#bcbd22", "clip_geomed": "#e377c2", "cclip": "#393b79", "bulyan": "#637939",
                "flame": "#8c6d31", "foolsgold": "#843c39"}
METHOD_NAME = {"fedproto": "FedProto (mean)", "median": "Coord. median", "trimmed": "Trimmed mean",
               "krum": "Multi-Krum", "geomed": "Geo. median (RFA)", "fedtrap": "FedTRAP (ours)",
               "fedproto_uniform": "FedProto (uniform)", "clip_mean": "FedProto (clipped counts)",
               "geomed_w": "Geo. median (count-weighted)", "clip_geomed": "Geo. median (clipped counts)",
               "cclip": "Centered clipping", "bulyan": "Bulyan", "flame": "FLAME-style", "foolsgold": "FoolsGold"}
ATTACK_ORDER = ["none", "absent", "gaussian", "signflip", "alie", "classswap", "steer", "adaptive", "scoreaware", "single",
                "offdir", "onoff", "late"]
ATTACK_NAME = {"none": "No attack", "gaussian": "Gaussian", "signflip": "Sign-flip", "alie": "ALIE",
               "classswap": "Class-swap", "steer": "Traj. steering", "adaptive": "Adaptive", "absent": "Absent (control)",
               "scoreaware": "Score-aware", "single": "Single-class", "offdir": "Off-direction", "onoff": "On-off",
               "late": "Late start"}

LAST_K = 2   # number of final evaluations averaged for the reported accuracy
FEDTRAP_LATEST_ONLY = True

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def variant_label(ft):
    if not ft:
        return "full"
    parts = []
    for k, v in sorted(ft.items()):
        if k == "w_D" and v > 0:
            parts.append("with D (deviation score)")
        elif k.startswith("w_") and v == 0:
            parts.append("w/o " + k[2:])
        elif k == "beta" and v == 0:
            parts.append("w/o reputation")
        elif k == "sharp" and v == 0:
            parts.append("w/o trust sharpening")
        elif k == "count_clip" and v == 0:
            parts.append("w/o count clipping")
        elif k == "anchor" and v == "global":
            parts.append("w/o robust anchor (scores vs. last global prototypes)")
        elif k == "size_aware" and v is False:
            parts.append("w/o size-aware penalties")
        elif k == "use_geomed" and v is False:
            parts.append("mean instead of geo-median")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def load_results(results_dir):
    rows, raw = [], {}
    for p in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        if "config" not in r or not r.get("final"):
            continue
        c = r["config"]; det = r.get("detection", {})
        rows.append(dict(run_id=r["run_id"], algo_version=c.get("algo_version", "v1"), dataset=c["dataset"], alpha=c.get("alpha"), method=c["method"],
                         attack=c["attack"] + ("" if c.get("count_mode", "mult") == "mult" else "+" + c["count_mode"] + "-counts"),
                         eps=c["eps"], seed=c["seed"], noisy_frac=c.get("noisy_frac", 0.0),
                         variant=variant_label(c.get("fedtrap", {})) if c["method"] == "fedtrap" else "",
                         # main metric: mean of the last LAST_K evaluations (rounds 30 and 40 for CIFAR-10),
                         # the same for every method; this smooths round-to-round fluctuation of a single run
                         acc_proto=float(np.mean([h["acc_proto"] for h in r["history"][-LAST_K:]])) * 100,
                         acc_head=float(np.mean([h["acc_head"] for h in r["history"][-LAST_K:]])) * 100,
                         acc_proto_final=r["final"]["acc_proto"] * 100, acc_head_final=r["final"]["acc_head"] * 100,
                         auroc=det.get("auroc_malicious", np.nan), tpr=det.get("tpr", np.nan),
                         fpr=det.get("fpr", np.nan), mal_share=det.get("mal_weight_share", np.nan) * 100,
                         auroc_noisy=det.get("auroc_noisy_vs_clean", np.nan),
                         agg_ms=r.get("agg_time_mean_s", np.nan) * 1000, total_min=r.get("total_time_s", np.nan) / 60,
                         rounds=c["rounds"], n_clients=c["n_clients"]))
        raw[r["run_id"]] = r
    df = pd.DataFrame(rows).drop_duplicates("run_id")
    if len(df) and FEDTRAP_LATEST_ONLY:
        # baselines are unaffected by FedTRAP revisions; for FedTRAP keep only its newest version
        latest = sorted(df[df.method == "fedtrap"].algo_version.unique(), key=lambda v: int(str(v).lstrip("v")))[-1:] \
            if (df.method == "fedtrap").any() else []
        df = df[(df.method != "fedtrap") | df.algo_version.isin(latest)]
    return df, raw


def fmt(m, s):
    if np.isnan(m):
        return "--"
    return f"{m:.2f}" if (np.isnan(s) or s == 0) else f"{m:.2f}$\\pm${s:.2f}"


def pivot_table(sub, metric, index="method", columns="attack", index_order=None, col_order=None):
    g = sub.groupby([index, columns])[metric].agg(["mean", "std", "count"]).reset_index()
    idx = [i for i in (index_order or sorted(g[index].unique())) if i in set(g[index])]
    cols = [c for c in (col_order or sorted(g[columns].unique())) if c in set(g[columns])]
    M = pd.DataFrame(index=idx, columns=cols, dtype=float); S = M.copy(); N = M.copy()
    for _, r in g.iterrows():
        if r[index] in idx and r[columns] in cols:
            M.loc[r[index], r[columns]] = r["mean"]; S.loc[r[index], r[columns]] = r["std"]; N.loc[r[index], r[columns]] = r["count"]
    return M, S, N


def to_latex(M, S, caption, label, row_names=None, col_names=None, higher_better=True, bold=True):
    cols = list(M.columns)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join((col_names or {}).get(c, str(c)) for c in cols) + " \\\\", "\\midrule"]
    best = {c: (M[c].max() if higher_better else M[c].min()) for c in cols}
    for i in M.index:
        cells = []
        for c in cols:
            m, s = M.loc[i, c], S.loc[i, c]
            t = fmt(m, s)
            if bold and not np.isnan(m) and np.isclose(m, best[c]):
                t = "\\textbf{" + t + "}"
            cells.append(t)
        lines.append((row_names or {}).get(i, str(i)) + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


def save_fig(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf")); fig.savefig(os.path.join(out, name + ".png"))
    plt.close(fig)


def make_all(results_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df, raw = load_results(results_dir)
    if df.empty:
        print("No finished runs found in", results_dir); return df, {}
    df.to_csv(os.path.join(out_dir, "all_runs.csv"), index=False)
    tex, facts = [], {}
    base = df[(df.noisy_frac == 0) & ((df.method != "fedtrap") | (df.variant == "full"))]
    main_eps = 0.2

    # ---- Table: CIFAR-10 main (per alpha)
    for alpha in sorted(base[base.dataset == "cifar10"].alpha.dropna().unique()):
        sub = base[(base.dataset == "cifar10") & (base.alpha == alpha) & ((base.attack == "none") | (np.isclose(base.eps, main_eps)))]
        if sub.empty:
            continue
        for metric, mname in [("acc_proto", "prototype-based"), ("acc_head", "classifier-head")]:
            M, S, _ = pivot_table(sub, metric, index_order=METHOD_ORDER, col_order=ATTACK_ORDER)
            M.to_csv(os.path.join(out_dir, f"table_cifar10_a{alpha}_{metric}.csv"))
            tex.append(to_latex(M, S, f"CIFAR-10 (Dirichlet $\\alpha={alpha}$, $K=20$, {int(main_eps*100)}\\% malicious clients): "
                                      f"{mname} test accuracy (\\%) of benign clients. Mean$\\pm$std over seeds.",
                                f"tab:c10_a{str(alpha).replace('.', '')}_{metric}", METHOD_NAME, ATTACK_NAME))
            if metric == "acc_proto":
                facts[f"c10_a{alpha}"] = (M, S)

    # ---- Table: Fed-ISIC2019
    sub = base[base.dataset == "fedisic2019"]
    if not sub.empty:
        M, S, _ = pivot_table(sub, "acc_proto", index_order=METHOD_ORDER, col_order=ATTACK_ORDER)
        M.to_csv(os.path.join(out_dir, "table_fedisic_acc_proto.csv"))
        eps_txt = ", ".join(f"{e:.2f}" for e in sorted(sub[sub.attack != "none"].eps.unique()))
        tex.append(to_latex(M, S, f"Fed-ISIC2019 (6 hospitals split into 18 clients, malicious fraction {eps_txt}): "
                                  "balanced accuracy (\\%) with prototype-based inference.", "tab:isic", METHOD_NAME, ATTACK_NAME))
        M2, S2, _ = pivot_table(sub, "acc_head", index_order=METHOD_ORDER, col_order=ATTACK_ORDER)
        M2.to_csv(os.path.join(out_dir, "table_fedisic_acc_head.csv"))
        tex.append(to_latex(M2, S2, "Fed-ISIC2019: balanced accuracy (\\%) of personalized classifier heads.",
                            "tab:isic_head", METHOD_NAME, ATTACK_NAME))
        facts["isic"] = (M, S)

    # ---- Table: noisy clients (CIFAR-10N)
    sub = df[(df.noisy_frac > 0) & ((df.method != "fedtrap") | (df.variant == "full"))]
    if not sub.empty:
        sub = sub.assign(setting=np.where(sub.attack == "none", "Noise only", "Noise + " + sub.attack.map(ATTACK_NAME)))
        M, S, _ = pivot_table(sub, "acc_proto", columns="setting", index_order=METHOD_ORDER)
        M.to_csv(os.path.join(out_dir, "table_cifar10n_noisy.csv"))
        tex.append(to_latex(M, S, "CIFAR-10N with real human label noise on 40\\% of benign clients: prototype-based accuracy (\\%) on clean test labels.",
                            "tab:c10n", METHOD_NAME))
        facts["noisy"] = (M, S)

    # ---- Table: detection quality of FedTRAP
    sub = df[(df.method == "fedtrap") & (df.variant == "full") & (df.attack != "none") & (df.noisy_frac == 0)
             & (np.isclose(df.eps, 0.2) | np.isclose(df.eps, 0.22))]
    if not sub.empty:
        sub = sub.assign(dataset=np.where(sub.dataset == "cifar10", "CIFAR-10 $\\alpha$=" + sub.alpha.astype(str), sub.dataset))
        g = sub.groupby(["dataset", "attack"])[["auroc", "tpr", "fpr", "mal_share"]].mean().reset_index()
        g.to_csv(os.path.join(out_dir, "table_detection.csv"), index=False)
        lines = ["\\begin{table}[t]", "\\centering", "\\caption{Malicious-client detection by FedTRAP's trust scores at the final round.}",
                 "\\label{tab:detect}", "\\begin{tabular}{llcccc}", "\\toprule", "Dataset & Attack & AUROC & TPR & FPR & Malicious weight (\\%) \\\\", "\\midrule"]
        for _, r in g.iterrows():
            lines.append(f"{r.dataset} & {ATTACK_NAME.get(r.attack, r.attack)} & {r.auroc:.3f} & {r.tpr:.2f} & {r.fpr:.2f} & {r.mal_share:.1f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        tex.append("\n".join(lines)); facts["detect"] = g

    # ---- Table: ablation
    sub = df[(df.method == "fedtrap") & (df.dataset == "cifar10") & (df.noisy_frac == 0) & (df.attack != "none") & np.isclose(df.eps, main_eps)]
    isabl = sub.variant.str.startswith("w/o") | sub.variant.str.startswith("mean") | sub.variant.str.startswith("with")
    abl = sub[(sub.alpha == 0.5) & (sub.variant.eq("full") | isabl)]
    sens = sub[(sub.alpha == 0.5) & ~isabl]
    if sens.variant.nunique() > 1:
        order = ["full"] + sorted(v for v in sens.variant.unique() if v != "full")
        M, S, _ = pivot_table(sens, "acc_proto", index="variant", index_order=order, col_order=ATTACK_ORDER)
        M.to_csv(os.path.join(out_dir, "table_sensitivity.csv"))
        tex.append(to_latex(M, S, "Sensitivity of FedTRAP to its hyper-parameters (CIFAR-10, $\\alpha=0.5$, 20\\% malicious): "
                                  "prototype-based accuracy (\\%). Defaults: $\\tau=2$, $z_0=2$, gate $=0.6$, $\\beta=0.7$.",
                            "tab:sensitivity", None, ATTACK_NAME))
    sub = abl
    if sub.variant.nunique() > 1:
        order = ["full"] + sorted(v for v in sub.variant.unique() if v != "full")
        M, S, _ = pivot_table(sub, "acc_proto", index="variant", index_order=order, col_order=ATTACK_ORDER)
        M.to_csv(os.path.join(out_dir, "table_ablation.csv"))
        tex.append(to_latex(M, S, "Ablation of FedTRAP components on CIFAR-10 ($\\alpha=0.5$, 20\\% malicious): prototype-based accuracy (\\%).",
                            "tab:ablation", None, ATTACK_NAME))
        facts["ablation"] = (M, S)

    # ---- Table: server cost
    g = df.groupby("method")["agg_ms"].mean().reindex(METHOD_ORDER).dropna()
    if not g.empty:
        g.to_csv(os.path.join(out_dir, "table_server_time.csv"))
        tex.append("\\begin{table}[t]\n\\centering\n\\caption{Mean server aggregation time per round (ms).}\n\\label{tab:time}\n"
                   "\\begin{tabular}{lc}\n\\toprule\nMethod & Time (ms) \\\\\n\\midrule\n" +
                   "\n".join(f"{METHOD_NAME[m]} & {v:.1f} \\\\" for m, v in g.items()) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}")
        facts["time"] = g

    # ---- Headline table: only settings with 3 seeds, mean +/- std, paired t-test vs the best baseline
    try:
        from scipy import stats
        n_head = 0
        for ds, alpha, eps, label, cap in [
                ("cifar10", 0.5, 0.2, "tab:headline_c10", "CIFAR-10 ($\\alpha=0.5$, $K=20$, 20\\% malicious)"),
                ("fedisic2019", None, 0.22, "tab:headline_isic", "Fed-ISIC2019 (18 clients from 6 hospitals, 4 malicious)")]:
            s3 = base[(base.dataset == ds) & ((base.attack == "none") | np.isclose(base.eps, eps))]
            if alpha is not None:
                s3 = s3[s3.alpha == alpha]
            s3 = s3[s3.groupby(["method", "attack"]).seed.transform("nunique") >= 3]
            if s3.empty or "fedtrap" not in set(s3.method):
                continue
            M, S, _ = pivot_table(s3, "acc_proto", index_order=METHOD_ORDER, col_order=ATTACK_ORDER)
            M = M.dropna(how="all"); S = S.reindex(M.index)
            prow = []
            for a in M.columns:
                others = M.drop("fedtrap")[a].dropna()
                ref = "fedproto" if a == "none" else others.idxmax()
                x = s3[(s3.method == "fedtrap") & (s3.attack == a)].sort_values("seed").acc_proto.values
                y = s3[(s3.method == ref) & (s3.attack == a)].sort_values("seed").acc_proto.values
                p = stats.ttest_rel(x, y).pvalue if len(x) == len(y) and len(x) > 1 else np.nan
                prow.append(f"{x.mean() - y.mean():+.2f} ({METHOD_NAME[ref].split(' (')[0]}, $p$={p:.3f})")
            t = to_latex(M, S, f"{cap}: prototype-based accuracy (\\%), mean$\\pm$std over 3 seeds. Last row: FedTRAP minus the "
                               "best baseline (FedProto for no attack), paired $t$-test over seeds.", label, METHOD_NAME, ATTACK_NAME)
            t = t.replace("\\bottomrule", "\\midrule\n$\\Delta$ vs. best & " + " & ".join(prow) + " \\\\\n\\bottomrule")
            tex.insert(n_head, t); n_head += 1
            M.to_csv(os.path.join(out_dir, f"table_headline_{ds}_3seeds.csv"))
    except ImportError:
        pass

    with open(os.path.join(out_dir, "tables.tex"), "w") as f:
        f.write("% Requires \\usepackage{booktabs,graphicx}\n\n" + "\n\n".join(tex))

    # ---- Figure: robustness vs malicious fraction
    sub = base[(base.dataset == "cifar10") & (base.alpha == 0.5)]
    atks = [a for a in ["steer", "alie", "adaptive"] if (sub.attack == a).any() and sub[sub.attack == a].eps.nunique() > 1]
    if atks:
        fig, axes = plt.subplots(1, len(atks), figsize=(3.3 * len(atks), 2.6), squeeze=False)
        clean = sub[sub.attack == "none"].groupby("method").acc_proto.mean()
        for ax, a in zip(axes[0], atks):
            for m in METHOD_ORDER:
                s = sub[(sub.attack == a) & (sub.method == m)].groupby("eps").acc_proto.mean()
                if m in clean.index:
                    s = pd.concat([pd.Series({0.0: clean[m]}), s]).sort_index()
                if len(s) > 1:
                    ax.plot(s.index * 100, s.values, marker="o", ms=3, lw=2.2 if m == "fedtrap" else 1.2,
                            label=METHOD_NAME[m], color=METHOD_COLOR[m])
            ax.set_title(ATTACK_NAME[a]); ax.set_xlabel("Malicious clients (%)"); ax.set_ylabel("Accuracy (%)")
        axes[0][-1].legend(fontsize=7, frameon=False)
        save_fig(fig, out_dir, "fig_eps_sweep")

    # ---- Figure: trust trajectories + prototype trajectories + accuracy curves
    def pick(dataset, method, attack, alpha=0.5):
        c = df[(df.dataset == dataset) & (df.method == method) & (df.attack == attack) & (df.noisy_frac == 0)
               & ((df.variant == "full") | (df.method != "fedtrap"))]
        main_e = {"cifar10": 0.2, "fedisic2019": 0.22}.get(dataset)
        if main_e is not None and (np.isclose(c.eps, main_e)).any():
            c = c[np.isclose(c.eps, main_e)]
        if dataset == "cifar10":
            c = c[c.alpha == alpha]
        c = c.sort_values("seed")
        return raw[c.iloc[0].run_id] if len(c) else None

    for ds in ["cifar10", "fedisic2019"]:
        for atk in ["steer", "adaptive", "alie"]:
            r = pick(ds, "fedtrap", atk)
            if r and r.get("trust_history"):
                T = np.array(r["trust_history"]); mal = set(r["malicious"])
                fig, ax = plt.subplots(figsize=(3.4, 2.5))
                for k in range(T.shape[1]):
                    ax.plot(np.arange(1, len(T) + 1), T[:, k], color="C3" if k in mal else "0.6",
                            lw=1.4 if k in mal else 0.8, alpha=0.9)
                ax.axhline(r["config"]["fedtrap"].get("gate", 0.6), ls="--", lw=0.8, color="k")
                ax.set_xlabel("Round"); ax.set_ylabel("Trust"); ax.set_title(f"{ds}: {ATTACK_NAME[atk]} (red = malicious)")
                save_fig(fig, out_dir, f"fig_trust_{ds}_{atk}")
        r1, r2 = pick(ds, "fedproto", "steer"), pick(ds, "fedtrap", "steer")
        if r1 and r2 and r1.get("traj") and r2.get("traj"):
            from sklearn.decomposition import PCA
            fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
            for ax, r, name in [(axes[0], r1, "FedProto (mean)"), (axes[1], r2, "FedTRAP")]:
                tr = r["traj"]; mal = set(r["malicious"])
                pts = [np.array(t["global"]) for t in tr if t["global"]] + \
                      [np.array(v) for t in tr for v in t["clients"].values()]
                pca = PCA(2).fit(np.stack(pts))
                for k in {int(k) for t in tr for k in t["clients"]}:
                    seq = np.array([t["clients"][str(k)] if str(k) in t["clients"] else t["clients"].get(k) for t in tr
                                    if (str(k) in t["clients"] or k in t["clients"])])
                    if len(seq):
                        q = pca.transform(seq)
                        ax.plot(q[:, 0], q[:, 1], color="C3" if k in mal else "0.7", lw=1.2 if k in mal else 0.6)
                gq = pca.transform(np.stack([np.array(t["global"]) for t in tr if t["global"]]))
                ax.plot(gq[:, 0], gq[:, 1], color="C0", lw=2, label="global prototype")
                ax.scatter(gq[-1, 0], gq[-1, 1], color="C0", s=20, zorder=5)
                ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
            axes[0].legend(fontsize=7, frameon=False)
            fig.suptitle(f"{ds}: class-{r2['config']['traj_class']} prototype trajectories under trajectory steering "
                         "(grey benign, red malicious)", fontsize=8, y=1.04)
            save_fig(fig, out_dir, f"fig_traj_{ds}")
        fig, ax = plt.subplots(figsize=(3.4, 2.5)); ok = False
        for m in METHOD_ORDER:
            r = pick(ds, m, "steer")
            if r and len(r["history"]) > 1:
                h = r["history"]; ok = True
                ax.plot([x["round"] for x in h], [x["acc_proto"] * 100 for x in h], marker="o", ms=2.5,
                        lw=2.2 if m == "fedtrap" else 1.1, color=METHOD_COLOR[m], label=METHOD_NAME[m])
        if ok:
            ax.set_xlabel("Round"); ax.set_ylabel("Accuracy (%)"); ax.legend(fontsize=6, frameon=False)
            ax.set_title(f"{ds}: trajectory steering")
            save_fig(fig, out_dir, f"fig_curves_{ds}_steer")
        else:
            plt.close(fig)

    # ---- per-hospital false positives (benign heterogeneity is not punished)
    sub = df[(df.dataset == "fedisic2019") & (df.method == "fedtrap") & (df.variant == "full")]
    rows = []
    for rid in sub.run_id:
        for gq, v in raw[rid]["detection"].get("fpr_by_group", {}).items():
            rows.append(dict(hospital=int(gq), attack=raw[rid]["config"]["attack"], fpr=v))
    if rows:
        h = pd.DataFrame(rows).groupby("hospital").fpr.mean()
        h.to_csv(os.path.join(out_dir, "table_isic_fpr_by_hospital.csv"))
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        ax.bar(h.index.astype(str), h.values * 100, color="0.5")
        ax.set_xlabel("Hospital (Fed-ISIC2019 center)"); ax.set_ylabel("Benign clients flagged (%)")
        save_fig(fig, out_dir, "fig_isic_fpr_by_hospital")

    write_results_draft(df, facts, out_dir)
    return df, facts


def _best_baseline(M, col):
    b = M.loc[[m for m in M.index if m != "fedtrap"], col].dropna()
    return (b.idxmax(), b.max()) if len(b) else (None, np.nan)


def write_results_draft(df, facts, out_dir):
    """Auto-drafts the Results section from the numbers. Every sentence must be checked and rewritten by the authors."""
    L = ["# Results section (auto-generated draft; verify every number against tables.tex and rewrite in your own words)\n"]
    L.append("## Experimental setup (summary)\n")
    n_runs = len(df); seeds = sorted(int(x) for x in df.seed.unique())
    L.append(f"The results below are computed from {n_runs} completed runs (seeds: {seeds}). "
             "Accuracies are averaged over benign clients and, where several seeds exist, reported as mean ± std. "
             "Prototype-based accuracy classifies a test sample by its nearest global prototype, and therefore directly "
             "reflects the integrity of the aggregated prototypes; classifier-head accuracy uses each client's personalized head.\n")
    for key, title in [("c10_a0.5", "CIFAR-10, Dirichlet α = 0.5"), ("c10_a0.1", "CIFAR-10, Dirichlet α = 0.1"),
                       ("isic", "Fed-ISIC2019 (natural hospital split)")]:
        if key not in facts:
            continue
        M, S = facts[key]
        L.append(f"## {title}\n")
        if "none" in M.columns and "fedtrap" in M.index:
            bm, bv = _best_baseline(M, "none")
            L.append(f"Without attack, FedTRAP reaches {M.loc['fedtrap', 'none']:.2f}% versus {bv:.2f}% for the best "
                     f"baseline ({METHOD_NAME.get(bm, bm)}), i.e. a difference of {M.loc['fedtrap', 'none'] - bv:+.2f} points "
                     "[CHECK: the defence should cost little or nothing when all clients are honest].")
        wins, losses = [], []
        for a in [c for c in M.columns if c != "none"]:
            if "fedtrap" not in M.index or np.isnan(M.loc["fedtrap", a]):
                continue
            bm, bv = _best_baseline(M, a)
            if bm is None:
                continue
            d = M.loc["fedtrap", a] - bv
            line = (f"- {ATTACK_NAME.get(a, a)}: FedTRAP {M.loc['fedtrap', a]:.2f}% vs. best baseline "
                    f"{METHOD_NAME.get(bm, bm)} {bv:.2f}% ({d:+.2f} points); undefended FedProto "
                    f"{M.loc['fedproto', a] if 'fedproto' in M.index else float('nan'):.2f}%.")
            (wins if d > 0 else losses).append(line)
        if wins:
            L.append("FedTRAP gives the highest accuracy under the following attacks:\n" + "\n".join(wins))
        if losses:
            L.append("FedTRAP does **not** give the best accuracy under these attacks [discuss honestly in the paper; "
                     "check whether the gap is within one std]:\n" + "\n".join(losses))
        L.append("")
    if "noisy" in facts:
        M, S = facts["noisy"]; L.append("## Clients with real human label noise (CIFAR-10N)\n")
        for col in M.columns:
            bm, bv = _best_baseline(M, col)
            if "fedtrap" in M.index:
                L.append(f"- {col}: FedTRAP {M.loc['fedtrap', col]:.2f}% vs. best baseline {METHOD_NAME.get(bm, bm)} {bv:.2f}%.")
        L.append("")
    if "detect" in facts:
        g = facts["detect"]; L.append("## Detection of malicious clients\n")
        for _, r in g.iterrows():
            L.append(f"- {r.dataset}, {ATTACK_NAME.get(r.attack, r.attack)}: AUROC {r.auroc:.3f}, TPR {r.tpr:.2f}, FPR {r.fpr:.2f}, "
                     f"share of aggregation weight held by malicious clients {r.mal_share:.1f}%.")
        L.append("Low FPR matters most: it shows that benign but heterogeneous clients (e.g. different hospitals) are not "
                 "excluded. See fig_isic_fpr_by_hospital.\n")
    if "ablation" in facts:
        M, S = facts["ablation"]; L.append("## Ablation\n")
        if "full" in M.index:
            for v in M.index:
                if v == "full":
                    continue
                d = (M.loc[v] - M.loc["full"]).mean()
                L.append(f"- {v}: mean change {d:+.2f} points across attacks relative to full FedTRAP.")
        L.append("Interpretation guide: components whose removal causes the largest drop are the ones to emphasise; a "
                 "component whose removal does not hurt should be discussed or removed from the method.\n")
    if "time" in facts:
        g = facts["time"]; L.append("## Server cost\n")
        L.append(", ".join(f"{METHOD_NAME[m]}: {v:.1f} ms" for m, v in g.items()) + " per round on average.\n")
    L.append("## Figures to include\n- fig_eps_sweep: robustness as the malicious fraction grows.\n"
             "- fig_traj_*: prototype trajectories (signature figure: benign vs. steering clients).\n"
             "- fig_trust_*: trust scores over rounds.\n- fig_curves_*: accuracy over rounds under steering.\n"
             "- fig_isic_fpr_by_hospital: no hospital is systematically penalised.\n")
    with open(os.path.join(out_dir, "results_draft.md"), "w") as f:
        f.write("\n".join(L))
