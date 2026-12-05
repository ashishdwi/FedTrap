"""Print the result tables of the paper (mean ± std over seeds) from the run files.

Usage:  python tables.py [results_dir]        (default: results; unzip results.zip first)
"""
import sys
import pandas as pd
import analysis as an

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
df, _ = an.load_results(RES)
df = df[df.method.ne("fedtrap") | df.variant.isin(["full", "count_clip=3.0", "trust_level=class", "trust_level=hybrid"])]
df.loc[df.method.eq("fedtrap") & df.variant.ne("full"), "method"] = "fedtrap " + df.variant
CLASSIC = ["fedproto", "median", "trimmed", "krum", "geomed", "fedtrap"]
MAIN = ["none", "gaussian", "signflip", "alie", "classswap", "steer", "adaptive"]


def table(title, sel, methods, attacks, seeds=None, metric="acc_proto"):
    s = df[sel & df.method.isin(methods) & df.attack.isin(attacks) & (df.attack.eq("none") | df.eps.isin([0.2, 0.22]))]
    if seeds is not None:
        s = s[s.seed.isin(seeds)]
    s = s.groupby(["method", "attack", "seed"])[metric].mean().reset_index()      # one value per seed
    g = s.groupby(["method", "attack"])[metric]
    cell = (g.mean().round(2).astype(str) + " ± " + g.std().round(2).fillna(0).astype(str)
            + " (" + g.count().astype(str) + ")").unstack()
    print(f"\n## {title}\n")
    print(cell.reindex(index=[m for m in methods if m in cell.index], columns=[a for a in attacks if a in cell.columns])
          .to_markdown())


c10 = df.dataset.eq("cifar10") & df.noisy_frac.eq(0)
table("Table 3: CIFAR-10, alpha 0.5 (5 seeds)", c10 & df.alpha.eq(0.5), CLASSIC, MAIN, range(5))
table("Primary analysis: FedTRAP vs RFA (10 seeds)", c10 & df.alpha.eq(0.5), ["geomed", "fedtrap"],
      ["none", "alie", "classswap", "steer", "adaptive"], range(10))
table("Table 4: further defences (seeds 0-2)", c10 & df.alpha.eq(0.5),
      ["fedproto", "fedproto_uniform", "geomed", "geomed_w", "clip_geomed", "cclip", "bulyan", "flame", "foolsgold",
       "fedtrap"], ["none", "alie", "classswap", "steer", "adaptive"], range(3))
table("Table 5: held-out CIFAR-100", df.dataset.eq("cifar100"),
      ["fedproto", "krum", "geomed", "cclip", "fedtrap", "fedtrap trust_level=hybrid"],
      ["none", "signflip", "classswap", "steer", "adaptive", "scoreaware"])
table("Table 6: evasive adversaries (seeds 0-2)", c10 & df.alpha.eq(0.5),
      ["fedproto", "krum", "geomed", "fedtrap", "fedtrap count_clip=3.0"],
      ["none", "absent", "onoff", "late", "offdir", "scoreaware+median-counts", "scoreaware", "single"], range(3))
table("Trust granularity (seeds 0-2)", c10 & df.alpha.eq(0.5),
      ["fedtrap", "fedtrap trust_level=class", "fedtrap trust_level=hybrid"],
      ["none", "classswap", "steer", "adaptive", "offdir", "scoreaware", "single"], range(3))
table("Table 7: CIFAR-10, alpha 0.1", c10 & df.alpha.eq(0.1), CLASSIC, MAIN, range(3))
table("Table 8: CIFAR-10N (40% noisy honest clients)", df.dataset.eq("cifar10") & df.noisy_frac.gt(0), CLASSIC,
      ["none", "steer"], range(3))
table("Table 9: Fed-ISIC2019 (balanced accuracy)", df.dataset.eq("fedisic2019"), CLASSIC,
      ["none", "signflip", "alie", "classswap", "steer", "adaptive"])
