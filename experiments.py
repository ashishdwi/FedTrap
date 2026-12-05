"""Run the FedTRAP experiments of the paper.

Usage:
    python experiments.py --groups main_c10 seeds          # run one or more experiment groups
    python experiments.py --list                           # show all groups and their number of runs

Every run is saved as results/<run_id>.json. Runs that already exist are skipped, so an interrupted
job can simply be started again.
"""
import argparse, glob, json, os, time
import torch
import fedtrap as ft

DATA_DIR = os.environ.get("FEDTRAP_DATA", "data")

METHODS = ["fedproto", "median", "trimmed", "krum", "geomed", "fedtrap"]
ATTACKS = ["gaussian", "signflip", "alie", "classswap", "steer", "adaptive"]
THREAT = dict(count_mult=3.0, steer_gamma_max=2.0)          # attackers report 3x counts; steering strength
C10 = dict(dataset="cifar10", model="cnn", n_clients=20, rounds=40, local_epochs=1, batch_size=64, lr=0.01,
           eval_every=10, **THREAT)
ISIC = dict(dataset="fedisic2019", model="resnet18", sub_per_center=3, rounds=30, local_epochs=1, batch_size=32,
            lr=0.005, eval_every=5, **THREAT)                # 6 hospitals x 3 = 18 clients, 4 malicious
TRAJ = lambda a: a in ("steer", "adaptive")                  # keep prototype trajectories (Fig. 2)

_DATA = {}
def get_data(name):
    """Load a dataset once. CIFAR-10/100 are downloaded by torchvision, Fed-ISIC2019 from Hugging Face."""
    if name not in _DATA:
        if name == "cifar10":
            d = ft.load_cifar(DATA_DIR, "cifar10")
            noisy, clean = ft.load_cifar_n_labels(DATA_DIR, "cifar10", "worse_label")   # CIFAR-10N
            assert (clean == d["ytr"]).float().mean().item() > 0.99, "CIFAR-10N labels not aligned"
            d["ytr_noisy"] = noisy
        elif name == "cifar100":     # the paper used the Hugging Face copy (uoft-cs/cifar100); its order sets the partitions
            try:
                d = ft.load_cifar_hf("cifar100")
            except Exception:
                d = ft.load_cifar(DATA_DIR, "cifar100")
        elif name == "fedisic2019":
            d = ft.load_fed_isic2019(DATA_DIR, img_size=96)
        else:
            raise ValueError(name)
        _DATA[name] = d
    return _DATA[name]


def grid(group):
    G = []
    C100 = dict(C10, dataset="cifar100")
    MAIN5 = ["none", "alie", "classswap", "steer", "adaptive"]
    if group == "seeds_more_c10":      # seeds 3-4 -> 5 seeds for every method in the headline table
        for s in [3, 4]:
            for m in METHODS:
                for a in MAIN5:
                    G.append(dict(C10, alpha=0.5, method=m, attack=a, eps=0.0 if a == "none" else 0.2, seed=s))
    if group == "primary10":           # seeds 5-9 for the pre-specified primary comparison (FedTRAP vs RFA)
        for s in range(5, 10):
            for m in ["geomed", "fedtrap"]:
                for a in MAIN5:
                    G.append(dict(C10, alpha=0.5, method=m, attack=a, eps=0.0 if a == "none" else 0.2, seed=s))
    if group == "new_attacks":         # stronger / different adversaries + the 'absent' control (M4, M6)
        for s in [0, 1, 2]:
            for m in METHODS:
                G.append(dict(C10, alpha=0.5, method=m, attack="absent", eps=0.2, seed=s))
            for m in ["fedproto", "krum", "geomed", "fedtrap"]:
                for a, extra in [("scoreaware", {}), ("scoreaware", {"count_mode": "median"}), ("single", {}),
                                 ("offdir", {}), ("onoff", {}), ("late", {})]:
                    G.append(dict(C10, alpha=0.5, method=m, attack=a, eps=0.2, seed=s, **extra))
    if group == "hetero_seeds":        # seeds 1-2 for alpha = 0.1
        for s in [1, 2]:
            for m in METHODS:
                for a in ["none", "classswap", "steer", "adaptive"]:
                    G.append(dict(C10, alpha=0.1, method=m, attack=a, eps=0.0 if a == "none" else 0.2, seed=s))
    if group == "noisy_seeds":         # seeds 1-2 for CIFAR-10N
        for s in [1, 2]:
            for m in METHODS:
                G.append(dict(C10, alpha=0.5, method=m, attack="none", eps=0.0, noisy_frac=0.4, seed=s))
                G.append(dict(C10, alpha=0.5, method=m, attack="steer", eps=0.2, noisy_frac=0.4, seed=s))
    if group == "new_baselines":       # confound-removing and stronger baselines (M3)
        for s in [0, 1, 2]:
            for m in ["fedproto_uniform", "geomed_w", "clip_geomed", "cclip", "bulyan", "flame", "foolsgold"]:
                for a in MAIN5:
                    G.append(dict(C10, alpha=0.5, method=m, attack=a, eps=0.0 if a == "none" else 0.2, seed=s))
    if group == "cifar100":            # held-out dataset (M2, M8, M9)
        for s in [0, 1, 2]:
            for m in ["fedproto", "krum", "geomed", "cclip", "fedtrap"]:
                for a in ["none", "signflip", "classswap", "steer", "adaptive", "scoreaware"]:
                    G.append(dict(C100, alpha=0.5, method=m, attack=a, eps=0.0 if a == "none" else 0.2, seed=s))
    if group == "fedtrap_clip":        # FedTRAP with count clipping at 3x the class median (Remark 1)
        for s in [0, 1, 2]:
            for a in ["none", "classswap", "steer", "adaptive", "scoreaware", "single"]:
                G.append(dict(C10, alpha=0.5, method="fedtrap", attack=a, eps=0.0 if a == "none" else 0.2, seed=s,
                              fedtrap=dict(count_clip=3.0)))
    if group == "trust_variants":      # does class-level or hybrid trust fix single-class poisoning without side effects?
        for s in [0, 1, 2]:
            for lvl in ["hybrid", "class"]:
                for a in ["single", "scoreaware", "none", "classswap", "steer", "adaptive", "offdir"]:
                    G.append(dict(C10, alpha=0.5, method="fedtrap", attack=a, eps=0.0 if a == "none" else 0.2, seed=s,
                                  fedtrap=dict(trust_level=lvl)))
    if group == "trust_c100":          # hybrid trust on held-out CIFAR-100 (must not lose the client-level evidence)
        for s in [0, 1, 2]:
            for a in ["none", "scoreaware", "classswap", "steer"]:
                G.append(dict(C100, alpha=0.5, method="fedtrap", attack=a, eps=0.0 if a == "none" else 0.2, seed=s,
                              fedtrap=dict(trust_level="hybrid")))
    if group == "isic_seeds":          # seeds 3-4 for Fed-ISIC2019
        for s in [3, 4]:
            for m in ["fedproto", "krum", "geomed", "fedtrap"]:
                for a in ["none", "alie", "steer"]:
                    G.append(dict(ISIC, method=m, attack=a, eps=0.0 if a == "none" else 0.22, seed=s))
    if group == "main_c10":
        for alpha in [0.5, 0.1]:
            for m in METHODS:
                G.append(dict(C10, alpha=alpha, method=m, attack="none", eps=0.0))
                for a in ATTACKS:
                    G.append(dict(C10, alpha=alpha, method=m, attack=a, eps=0.2, save_traj=TRAJ(a)))
    if group == "eps_sweep":
        for a in ["steer", "adaptive"]:
            for m in ["fedproto", "krum", "geomed", "fedtrap"]:
                for e in [0.1, 0.3, 0.4]:
                    G.append(dict(C10, alpha=0.5, method=m, attack=a, eps=e))
    if group == "noisy_c10n":
        for m in METHODS:
            G.append(dict(C10, alpha=0.5, method=m, attack="none", eps=0.0, noisy_frac=0.4))
            G.append(dict(C10, alpha=0.5, method=m, attack="steer", eps=0.2, noisy_frac=0.4))
    if group == "isic":
        for m in METHODS:
            G.append(dict(ISIC, method=m, attack="none", eps=0.0))
            for a in ["signflip", "alie", "classswap", "steer", "adaptive"]:
                G.append(dict(ISIC, method=m, attack=a, eps=0.22, save_traj=TRAJ(a)))
    if group == "ablation":
        variants = [dict(w_D=1.0), dict(w_T=0.0), dict(w_M=0.0), dict(w_S=0.0), dict(w_A=0.0), dict(w_B=0.0), dict(beta=0.0),
                    dict(sharp=0.0), dict(use_geomed=False), dict(anchor="global"), dict(anchor="robust"),
                    dict(size_aware=False)]
        for v in variants:
            for a in ["signflip", "classswap", "steer", "adaptive"]:
                G.append(dict(C10, alpha=0.5, method="fedtrap", attack=a, eps=0.2, fedtrap=v))
    if group == "sensitivity":
        for v in [dict(tau=1.0), dict(tau=4.0), dict(z0=1.5), dict(z0=3.0), dict(gate=0.4), dict(gate=0.8), dict(count_clip=3.0)]:
            for a in ["alie", "steer"]:
                G.append(dict(C10, alpha=0.5, method="fedtrap", attack=a, eps=0.2, fedtrap=v))
    if group == "seeds":   # repeat the headline settings with 2 more seeds -> mean +/- std in the tables
        for s in [1, 2]:
            for m in METHODS:
                for a in ["none", "alie", "classswap", "steer", "adaptive"]:
                    G.append(dict(C10, alpha=0.5, method=m, attack=a, eps=0.0 if a == "none" else 0.2, seed=s))
            for m in ["fedproto", "krum", "geomed", "fedtrap"]:
                for a in ["none", "alie", "steer"]:
                    G.append(dict(ISIC, method=m, attack=a, eps=0.0 if a == "none" else 0.22, seed=s))
    return G


GROUPS = ["main_c10", "seeds", "seeds_more_c10", "primary10", "new_baselines", "cifar100", "new_attacks",
          "fedtrap_clip", "trust_variants", "trust_c100", "hetero_seeds", "eps_sweep", "noisy_c10n", "noisy_seeds",
          "isic", "isic_seeds", "ablation", "sensitivity"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=[])
    ap.add_argument("--out", default="results")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for g in GROUPS:
            print(f"{g:16s} {len(grid(g)):4d} runs")
    for group in args.groups:
        cfgs = grid(group)
        print(f"== {group}: {len(cfgs)} runs")
        for i, cfg in enumerate(cfgs):
            cfg = dict(cfg); cfg.pop("_dir", None)
            t = time.time()
            r = ft.run_experiment(cfg, get_data(cfg["dataset"]), out_dir=args.out, verbose=False)
            print(f"[{i+1}/{len(cfgs)}] {cfg['dataset']} {cfg['method']} {cfg['attack']} eps={cfg['eps']} "
                  f"seed={cfg.get('seed', 0)} {cfg.get('fedtrap') or ''} -> {100*r['final']['acc_proto']:.2f}% "
                  f"({time.time()-t:.0f}s)")
