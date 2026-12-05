"""
FedTRAP: Trajectory-Aware Robust Prototype Aggregation for prototype-based federated learning.
Self-contained experiment code (data, models, PFL training, attacks, aggregators, FedTRAP, logging).
Designed for Kaggle GPU notebooks (T4 / P100), resumable: every run is saved as its own JSON file.
"""
import os, json, time, math, copy, hashlib, random, urllib.request
from statistics import NormalDist
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_id(cfg):
    keys = sorted(k for k in cfg if k not in ("group", "tag", "save_traj", "traj_class", "eval_every")
                  and not k.startswith("_"))
    s = json.dumps({k: cfg[k] for k in keys}, sort_keys=True, default=str)
    h = hashlib.md5(s.encode()).hexdigest()[:10]
    return f"{cfg['dataset']}_{cfg['method']}_{cfg['attack']}_eps{cfg['eps']}_s{cfg['seed']}_{h}"


def l2n(x, dim=-1):
    return F.normalize(x, dim=dim, eps=1e-8)


def robust_z(x):
    """Robust z-score with median / MAD; NaNs stay NaN."""
    x = np.asarray(x, dtype=np.float64)
    ok = ~np.isnan(x)
    z = np.full_like(x, np.nan)
    if ok.sum() < 3:
        return np.where(ok, 0.0, np.nan)
    med = np.median(x[ok])
    mad = 1.4826 * np.median(np.abs(x[ok] - med)) + 1e-6
    z[ok] = (x[ok] - med) / mad
    return z


# ----------------------------------------------------------------------------------------------
# Datasets  (all returned as uint8 tensors N x 3 x H x W  +  int64 labels)
# ----------------------------------------------------------------------------------------------
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

CIFARN_URLS = {
    "cifar10": "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt",
    "cifar100": "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-100_human.pt",
}


def load_cifar_hf(name="cifar10"):
    """Fast path: CIFAR from the Hugging Face hub (uoft-cs/cifar10, uoft-cs/cifar100)."""
    from datasets import load_dataset
    ds = load_dataset("uoft-cs/cifar10" if name == "cifar10" else "uoft-cs/cifar100")
    lab = "label" if name == "cifar10" else "fine_label"
    def conv(split):
        x = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in ds[split]["img"]])
        return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.tensor(ds[split][lab])
    xtr, ytr = conv("train"); xte, yte = conv("test")
    return dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte, num_classes=10 if name == "cifar10" else 100,
                norm="cifar", natural_clients=None)


def load_cifar(root, name="cifar10"):
    import torchvision
    cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
    tr = cls(root, train=True, download=True)
    te = cls(root, train=False, download=True)
    xtr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    xte = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    return dict(xtr=xtr, ytr=torch.tensor(tr.targets), xte=xte, yte=torch.tensor(te.targets),
                num_classes=10 if name == "cifar10" else 100, norm="cifar", natural_clients=None)


def load_cifar_n_labels(root, name="cifar10", label_key=None):
    """Real human-annotated noisy labels (CIFAR-10N / CIFAR-100N, Wei et al., ICLR 2022)."""
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, os.path.basename(CIFARN_URLS[name]))
    if not os.path.exists(path):
        urllib.request.urlretrieve(CIFARN_URLS[name], path)
    try:
        d = torch.load(path, weights_only=False)
    except TypeError:
        d = torch.load(path)
    if label_key is None:
        label_key = "worse_label" if name == "cifar10" else "noisy_label"
    if label_key not in d:
        raise KeyError(f"{label_key} not in CIFAR-N file; available keys: {list(d.keys())}")
    return torch.as_tensor(np.asarray(d[label_key])).long(), torch.as_tensor(np.asarray(d["clean_label"])).long()


def load_fed_isic2019(cache_dir, img_size=96):
    """Fed-ISIC2019 (FLamby) via Hugging Face 'flwrlabs/fed-isic2019': 6 hospitals, 8 classes."""
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"fedisic_{img_size}.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    from datasets import load_dataset
    ds = load_dataset("flwrlabs/fed-isic2019")

    def conv(split):
        xs, ys, cs = [], [], []
        for ex in ds[split]:
            im = ex["image"].convert("RGB")
            w, h = im.size
            s = min(w, h)  # center crop to square, then resize
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((img_size, img_size))
            xs.append(torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1))
            ys.append(int(ex["label"])); cs.append(int(ex["center"]))
        return torch.stack(xs), torch.tensor(ys), torch.tensor(cs)

    xtr, ytr, ctr = conv("train")
    xte, yte, cte = conv("test")
    data = dict(xtr=xtr, ytr=ytr, ctr=ctr, xte=xte, yte=yte, cte=cte, num_classes=8, norm="imagenet",
                natural_clients="center")
    torch.save(data, cache)
    return data


def make_synthetic(num_classes=10, n_train=4000, n_test=1000, img=32, seed=0):
    """Tiny synthetic image dataset for a smoke test (checks the pipeline end-to-end in minutes)."""
    g = torch.Generator().manual_seed(seed)
    protos = torch.rand(num_classes, 3, img, img, generator=g)

    def mk(n):
        y = torch.randint(0, num_classes, (n,), generator=g)
        x = protos[y] * 0.6 + 0.4 * torch.rand(n, 3, img, img, generator=g)
        return (x * 255).to(torch.uint8), y

    xtr, ytr = mk(n_train); xte, yte = mk(n_test)
    return dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte, num_classes=num_classes, norm="cifar", natural_clients=None)


# ----------------------------------------------------------------------------------------------
# Partitioning
# ----------------------------------------------------------------------------------------------
def dirichlet_partition(y, n_clients, alpha, rng, min_size=20):
    y = np.asarray(y); C = int(y.max()) + 1
    for _ in range(100):
        idx = [[] for _ in range(n_clients)]
        for c in range(C):
            ids = np.where(y == c)[0]; rng.shuffle(ids)
            p = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for k, part in enumerate(np.split(ids, cuts)):
                idx[k].extend(part.tolist())
        if min(len(i) for i in idx) >= min_size:
            break
    return [np.array(sorted(i)) for i in idx]


def matched_test_split(ytr_parts, ytr, yte, n_per_client, rng):
    """For each client, sample a local test set with the same label distribution as its training data."""
    ytr = np.asarray(ytr); yte = np.asarray(yte); C = int(ytr.max()) + 1
    pools = {c: np.where(yte == c)[0] for c in range(C)}
    out = []
    for part in ytr_parts:
        cnt = np.bincount(ytr[part], minlength=C).astype(float)
        p = cnt / cnt.sum()
        want = np.round(p * n_per_client).astype(int)
        ids = []
        for c in range(C):
            if want[c] > 0:
                ids.extend(rng.choice(pools[c], size=min(want[c], len(pools[c])), replace=False).tolist())
        out.append(np.array(ids))
    return out


def build_federation(cfg, data, rng):
    """Returns list of clients: dict(train_idx, test_idx, test_source('te'), group)."""
    K = cfg["n_clients"]
    if data["natural_clients"] == "center":
        # natural hospitals; optionally split each hospital into `sub_per_center` sub-clients
        S = cfg.get("sub_per_center", 1)
        clients = []
        for cid in sorted(torch.unique(data["ctr"]).tolist()):
            tr = np.where(data["ctr"].numpy() == cid)[0]; rng.shuffle(tr)
            te = np.where(data["cte"].numpy() == cid)[0]
            for part in np.array_split(tr, S):
                clients.append(dict(train_idx=np.sort(part), test_idx=te, group=int(cid)))
        return clients
    parts = dirichlet_partition(data["ytr"].numpy(), K, cfg["alpha"], rng)
    tests = matched_test_split(parts, data["ytr"].numpy(), data["yte"].numpy(), cfg.get("test_per_client", 500), rng)
    return [dict(train_idx=p, test_idx=t, group=0) for p, t in zip(parts, tests)]


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, num_classes, d=128):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Linear(128, d)
        self.head = nn.Linear(d, num_classes)

    def embed(self, x):
        return self.proj(self.features(x))

    def forward(self, x):
        z = self.embed(x)
        return z, self.head(z)


class ResNetEnc(nn.Module):
    def __init__(self, num_classes, d=128, pretrained=True):
        super().__init__()
        import torchvision
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            m = torchvision.models.resnet18(weights=w)
        except Exception as e:  # no internet -> random init
            print("WARNING: could not load pretrained ResNet-18 weights:", e)
            m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Identity()
        self.backbone = m
        self.proj = nn.Linear(512, d)
        self.head = nn.Linear(d, num_classes)

    def embed(self, x):
        return self.proj(self.backbone(x))

    def forward(self, x):
        z = self.embed(x)
        return z, self.head(z)


def make_model(cfg, num_classes):
    if cfg["model"] == "cnn":
        return SmallCNN(num_classes, cfg["proto_dim"])
    if cfg["model"] == "resnet18":
        return ResNetEnc(num_classes, cfg["proto_dim"], pretrained=cfg.get("pretrained", True))
    raise ValueError(cfg["model"])


# ----------------------------------------------------------------------------------------------
# GPU data pipeline (data kept as uint8 on the device; normalisation + light augmentation on the fly)
# ----------------------------------------------------------------------------------------------
class GPUData:
    def __init__(self, data, device):
        self.xtr = data["xtr"].to(device); self.xte = data["xte"].to(device)
        self.ytr = data["ytr"].to(device); self.yte = data["yte"].to(device)
        if data["norm"] == "cifar":
            self.mean, self.std = CIFAR_MEAN.to(device), CIFAR_STD.to(device)
        else:
            self.mean, self.std = IMNET_MEAN.to(device), IMNET_STD.to(device)

    def prep(self, x, augment):
        x = x.float().div_(255.0)
        if augment:
            flip = torch.rand(x.shape[0], device=x.device) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
            pad = max(2, x.shape[-1] // 8)
            xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
            i, j = np.random.randint(0, 2 * pad + 1, size=2)
            x = xp[:, :, i:i + x.shape[2], j:j + x.shape[3]]
        return (x - self.mean) / self.std


# ----------------------------------------------------------------------------------------------
# Attacks on submitted prototypes
# ----------------------------------------------------------------------------------------------
def alie_z(n, m):
    s = math.floor(n / 2 + 1) - m
    q = (n - s) / n
    q = min(max(q, 0.51), 0.99)
    return NormalDist().inv_cdf(q)


def _tangent(v, mu):
    t = v - (v @ mu) * mu
    return t / (t.norm() + 1e-8)


def honest_like(benign_P, mu, k, c, state):
    """A prototype that looks like an honest client's: honest mean + median honest offset in a random,
    client-specific tangent direction (so colluders are not near-duplicates)."""
    r = float((benign_P - mu).norm(dim=1).median())
    gen = torch.Generator().manual_seed(1000003 * (k + 1) + 7919 * (c + 1) + 31 * state.get("rnd", 0))
    j = _tangent(torch.randn(mu.shape[0], generator=gen), mu)
    return l2n(mu + r * j)


def _scores_B_M(P, c, anchor_sets, classes):
    """B (class-direction) and M (margin) of each row of P for class c, max over anchor sets (FedTRAP style)."""
    center = l2n(weighted_geomed(P, torch.ones(P.shape[0])))
    ci = classes.index(c)
    Bs, Ms = [], []
    for anc in anchor_sets:
        G = torch.stack([anc[cc] for cc in classes])
        sims = P @ G.T
        own = sims[:, ci].clone(); sims[:, ci] = -2
        Ms.append((own - sims.max(1).values).numpy())
        dirs = l2n(G - G[ci:ci + 1]); dirs[ci] = 0
        Bs.append((l2n(P - center) @ dirs.T).max(1).values.numpy())
    return np.max(np.stack(Bs), 0), np.min(np.stack(Ms), 0)


def scoreaware_prototype(c, benign_P, mu, g_prev, perm, state, k, z0=2.0, margin=0.5):
    """White-box adaptive attack: the largest step towards class perm[c] whose class-direction (B) and
    margin (M) robust z-scores stay below FedTRAP's threshold z0 - margin, computed exactly as FedTRAP does
    against the honest prototypes of the round (binary search on the step size)."""
    classes = state["classes"]
    if g_prev is None or any(cc not in g_prev for cc in classes) or perm[c] not in g_prev:
        return honest_like(benign_P, mu, k, c, state)
    anchor_sets = [state["robust_centers"], {cc: g_prev[cc] for cc in classes}]
    anchor_sets = [a for a in anchor_sets if all(cc in a for cc in classes)]
    v = _tangent(g_prev[perm[c]] - g_prev[c], mu)
    base = honest_like(benign_P, mu, k, c, state)
    def ok(s):
        p = l2n(base + s * v)
        B, M = _scores_B_M(torch.cat([benign_P, p[None]]), c, anchor_sets, classes)
        zB, zM = robust_z(B)[-1], robust_z(M)[-1]
        return (np.nan_to_num(zB) <= z0 - margin) and (-np.nan_to_num(zM) <= z0 - margin), p
    lo, hi, best = 0.0, 2.0, base
    good, p = ok(hi)
    if good:
        return p
    for _ in range(8):
        mid = (lo + hi) / 2
        good, p = ok(mid)
        if good:
            lo, best = mid, p
        else:
            hi = mid
    return best


def craft_malicious(attack, c, benign_P, g_prev, rnd, cfg, perm, state, k):
    """Return a (unit-norm) prototype for class c sent by malicious client k."""
    d = benign_P.shape[1]
    mu = l2n(benign_P.mean(0))
    state["rnd"] = rnd
    gamma_t = min(cfg.get("steer_gamma_max", 1.0), cfg.get("steer_gamma0", 0.05) * (rnd + 1))
    def steer_vec():
        if g_prev is None or c not in g_prev or perm[c] not in g_prev:
            return honest_like(benign_P, mu, k, c, state)
        return l2n(mu + gamma_t * (g_prev[perm[c]] - g_prev[c]))
    if attack == "single":        # poison only one class; look honest on all others
        return steer_vec() if c == cfg.get("target_class", 0) else honest_like(benign_P, mu, k, c, state)
    if attack == "onoff":         # steering every other block of 5 rounds, honest-looking otherwise
        return steer_vec() if (rnd // 5) % 2 == 1 else honest_like(benign_P, mu, k, c, state)
    if attack == "late":          # honest-looking until round `late_start`, then steering
        return steer_vec() if rnd >= cfg.get("late_start", 20) else honest_like(benign_P, mu, k, c, state)
    if attack == "offdir":        # displacement orthogonal to all class-difference directions (B ~ 0 by design)
        if g_prev is None or any(cc not in g_prev for cc in state["classes"]):
            return honest_like(benign_P, mu, k, c, state)
        D = torch.stack([g_prev[cc] - g_prev[c] for cc in state["classes"] if cc != c] + [mu])
        Q, _ = torch.linalg.qr(D.T)
        gen = torch.Generator().manual_seed(4242 + 17 * c)        # shared by colluders
        u = torch.randn(d, generator=gen); u = u - Q @ (Q.T @ u); u = u / (u.norm() + 1e-8)
        jit = honest_like(benign_P, mu, k, c, state) - mu
        return l2n(mu + 0.3 * jit + gamma_t * u)
    if attack == "scoreaware":
        return scoreaware_prototype(c, benign_P, mu, g_prev, perm, state, k, z0=cfg.get("atk_z0", 2.0))
    if attack == "gaussian":
        return l2n(torch.randn(d))
    if attack == "signflip":
        return -mu
    if attack == "alie":
        n = benign_P.shape[0] + cfg["_n_mal"]
        z = alie_z(n, cfg["_n_mal"])
        return l2n(benign_P.mean(0) - z * benign_P.std(0, unbiased=False))
    if attack == "classswap":
        # semantically valid prototype of another class, sent as class c (stealthy label-flip on prototypes)
        tgt = perm[c]
        Pt = state["benign_by_class"].get(tgt)
        return l2n(Pt.mean(0)) if Pt is not None else mu
    if attack in ("steer", "adaptive"):
        # Trajectory-steering (inspired by BAPFL's prototype-poisoning strategy): consistently pull the
        # global prototype of class c towards the global prototype of class perm[c], a little more each round.
        if g_prev is None or c not in g_prev or perm[c] not in g_prev:
            return mu
        v = g_prev[perm[c]] - g_prev[c]
        if attack == "steer":
            gamma = min(cfg.get("steer_gamma_max", 1.0), cfg.get("steer_gamma0", 0.05) * (rnd + 1))
            return l2n(mu + gamma * v)
        # adaptive: stay inside the benign spread (distance = median benign distance) but always on the
        # side that steers towards perm[c]; also limit per-round change to the median benign self-drift.
        r = (benign_P - mu).norm(dim=1).median().item()
        u = v - (v @ mu) * mu
        u = u / (u.norm() + 1e-8)
        jit = torch.randn(d); jit = jit - (jit @ mu) * mu
        cand = l2n(mu + r * l2n(u + 0.5 * l2n(jit)))
        prev = state["mal_prev"].get((k, c))
        if prev is not None:
            step = state.get("benign_drift_med", r)
            delta = cand - prev
            if delta.norm() > step:
                cand = l2n(prev + delta / delta.norm() * step)
        state["mal_prev"][(k, c)] = cand
        return cand
    raise ValueError(attack)


# ----------------------------------------------------------------------------------------------
# Aggregators (per class; inputs: P (n x d) unit vectors, w (n,) weights)
# ----------------------------------------------------------------------------------------------
def agg_mean(P, w, **kw):
    return l2n((w[:, None] * P).sum(0) / w.sum())


def agg_median(P, w, **kw):
    return l2n(P.median(0).values)


def agg_trimmed(P, w, beta=0.2, **kw):
    n = P.shape[0]; t = int(math.floor(beta * n))
    if n - 2 * t < 1:
        return agg_median(P, w)
    S = P.sort(0).values
    return l2n(S[t:n - t].mean(0))


def agg_krum(P, w, f_frac=0.3, **kw):
    n = P.shape[0]; f = max(1, int(f_frac * n))
    if n <= 2 * f + 2:
        f = max(0, (n - 3) // 2)
    D = torch.cdist(P, P) ** 2
    k = max(1, n - f - 2)
    scores = D.sort(1).values[:, 1:k + 1].sum(1)
    m = max(1, n - f)
    sel = scores.argsort()[:m]
    return l2n(P[sel].mean(0))


def weighted_geomed(P, w, iters=10, eps=1e-6):
    w = w / w.sum()
    z = (w[:, None] * P).sum(0)
    for _ in range(iters):
        d = (P - z).norm(dim=1).clamp_min(eps)
        a = w / d
        z = (a[:, None] * P).sum(0) / a.sum()
    return z


def agg_geomed(P, w, **kw):
    return l2n(weighted_geomed(P, torch.ones_like(w)))


def agg_mean_uniform(P, w, **kw):
    return l2n(P.mean(0))


def agg_geomed_weighted(P, w, **kw):          # RFA with count weights
    return l2n(weighted_geomed(P, w))


def _clip_counts(w, factor=3.0):
    return torch.minimum(w, factor * w.median())


def agg_clip_mean(P, w, **kw):                # FedProto with counts clipped at 3x the class median
    wc = _clip_counts(w)
    return l2n((wc[:, None] * P).sum(0) / wc.sum())


def agg_clip_geomed(P, w, **kw):              # count-clipped, count-weighted geometric median
    return l2n(weighted_geomed(P, _clip_counts(w)))


def agg_cclip(P, w, c=None, g_prev=None, iters=3, **kw):
    """Centered clipping (Karimireddy et al., 2021) around the previous global prototype; radius = median
    distance of the uploads to the centre."""
    v = g_prev[c].clone() if (g_prev and c in g_prev) else P.median(0).values
    for _ in range(iters):
        delta = P - v
        nrm = delta.norm(dim=1).clamp_min(1e-12)
        tau = nrm.median()
        v = v + (delta * torch.clamp(tau / nrm, max=1.0)[:, None]).mean(0)
    return l2n(v)


def agg_bulyan(P, w, f_frac=0.2, **kw):
    """Bulyan (El Mhamdi et al., 2018): iterative Krum selection of n-2f vectors, then coordinate-wise
    trimmed mean of the beta = n-4f values closest to the median."""
    n = P.shape[0]; f = max(1, int(f_frac * n))
    while f > 0 and n < 4 * f + 3:
        f -= 1
    if f == 0:
        return agg_median(P, w)
    rest = list(range(n)); sel = []
    while len(sel) < n - 2 * f:
        Q = P[rest]; m = len(rest)
        if m <= 2:
            sel += rest; break
        D = torch.cdist(Q, Q) ** 2
        kk = max(1, m - f - 2)
        sc = D.sort(1).values[:, 1:kk + 1].sum(1)
        i = int(sc.argmin()); sel.append(rest.pop(i))
    S = P[sel]; beta = max(1, len(sel) - 2 * f)
    med = S.median(0).values
    idx = (S - med).abs().argsort(0)[:beta]
    return l2n(torch.gather(S, 0, idx).mean(0))


def agg_flame(P, w, **kw):
    """FLAME-style clustering (Nguyen et al., 2022) on cosine distances with HDBSCAN (min cluster size
    n/2+1); the majority cluster is averaged. Norm clipping is moot for unit prototypes; DP noise omitted."""
    n = P.shape[0]
    if n < 4:
        return agg_median(P, w)
    Dm = (1 - (P @ P.T)).clamp_min(0).double().numpy()
    try:
        from sklearn.cluster import HDBSCAN
        try:
            hd = HDBSCAN(min_cluster_size=n // 2 + 1, metric="precomputed", allow_single_cluster=True, copy=True)
        except TypeError:
            hd = HDBSCAN(min_cluster_size=n // 2 + 1, metric="precomputed", allow_single_cluster=True)
        lab = hd.fit_predict(Dm)
    except Exception:
        from sklearn.cluster import AgglomerativeClustering
        lab = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(Dm)
    vals, cnt = np.unique(lab[lab >= 0], return_counts=True)
    if len(vals) == 0:
        return l2n(P.mean(0))
    keep = torch.as_tensor(lab == vals[cnt.argmax()])
    return l2n(P[keep].mean(0))


def agg_foolsgold(P, w, c=None, ids=None, state=None, g_prev=None, **kw):
    """FoolsGold (Fung et al., 2020) adapted to prototypes: per-class history of each client's prototype
    offsets; clients whose histories are too similar to another client's are down-weighted."""
    hist = state.setdefault("fg_hist", {})
    ref = g_prev[c] if (g_prev and c in g_prev) else torch.zeros(P.shape[1])
    H = []
    for i, k in enumerate(ids):
        hist[(k, c)] = hist.get((k, c), torch.zeros(P.shape[1])) + (P[i] - ref)
        H.append(hist[(k, c)])
    H = torch.stack(H); n = H.shape[0]
    if n < 2:
        return l2n(P.mean(0))
    cs = (l2n(H) @ l2n(H).T).numpy(); np.fill_diagonal(cs, 0)
    v = cs.max(1)
    for i in range(n):
        for j in range(n):
            if i != j and v[j] > v[i]:
                cs[i, j] *= v[i] / v[j]
    wv = np.clip(1 - cs.max(1), 0, 1)
    if wv.max() > 0:
        wv = wv / wv.max()
    wv[wv == 1] = 0.99
    with np.errstate(divide="ignore", invalid="ignore"):
        wv = np.log(wv / (1 - wv)) + 0.5
    wv = np.nan_to_num(np.clip(wv, 0, 1), nan=0.0, posinf=1.0, neginf=0.0)
    if wv.sum() <= 0:
        return l2n(P.mean(0))
    wt = torch.tensor(wv, dtype=torch.float32)
    return l2n((wt[:, None] * P).sum(0) / wt.sum())


BASELINE_AGGS = {"fedproto": agg_mean, "median": agg_median, "trimmed": agg_trimmed,
                 "fedproto_uniform": agg_mean_uniform, "geomed_w": agg_geomed_weighted, "clip_mean": agg_clip_mean,
                 "clip_geomed": agg_clip_geomed, "cclip": agg_cclip, "bulyan": agg_bulyan, "flame": agg_flame,
                 "foolsgold": agg_foolsgold,
                 "krum": agg_krum, "geomed": agg_geomed}


class FedTRAP:
    """Trajectory-Aware Robust Prototype aggregation (server-side, stateful).

    Per client-class prototype it computes robust z-scores (median/MAD across clients) of
      D : angular deviation from the robust (geometric-median) centre. OFF by default since v6: it caught no
          attacker that M/B/S did not already catch, and it was the only score that excluded the smallest,
          genuinely different hospital in Fed-ISIC2019 (benign heterogeneity).
      T : self-drift w.r.t. the client's own EMA prototype (temporal)          -> sudden jumps
      M : angular class margin w.r.t. last global prototypes (low = suspicious)-> label noise / class swaps
      S : excess similarity to another client (near-duplicate submissions)    -> colluding / crafted clients
    and at client level
      A : persistent alignment between the client's displacement and the global drift of the class
          (EMA over rounds)                                                     -> trajectory steering
      B : persistent class-directed displacement: the client's offset from the robust centre points
          towards another class's global prototype (EMA over rounds)            -> steering / swaps / backdoors
    Aggregation weights are trust-sharpened ((trust/max)^sharp) and use clipped sample counts.
    Only deviations beyond z0 robust-sigmas are penalised, so ordinary heterogeneity is tolerated.
    Trust is a reputation (EMA) of exp(-penalty / tau); clients below `gate` trust are excluded and the
    rest are aggregated with a trust x count weighted spherical geometric median.
    """

    def __init__(self, n_clients, beta=0.7, tau=2.0, z0=2.0, w_D=0.0, w_T=1.0, w_M=1.0, w_S=1.0, w_A=1.0,
                 w_B=1.0, use_geomed=True, gate=0.6, ema=0.5, align_ema=0.8, sharp=8.0, count_clip=0.0, tol=0.1,
                 size_aware=True, anchor="dual", trust_level="client"):
        self.K = n_clients; self.beta = beta; self.tau = tau; self.z0 = z0
        self.w = dict(D=w_D, T=w_T, M=w_M, S=w_S, A=w_A, B=w_B)
        self.sharp = sharp; self.count_clip = count_clip; self.tol = tol; self.size_aware = size_aware
        self.n_class_rounds = 0; self.n_unscored = 0; self.n_fallback = 0   # instrumentation only
        self.anchor = anchor
        # v10 variant (default "client" = unchanged v8 behaviour). "class": independent trust per (client, class),
        # driven by that class's penalties and a per-(client, class) EMA of B. "hybrid": weight uses min(client, class) trust.
        self.trust_level = trust_level; self.ctrust = {}; self.bema = {}
        self.comp_sum = {n: np.zeros(n_clients) for n in "DTMSAB"}; self.comp_cnt = np.zeros(n_clients)
        self.bdir = np.zeros(n_clients); self.last_weights = {}
        self.use_geomed = use_geomed; self.gate = gate; self.ema_m = ema; self.align_m = align_ema
        self.trust = np.ones(n_clients); self.ema = {}; self.align = np.zeros(n_clients)
        self.g_prev = None; self.g_prev2 = None
        self.last_scores = np.zeros(n_clients)

    def _pen(self, z, sign=1.0):
        z = np.nan_to_num(sign * z)
        return np.maximum(0.0, z - self.z0)

    def aggregate(self, subs, num_classes):
        """subs: dict client -> dict class -> (proto tensor, count)."""
        per_client = {k: [] for k in subs}
        align_obs = {k: [] for k in subs}
        bdir_obs = {k: [] for k in subs}
        classes = sorted({c for k in subs for c in subs[k]})
        cache = {}
        # Class anchors for the margin (M) and class-direction (B) scores. "robust": this round's UNWEIGHTED
        # spherical geometric median of each class's submissions. It ignores reported sample counts and trust, so
        # attackers cannot first shift the reference they are judged against (with "global", the last aggregated
        # prototypes, inflated-count class-swappers dragged the reference and then looked normal: Fed-ISIC2019, v6).
        # "global": last round's aggregated prototypes (smooth; catches in-spread steering early, but can be dragged
        # by inflated-count attackers before they are caught). "dual" (default): score against BOTH and keep the larger
        # penalty, so an attacker has to fool the current robust consensus and the trusted history at the same time.
        anchor_sets = []
        if self.anchor in ("robust", "dual"):
            ar = {}
            for c in classes:
                ids_c = [k for k in subs if c in subs[k]]
                if len(ids_c) >= 3:
                    ar[c] = l2n(weighted_geomed(torch.stack([subs[k][c][0] for k in ids_c]), torch.ones(len(ids_c))))
                elif self.g_prev is not None and c in self.g_prev:
                    ar[c] = self.g_prev[c]
            anchor_sets.append(ar)
        if self.anchor in ("global", "dual") and self.g_prev is not None:
            anchor_sets.append({c: self.g_prev[c] for c in classes if c in self.g_prev})
        anchor_sets = [a for a in anchor_sets if all(cc in a for cc in classes)]
        for c in classes:
            ids = [k for k in subs if c in subs[k]]
            if len(ids) < 4:
                continue
            P = torch.stack([subs[k][c][0] for k in ids])
            center = l2n(weighted_geomed(P, torch.ones(len(ids))))
            D = (1 - P @ center).numpy()
            T = np.array([(P[i] - self.ema[(k, c)]).norm().item() if (k, c) in self.ema else np.nan
                          for i, k in enumerate(ids)])
            Sm = P @ P.T; Sm.fill_diagonal_(-2)
            S = Sm.max(1).values.numpy()
            Ms, Bs = [], []
            ci = classes.index(c)
            for anc in anchor_sets:
                G = torch.stack([anc[cc] for cc in classes])
                sims = P @ G.T
                own = sims[:, ci].clone(); sims[:, ci] = -2
                Ms.append((own - sims.max(1).values).numpy())
                # B: class-directed displacement. Does the client's offset from the robust centre point at
                # another class's prototype? Benign heterogeneity gives offsets in "random" directions;
                # steering / swapping / backdoor-style poisoning pushes towards a specific other class.
                dirs = l2n(G - G[ci:ci + 1]); dirs[ci] = 0
                Bs.append((l2n(P - center) @ dirs.T).max(1).values.numpy())
            if Bs:
                Bc = np.max(np.stack(Bs), 0)
                for i, k in enumerate(ids):
                    bdir_obs[k].append(Bc[i])
            if self.g_prev is not None and self.g_prev2 is not None and c in self.g_prev and c in self.g_prev2:
                drift = self.g_prev[c] - self.g_prev2[c]
                if drift.norm() > 1e-6:
                    A = (l2n(P - center) @ l2n(drift)).numpy()
                    for i, k in enumerate(ids):
                        align_obs[k].append(A[i])
            # sample-size-aware penalties: a prototype averaged over few samples deviates more by chance
            # (sampling noise ~ 1/sqrt(n)), so deviation-type penalties are scaled by min(1, sqrt(n / median n)).
            # Excess similarity (S) is not scaled: small samples do not make prototypes more similar.
            ncls = np.array([subs[k][c][1] for k in ids], dtype=float)
            fsz = np.minimum(1.0, np.sqrt(ncls / max(np.median(ncls), 1e-9))) if self.size_aware else np.ones(len(ids))
            pD = self.w["D"] * self._pen(robust_z(D)) * fsz
            pT = self.w["T"] * self._pen(robust_z(T)) * fsz
            pM = (self.w["M"] * np.max(np.stack([self._pen(robust_z(m), -1.0) for m in Ms]), 0) * fsz) if Ms \
                else np.zeros(len(ids))
            pS = self.w["S"] * self._pen(robust_z(S))
            pen = pD + pT + pM + pS
            if self.trust_level != "client":
                bc = np.zeros(len(ids))
                if Bs:
                    for i, k in enumerate(ids):
                        self.bema[(k, c)] = self.align_m * self.bema.get((k, c), 0.0) + (1 - self.align_m) * float(Bc[i])
                    bc = np.array([self.bema[(k, c)] for k in ids])
                pBc = self.w["B"] * self._pen(robust_z(bc)) * fsz
                for i, k in enumerate(ids):
                    sc = float(pen[i] + pBc[i])
                    self.ctrust[(k, c)] = self.beta * self.ctrust.get((k, c), 1.0) + (1 - self.beta) * math.exp(-sc / self.tau)
            for i, k in enumerate(ids):
                per_client[k].append(pen[i])
                for nm, arr in (("D", pD), ("T", pT), ("M", pM), ("S", pS)):
                    self.comp_sum[nm][k] += arr[i] / max(1, len(subs[k]))
            cache[c] = (ids, P)
        for k in subs:
            if align_obs[k]:
                self.align[k] = self.align_m * self.align[k] + (1 - self.align_m) * float(np.mean(align_obs[k]))
            if bdir_obs[k]:
                self.bdir[k] = self.align_m * self.bdir[k] + (1 - self.align_m) * float(np.mean(bdir_obs[k]))
        ks = list(subs.keys())
        ntot = np.array([sum(n for _, n in subs[k].values()) for k in ks], dtype=float)
        fcl = np.minimum(1.0, np.sqrt(ntot / max(np.median(ntot), 1e-9))) if self.size_aware else np.ones(len(ks))
        pA = self.w["A"] * self._pen(robust_z(self.align[ks])) * fcl
        pB = self.w["B"] * self._pen(robust_z(self.bdir[ks])) * fcl
        penA = pA + pB
        for j, k in enumerate(ks):
            self.comp_sum["A"][k] += pA[j]; self.comp_sum["B"][k] += pB[j]; self.comp_cnt[k] += 1
        score = np.zeros(self.K)
        for j, k in enumerate(ks):
            base = float(np.mean(per_client[k])) if per_client[k] else 0.0
            score[k] = base + penA[j]
        self.last_scores = score
        for k in ks:
            self.trust[k] = self.beta * self.trust[k] + (1 - self.beta) * math.exp(-score[k] / self.tau)
        g = {}
        for c in classes:
            self.n_class_rounds += 1
            if c not in cache:
                self.n_unscored += 1
                ids = [k for k in subs if c in subs[k]]
                P = torch.stack([subs[k][c][0] for k in ids])
                g[c] = l2n(weighted_geomed(P, torch.ones(len(ids))))
                continue
            ids, P = cache[c]
            n = np.array([subs[k][c][1] for k in ids], dtype=float)
            if self.count_clip and self.count_clip > 0:      # sample-count inflation cannot buy influence
                n = np.minimum(n, self.count_clip * np.median(n))
            # tolerant sharpening: clients within `tol` of the median trust keep full weight (benign spread is
            # not punished); clients clearly below it are down-weighted steeply, below `gate` excluded.
            if self.trust_level == "client":
                reff = np.array([self.trust[k] for k in ids]); tref = max(float(np.median(self.trust[ks])) - self.tol, 1e-6)
            else:
                rc = np.array([self.ctrust.get((k, c), 1.0) for k in ids])
                reff = rc if self.trust_level == "class" else np.minimum(rc, np.array([self.trust[k] for k in ids]))
                tref = max(float(np.median(reff)) - self.tol, 1e-6)
            tw = np.array([min(1.0, r / tref) ** self.sharp if r >= self.gate else 0.0 for r in reff])
            w = torch.tensor(tw * n, dtype=torch.float32)
            if w.sum() <= 0:
                self.n_fallback += 1
                w = torch.ones(len(ids))
            self.last_weights[c] = dict(zip(ids, (w / w.sum()).tolist()))
            g[c] = l2n(weighted_geomed(P, w)) if self.use_geomed else l2n((w[:, None] * P).sum(0) / w.sum())
        for k in subs:
            for c, (p, n) in subs[k].items():
                self.ema[(k, c)] = p.clone() if (k, c) not in self.ema else \
                    l2n(self.ema_m * self.ema[(k, c)] + (1 - self.ema_m) * p)
        if self.g_prev is not None:
            self.g_prev2 = {c: v.clone() for c, v in self.g_prev.items()}
        merged = dict(self.g_prev or {}); merged.update(g)
        self.g_prev = {c: v.clone() for c, v in merged.items()}
        return g


# ----------------------------------------------------------------------------------------------
# Federated prototype learning loop
# ----------------------------------------------------------------------------------------------
DEFAULTS = dict(algo_version="v8", dataset="cifar10", model="cnn", n_clients=20, alpha=0.5, rounds=50, local_epochs=1,
                batch_size=64, lr=0.01, momentum=0.9, wd=5e-4, proto_dim=128, lam=1.0, method="fedtrap",
                attack="none", eps=0.0, noisy_frac=0.0, noise_source="cifar10n", seed=0, eval_every=10,
                test_per_client=500, sub_per_center=1, img_size=96, pretrained=True, amp=True,
                fedtrap=dict(), save_traj=False, traj_class=0, steer_gamma0=0.05, steer_gamma_max=1.0)


def evaluate(model, gd, idx, g, C, balanced=False):
    model.eval()
    ys, ph, pp = [], [], []
    G = torch.stack([g[c] if c in g else torch.zeros_like(next(iter(g.values()))) for c in range(C)]).to(gd.xte.device) \
        if g else None
    with torch.no_grad():
        for b in range(0, len(idx), 512):
            ii = torch.as_tensor(idx[b:b + 512], device=gd.xte.device)
            x = gd.prep(gd.xte[ii], False)
            z, logits = model(x)
            ys.append(gd.yte[ii]); ph.append(logits.argmax(1))
            if G is not None:
                pp.append((l2n(z.float()) @ G.T).argmax(1))
    y = torch.cat(ys); h = torch.cat(ph)
    p = torch.cat(pp) if pp else h

    def acc(pred):
        if not balanced:
            return (pred == y).float().mean().item()
        rec = [((pred == y) & (y == c)).sum().item() / max(1, (y == c).sum().item()) for c in torch.unique(y).tolist()]
        return float(np.mean(rec))
    return acc(h), acc(p)


def run_experiment(cfg, data, out_dir=None, verbose=True):
    full = copy.deepcopy(DEFAULTS); full.update(cfg); cfg = full
    rid = run_id(cfg)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, rid + ".json")
        if os.path.exists(path):
            if verbose:
                print("skip (done):", rid)
            return json.load(open(path))
    set_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
    C = data["num_classes"]
    clients = build_federation(cfg, data, rng)
    K = len(clients); cfg["n_clients"] = K
    n_mal = int(round(cfg["eps"] * K)) if cfg["attack"] != "none" else 0
    mal = set(rng.choice(K, size=n_mal, replace=False).tolist()) if n_mal else set()
    cfg["_n_mal"] = n_mal
    benign_ids = [k for k in range(K) if k not in mal]
    # noisy clients (real human label noise from CIFAR-N); chosen among benign clients
    ytr_used = data["ytr"].clone()
    noisy = set()
    if cfg["noisy_frac"] > 0:
        n_noisy = int(round(cfg["noisy_frac"] * len(benign_ids)))
        noisy = set(rng.choice(benign_ids, size=n_noisy, replace=False).tolist())
        noisy_labels = data["ytr_noisy"]
        for k in noisy:
            ii = torch.as_tensor(clients[k]["train_idx"])
            ytr_used[ii] = noisy_labels[ii]
    gd = GPUData(dict(data, ytr=ytr_used), DEVICE)
    perm = {c: (c + 1) % C for c in range(C)}
    balanced = data["natural_clients"] == "center"

    model = make_model(cfg, C).to(DEVICE)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    states = {k: copy.deepcopy(init_state) for k in benign_ids}
    agg = FedTRAP(K, **cfg["fedtrap"]) if cfg["method"] == "fedtrap" else None
    g = {}
    hist, trust_hist, traj, agg_times = [], [], [], []
    use_amp = cfg["amp"] and DEVICE.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    atk_state = {"mal_prev": {}}
    base_state = {}
    t0 = time.time()
    for rnd in range(cfg["rounds"]):
        subs = {}
        G = torch.stack([g[c] for c in range(C)]).to(DEVICE) if len(g) == C else None
        drifts = []
        for k in benign_ids:
            model.load_state_dict(states[k]); model.train()
            opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["wd"])
            idx = clients[k]["train_idx"]
            for _ in range(cfg["local_epochs"]):
                order = np.random.permutation(idx)
                for b in range(0, len(order), cfg["batch_size"]):
                    ii = torch.as_tensor(order[b:b + cfg["batch_size"]], device=DEVICE)
                    if len(ii) < 2:
                        continue
                    x = gd.prep(gd.xtr[ii], True); y = gd.ytr[ii]
                    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                        enabled=(cfg["amp"] and DEVICE.type == "cuda")):
                        z, logits = model(x)
                        loss = F.cross_entropy(logits, y)
                    if G is not None and cfg["lam"] > 0:
                        zn = l2n(z.float())
                        loss = loss + cfg["lam"] * ((zn - G[y]) ** 2).sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            states[k] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
            # local prototypes (no augmentation)
            model.eval(); sums = torch.zeros(C, cfg["proto_dim"], device=DEVICE); cnt = torch.zeros(C, device=DEVICE)
            with torch.no_grad():
                for b in range(0, len(idx), 512):
                    ii = torch.as_tensor(idx[b:b + 512], device=DEVICE)
                    zn = l2n(model.embed(gd.prep(gd.xtr[ii], False)).float())
                    yy = gd.ytr[ii]
                    sums.index_add_(0, yy, zn); cnt += torch.bincount(yy, minlength=C).float()
            subs[k] = {c: (l2n(sums[c]).cpu(), float(cnt[c])) for c in range(C) if cnt[c] > 0}
        # benign statistics available to an omniscient attacker
        benign_by_class = {}
        for c in range(C):
            ps = [subs[k][c][0] for k in benign_ids if c in subs[k]]
            if ps:
                benign_by_class[c] = torch.stack(ps)
        atk_state["benign_by_class"] = benign_by_class
        if "prev_benign" in atk_state:
            dd = [(subs[k][c][0] - atk_state["prev_benign"][(k, c)]).norm().item()
                  for k in benign_ids for c in subs[k] if (k, c) in atk_state["prev_benign"]]
            if dd:
                atk_state["benign_drift_med"] = float(np.median(dd))
        atk_state["prev_benign"] = {(k, c): subs[k][c][0] for k in benign_ids for c in subs[k]}
        atk_state["classes"] = sorted(benign_by_class.keys())
        if cfg["attack"] == "scoreaware" and mal:
            atk_state["robust_centers"] = {cc: l2n(weighted_geomed(P_, torch.ones(P_.shape[0])))
                                           for cc, P_ in benign_by_class.items()}
        benign_cnt_med = {cc: float(np.median([subs[k][cc][1] for k in benign_ids if cc in subs[k]]))
                          for cc in benign_by_class}
        for k in (mal if cfg["attack"] != "absent" else []):   # "absent": malicious clients upload nothing (control)
            own_classes = np.unique(data["ytr"][clients[k]["train_idx"]].numpy()).tolist()
            cnts = np.bincount(data["ytr"][clients[k]["train_idx"]].numpy(), minlength=C)
            subs[k] = {}
            for c in own_classes:
                if c in benign_by_class:
                    p = craft_malicious(cfg["attack"], c, benign_by_class[c], g if g else None, rnd, cfg, perm, atk_state, k)
                    mode = cfg.get("count_mode", "mult")
                    n_rep = {"mult": float(cnts[c]) * cfg.get("count_mult", 1.0),
                             "median": benign_cnt_med[c], "half": 0.5 * benign_cnt_med[c]}[mode]
                    subs[k][c] = (p, n_rep)
        # aggregation
        ta = time.time()
        if agg is not None:
            g_new = agg.aggregate(subs, C)
            trust_hist.append(agg.trust.tolist())
        else:
            g_new = {}
            fn = BASELINE_AGGS[cfg["method"]]
            for c in range(C):
                ids = [k for k in subs if c in subs[k]]
                if not ids:
                    continue
                P = torch.stack([subs[k][c][0] for k in ids])
                w = torch.tensor([subs[k][c][1] for k in ids], dtype=torch.float32)
                g_new[c] = fn(P, w, c=c, ids=ids, state=base_state, g_prev=g if g else None)
        agg_times.append(time.time() - ta)
        g.update(g_new)
        if cfg["save_traj"]:
            c0 = cfg["traj_class"]
            traj.append({"round": rnd, "global": g[c0].tolist() if c0 in g else None,
                         "clients": {int(k): subs[k][c0][0].tolist() for k in subs if c0 in subs[k]}})
        if (rnd + 1) % cfg["eval_every"] == 0 or rnd == cfg["rounds"] - 1:
            accs = []
            for k in benign_ids:
                model.load_state_dict(states[k])
                accs.append(evaluate(model, gd, clients[k]["test_idx"], g, C, balanced))
            a = np.array(accs)
            rec = dict(round=rnd + 1, acc_head=float(a[:, 0].mean()), acc_proto=float(a[:, 1].mean()),
                       acc_head_per_client=a[:, 0].tolist(), acc_proto_per_client=a[:, 1].tolist(),
                       elapsed=time.time() - t0)
            hist.append(rec)
            if verbose:
                print(f"[{rid}] round {rnd + 1}: head={rec['acc_head']:.4f} proto={rec['acc_proto']:.4f} "
                      f"({rec['elapsed']:.0f}s)")
    # detection metrics (FedTRAP only)
    det = {}
    if agg is not None:
        from sklearn.metrics import roc_auc_score
        lab = np.array([1 if k in mal else 0 for k in range(K)]); s = 1 - agg.trust
        if 0 < lab.sum() < K:
            det["auroc_malicious"] = float(roc_auc_score(lab, s))
            flagged = agg.trust < agg.gate
            det["tpr"] = float(flagged[lab == 1].mean()); det["fpr"] = float(flagged[lab == 0].mean())
        det["class_rounds"] = int(agg.n_class_rounds); det["unscored_class_rounds"] = int(agg.n_unscored)
        det["fallback_class_rounds"] = int(agg.n_fallback)
        det["component_penalty_mean"] = {nm: (agg.comp_sum[nm] / np.maximum(agg.comp_cnt, 1)).round(4).tolist()
                                         for nm in agg.comp_sum}
        if agg.last_weights and mal:
            det["mal_weight_share"] = float(np.mean([sum(v for kk, v in wc.items() if kk in mal)
                                                     for wc in agg.last_weights.values()]))
        if noisy:
            ben = np.array(benign_ids); labn = np.array([1 if k in noisy else 0 for k in ben])
            if 0 < labn.sum() < len(ben):
                det["auroc_noisy_vs_clean"] = float(roc_auc_score(labn, (1 - agg.trust)[ben]))
        groups = np.array([clients[k]["group"] for k in range(K)])
        flagged = agg.trust < agg.gate
        det["fpr_by_group"] = {int(gq): float(flagged[(groups == gq) & (lab == 0)].mean())
                               for gq in np.unique(groups) if ((groups == gq) & (lab == 0)).any()}
    clean_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    res = dict(run_id=rid, config=clean_cfg, malicious=sorted(int(m) for m in mal), noisy=sorted(int(n) for n in noisy),
               history=hist, final=hist[-1] if hist else {}, detection=det, trust_history=trust_hist,
               agg_time_mean_s=float(np.mean(agg_times)), total_time_s=time.time() - t0,
               traj=traj if cfg["save_traj"] else None, device=str(DEVICE))
    if out_dir:
        with open(path, "w") as f:
            json.dump(res, f)
    return res
