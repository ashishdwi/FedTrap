# FedTRAP

Code and results for the paper **"FedTRAP: Trust-weighted robust aggregation of prototypes against prototype poisoning in federated learning"** (A. K. Dwivedi, submitted to *Neurocomputing*).

FedTRAP is a server-side aggregation rule for prototype-based federated learning (FedProto-style). It scores every uploaded class prototype by **class geometry**: does the client's displacement point towards another class (score *B*), and does the prototype keep a positive margin to its own class (score *M*)? Both are measured against two anchors: the round's unweighted geometric median and the previous global prototypes. The scores are turned into robust, sample-size-aware penalties, then into a trust score per client. Trust decides whose sample counts are honoured in a normalised weighted geometric median. Clients need no changes.

## Files

| File | Contents |
|---|---|
| `fedtrap.py` | Everything needed to run one experiment: data loaders, Dirichlet partitioning, models, the attacks, the 12 baseline aggregators, the `FedTRAP` aggregator and `run_experiment()` |
| `experiments.py` | All experiment groups of the paper and a small command-line runner |
| `tables.py` | Prints the paper's result tables (mean ± std over seeds) from the run files |
| `figures.py` | Draws the paper's result figures into `figures/` |
| `analysis.py` | Loads the run files into a table; used by `tables.py` and `figures.py` |
| `results.zip` | The JSON file of every run reported in the paper, plus the design pilots (975 runs) |

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or later. The experiments ran with PyTorch 2.11 on an NVIDIA T4 GPU. A CIFAR-10 run takes about 4 minutes on that GPU.

## Reproduce the tables and figures from the stored results

```bash
unzip results.zip            # creates results/paper/
python tables.py results/paper
python figures.py results/paper
```

## Re-run experiments

```bash
python experiments.py --list                        # groups and number of runs
python experiments.py --groups main_c10 seeds       # e.g. Table 3
```

Datasets are downloaded automatically into `data/` (or into the folder given by the environment variable `FEDTRAP_DATA`):

- CIFAR-10, CIFAR-100 and the CIFAR-10N labels come from torchvision and the CIFAR-N repository.
- Fed-ISIC2019 comes from the Hugging Face dataset `flwrlabs/fed-isic2019`.

Each run is written to `results/<run_id>.json`, where the run id contains a hash of the full configuration. Finished runs are skipped, so an interrupted job can simply be restarted.

| Paper result | Groups |
|---|---|
| Table 3 and primary analysis (CIFAR-10, α = 0.5) | `main_c10`, `seeds`, `seeds_more_c10`, `primary10` |
| Further defences (count dilemma) | `new_baselines` |
| Held-out CIFAR-100 | `cifar100`, `trust_c100` |
| Evasive adversaries, count cap, trust granularity | `new_attacks`, `fedtrap_clip`, `trust_variants` |
| Extreme label skew (α = 0.1) | `main_c10`, `hetero_seeds` |
| Malicious fraction | `eps_sweep` |
| CIFAR-10N | `noisy_c10n`, `noisy_seeds` |
| Fed-ISIC2019 | `isic`, `isic_seeds` |
| Ablation and sensitivity | `ablation`, `sensitivity` |

Some baseline runs in `results.zip` were produced before a version tag was added to the configuration. Re-running them gives the same accuracies under a different run id.

## Using the FedTRAP aggregator on its own

```python
import torch, fedtrap as ft

agg = ft.FedTRAP(n_clients=20)          # defaults of the paper; trust_level="hybrid" and count_clip=3.0 are options
# every round: uploads[client][class] = (L2-normalised prototype tensor, reported sample count)
global_protos = agg.aggregate(uploads, num_classes=10)   # dict class -> global prototype
trust = agg.trust                                         # current trust score of every client
```

Main options:
- `z0` (2.0): penalty threshold in robust standard deviations.
- `tau` (2.0) and `beta` (0.7): trust update.
- `gate` (0.6): clients with lower trust are excluded.
- `tol` (0.1) and `sharp` (8): trust sharpening.
- `anchor` (`"dual"`).
- `count_clip`: cap reported counts at this multiple of the class median; 0 means off.
- `trust_level`: `"client"` (default), `"class"` or `"hybrid"`.

## Method names in the code

`fedproto` (count-weighted mean), `median`, `trimmed`, `krum` (Multi-Krum), `geomed` (RFA), `fedproto_uniform` (unweighted mean), `geomed_w` (count-weighted geometric median), `clip_geomed` (count-capped), `cclip` (centered clipping), `bulyan`, `flame`, `foolsgold`, `fedtrap`.

Attacks: `gaussian`, `signflip`, `alie`, `classswap`, `steer` (trajectory steering), `adaptive`, `onoff`, `late`, `offdir`, `scoreaware`, `single`, plus `absent` (attackers upload nothing; used as a reference).

## Citation

```bibtex
@article{dwivedi2026fedtrap,
  title   = {{FedTRAP}: Trust-weighted robust aggregation of prototypes against prototype poisoning in federated learning},
  author  = {Dwivedi, Ashish Kumar},
  journal = {Submitted to Neurocomputing},
  year    = {2026}
}
```

## License

MIT
