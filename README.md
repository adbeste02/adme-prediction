# When should a molecular property model not be trusted?

Predicting lipophilicity (logD at pH 7.4) from molecular structure, with the
effort weighted toward the question that matters in practice: knowing in
advance which predictions are unreliable.

An accurate average is not enough in drug discovery. A confidently wrong
prediction sends a chemist to the bench to measure a compound that was never
worth measuring. This project builds conventional and graph-neural-network
models, evaluates both under a split that reflects real use, and then tests
two different ways of flagging predictions that should be ignored.

**Status:** complete through model evaluation, reliability analysis, and a
graph neural network comparison.

---

## Headline results

| | |
|---|---|
| Best model | Message-passing graph neural network (PyTorch, written from scratch) |
| Test RMSE (scaffold split) | **0.665 ± 0.030** across 4 seeds (target SD = 1.20) |
| Best conventional model | Gradient boosting on fingerprints + descriptors, 0.738 |
| Penalty for honest evaluation | +0.09 RMSE vs a random split |
| Reliability signal that works | Nearest-neighbour similarity (ρ = −0.19, p = 9e-05) |
| Reliability signal that doesn't | Ensemble disagreement (ρ = 0.10, p = 0.04) |

**Practical recommendation:** do not trust predictions for molecules whose
Tanimoto similarity to the nearest training compound is below ~0.60. In this
test set that is 241 of 420 molecules — not a rare edge case.

---

## Data

4,200 compounds from ChEMBL with experimental octanol/water distribution
coefficients (logD, pH 7.4), curated by AstraZeneca and distributed with
MoleculeNet. All SMILES parse cleanly with RDKit.

The data is not committed to this repository; `explore_dataset.py` downloads
and caches it.

---

## Why scaffold splits

Pharmaceutical datasets are full of close relatives, because drug discovery
works by making a promising compound and then synthesising dozens of
variations on it. Split such a dataset randomly and family members land on
both sides, so the model is tested on near-twins of molecules it trained on.

Measured directly: under a random split, **42.7%** of test-set Murcko
scaffolds also appear in training. Under a scaffold split, **0%**.

Every number reported here uses the scaffold split. The random split is
included only to measure how much it flatters the model.

| Features | Model | Random | Scaffold | Penalty |
|---|---|---|---|---|
| combined | gradient boosting | 0.650 | **0.738** | +0.088 |
| combined | random forest | 0.669 | 0.764 | +0.095 |
| combined | ridge | 0.796 | 0.872 | +0.076 |
| fingerprint | gradient boosting | 0.792 | 0.877 | +0.085 |
| descriptors | gradient boosting | 0.789 | 0.913 | +0.124 |
| — | mean baseline | 1.192 | 1.167 | −0.025 |

(Test RMSE. The mean baseline ignores structure entirely, so it has nothing
to gain from seeing a molecule's relatives — its small negative "penalty" is
noise, and serves as a control.)

Two observations worth noting. Combining fingerprints with whole-molecule
descriptors beats either representation alone, so the information is
complementary rather than redundant. And descriptors carry the largest
penalty, while fingerprints carry the smallest — substructure fragments
recur across scaffold families even when whole cores do not.

---

## Does a learned representation beat hand-designed features?

A Morgan fingerprint expands outward from each atom using a rule fixed in
advance and identical for every prediction task. A message-passing network
does something structurally similar, but learns the rule — and learns it
specifically for predicting logD. Whether that pays off on 3,360 training
molecules is an open question: published comparisons on datasets this size
often favour gradient boosting.

**Architecture.** Written in plain PyTorch, without torch-geometric (torch
2.16 removed the public `torch.jit.script` API that PyG 2.8.1 still calls).
Atoms carry 41 features (element, degree, formal charge, hydrogens,
hybridization, aromaticity, ring membership, mass); bonds carry 7. Three
rounds of message passing, so each atom's final vector reflects everything
within three bonds of it; mean and max pooling over atoms; a two-layer
prediction head. 239,617 parameters — about 71 per training molecule, which
is why dropout, weight decay and early stopping all matter.

Permutation invariance is a property of the architecture rather than
something learned: reordering a molecule's atoms leaves the prediction
unchanged to floating-point exactness, which the module asserts on import.

**Result: the GNN wins, by more than run-to-run variation.**

| Seed | Best valid RMSE | Test RMSE | Test R² |
|---|---|---|---|
| 42 | 0.751 | 0.635 | 0.703 |
| 0 | 0.774 | 0.662 | 0.677 |
| 1 | 0.753 | 0.707 | 0.632 |
| 2 | 0.761 | 0.655 | 0.684 |
| **mean ± sd** | | **0.665 ± 0.030** | **0.674** |

Against 0.738 for the best conventional model on the identical split, that is
a mean advantage of 0.073 — roughly 2.4× the seed-to-seed standard deviation.
Even the worst seed beat the baseline.

![Training loss and validation RMSE across epochs](images/gnn_training.png)

**Two caveats stated plainly.** Training loss fell to 0.11 while validation
stalled near 0.75, so the model memorised a substantial part of the training
set; early stopping restored the best weights (epoch 71 for seed 42) rather
than the last. And the comparison is not perfectly fair: the GNN effectively
got four attempts while gradient boosting ran one untuned configuration. A
tuned baseline would likely close part of the gap.

**A third observation worth recording.** Validation and test rankings barely
agree across seeds — seed 1 had the second-best validation score and the
worst test score. With 420 molecules in each held-out set, both estimates are
noisy enough that one does not reliably predict the other.

---

## Does the model know when it is unsure?

**Method.** Ten gradient boosting models, each trained on a bootstrap
resample of the training set with a different seed. (The reliability analyses
in this section and the next use the gradient boosting model, so that
uncertainty, applicability domain and error analysis all describe the same
predictions.) The spread of their
predictions for a given molecule is the uncertainty estimate.

**Result: the signal is close to useless.**

| Uncertainty bin | Mean SD | RMSE |
|---|---|---|
| 1 (lowest) | 0.146 | 0.556 |
| 2 | 0.195 | 0.731 |
| 3 | 0.230 | 0.658 |
| 4 | 0.270 | 0.821 |
| 5 (highest) | 0.352 | 0.817 |

Spearman ρ = 0.10 (p = 0.04) — barely significant and far too weak to act on.
The bins are not even monotonic. Only **51.7%** of measured values fell within
two standard deviations of the ensemble mean, where a calibrated interval
would give ~95%.

**Why.** Bootstrap ensemble spread measures one thing: how much the answer
depends on which training examples a model happened to see. It cannot measure
whether the whole approach is wrong for a molecule. All ten models share the
same features and algorithm, so when the representation misleads them, they
are misled in unison — they agree confidently and are wrong together.

The ensemble still earns its place: averaging improved RMSE from 0.738 to
0.724. It just does not tell you when to distrust the average.

---

## Is this molecule like anything the model has seen?

**Method.** For each test molecule, the Tanimoto similarity to its single
nearest training compound. This asks whether the training set contains *any*
relevant precedent — not whether the molecule is typical.

**Result: this works.**

| Similarity range | n | RMSE | R² |
|---|---|---|---|
| 0.21–0.34 | 84 | 0.883 | 0.537 |
| 0.34–0.46 | 84 | 0.779 | 0.503 |
| 0.46–0.62 | 84 | 0.782 | 0.648 |
| 0.63–0.75 | 84 | 0.536 | 0.742 |
| 0.75–1.00 | 84 | 0.575 | 0.673 |

![Four-panel analysis: predictions with uncertainty intervals, RMSE by uncertainty bin, error versus structural similarity, and RMSE by applicability domain bin](images/phase4_analysis.png)

Spearman ρ = −0.19 (p = 9e-05). Error rises by roughly 50% between the most
and least familiar molecules.

The worst 20 predictions average 0.43 similarity against 0.55 for the test
set as a whole, but only 0.27 uncertainty against 0.24 — structural distance
flags the failures, ensemble disagreement does not.

This also shows what scaffold splitting does *not* guarantee. A 0% scaffold
overlap still leaves test molecules ranging from 0.21 to 1.00 in similarity
to training. Scaffold identity is a convenient proxy for novelty, not a
measure of it.

---

## What the failures have in common

The 20 worst predictions were compared against the rest of the test set for
19 substructure patterns (Fisher exact test, p-values uncorrected).

![Twelve worst-predicted molecules with measured and predicted logD values](images/worst_predictions.png)

| Substructure | Worst 20 | Rest | Odds ratio | p |
|---|---|---|---|---|
| Carboxylic acid | 30.0% | 7.5% | 5.29 | 0.004 |
| Basic amine | 35.0% | 66.8% | 0.27 | 0.007 |
| Amide | 55.0% | 51.8% | 1.14 | 0.822 |
| Aromatic 5-ring with N | 50.0% | 36.2% | 1.76 | 0.239 |

**A caution on eyeballing structures.** Inspecting the worst predictions by
hand suggested amides and nitrogen-containing five-membered rings, since 11
of 12 rendered structures contained an amide. Neither survives a base-rate
comparison: amides appear in roughly half of all molecules in this dataset,
so their presence among the failures is what chance predicts. Visual pattern-
finding on 20 molecules generates hypotheses; it does not test them.

**What does hold up** is a four-fold enrichment of carboxylic acids, and a
strong *depletion* of basic amines. Errors also concentrate at the extremes
of the measured range:

| Measured logD quintile | Mean signed error | RMSE |
|---|---|---|
| −1.48 to 1.33 | **+0.728** | 1.006 |
| 1.34 to 2.10 | +0.162 | 0.681 |
| 2.11 to 2.60 | +0.041 | 0.492 |
| 2.62 to 3.24 | −0.200 | 0.466 |
| 3.25 to 4.50 | **−0.687** | 0.817 |

Monotonic regression toward the mean: the model overpredicts polar compounds,
underpredicts lipophilic ones, and is roughly twice as accurate in the middle
of the range as at either end — the extremes being where a medicinal chemist
most needs an answer.

**Mechanism.** A carboxylic acid has a pKa around 4–5, so at pH 7.4 it is
essentially fully deprotonated. Charged species partition poorly into
octanol, driving measured logD well below the neutral-molecule logP.
`MolLogP`, one of the model's most informative descriptors, is a calculated
property of the *neutral* molecule and has no concept of pH. For acids it
therefore overestimates systematically, placing them in the quintile where
the mean error is +0.73.

Basic amines are the instructive contrast. They are also ionizable, but
protonated amines form ion pairs that partition more readily, so the
logP-to-logD penalty is smaller — and they are predicted *better* than
average. Testing "has any ionizable group" shows no effect at all (RMSE 0.723
vs 0.726), because acids and bases pull in opposite directions and cancel.

**The implied fix is a descriptor, not a bigger model.** Supplying a
predicted pKa, or a calculated logD rather than logP, would address the
dominant error mode directly.

---

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python explore_molecules.py       # RDKit familiarisation
python explore_dataset.py         # download, characterise, build splits
python baseline.py                # 4 models x 3 representations x 2 splits
python analysis.py                # ensemble, applicability domain, errors
python substructure_analysis.py   # substructure enrichment, error profile

python molgraph.py                # self-check: graph conversion and batching
python gnn.py                     # self-check: forward pass, permutation invariance
python train_gnn.py               # train the GNN and compare against the baseline
```

Random seeds are fixed throughout. `baseline.py` and `analysis.py` take a few
minutes each; `train_gnn.py` trains in well under a minute on an Apple M5.
Change `SEED` in `train_gnn.py` to reproduce the four-seed table.

---

## Layout

```
explore_molecules.py      descriptors and fingerprints on familiar drugs
explore_dataset.py        download, EDA, Murcko scaffold split
featurize.py              SMILES -> descriptors / fingerprint / combined
baseline.py               conventional models, both splits
analysis.py               uncertainty, applicability domain, worst cases
substructure_analysis.py  enrichment testing and error profiling
molgraph.py               SMILES -> graph tensors, batching with index offsets
gnn.py                    message-passing network in plain PyTorch
train_gnn.py              training loop, early stopping, baseline comparison
docs/project_plan.md      phased plan and checklist
notes.md                  running log and results
output/                   generated tables and figures
```

---

## Limitations

- **The ionization problem is unaddressed.** The clearest error mode has an
  obvious fix (a pKa or logD descriptor) that is not yet implemented.
- **Uncertainty is not calibrated.** Ensemble intervals cover ~52% rather
  than 95%; they should not be read as probabilities.
- **Scaffold splitting is a proxy.** It guarantees no shared cores, not
  genuine novelty — hence the separate similarity analysis.
- **2D representations only.** Fingerprints and descriptors encode
  connectivity, not conformation. Properties governed by three-dimensional
  shape would need a different approach.
- **One endpoint, one dataset.** Findings here may not transfer to other ADME
  properties, particularly those less driven by composition.
- **4,200 molecules is small.** This constrains model capacity, and is why
  the GNN memorises the training set long before validation error bottoms out.
- **Single split, 420 test molecules.** Validation and test rankings disagree
  across seeds, so the absolute figures carry more uncertainty than one
  decimal place suggests. Cross-validation over several scaffold splits would
  give a firmer estimate.
- **The model comparison is not tuned symmetrically.** Four GNN seeds against
  one untuned gradient boosting configuration.

---

## Next

- Add predicted pKa as a descriptor and re-measure the acid error mode. The
  interesting result would be a subgroup improvement, not a headline RMSE
  change — acids are only 7.5% of the data.
- Separate the two explanations for the acid failures. Acids may be harder
  because ionization costs them more logD than it costs bases, or simply
  because they are rare in training (7.5% vs 67% for basic amines).
  Subsampling acids out of the training set and watching acid-specific error
  respond would distinguish the two.
- Repeat the uncertainty analysis with an ensemble of GNNs, to test whether a
  different model family disagrees more informatively.
- Tune the gradient boosting baseline so the comparison is symmetric.
- Sweep fingerprint radius and bit count.
- Multi-task model across several ADME endpoints.
- Streamlit interface returning a prediction, an uncertainty estimate, and an
  applicability-domain flag for a pasted structure.

---

## Context

Built by Alexander Beste (MS Applied Data Science, University of Chicago; BS
Chemistry, Wake Forest). The emphasis on knowing when a model fails comes
from two years as a laboratory technician in an exposure science lab at Duke,
where the cost of a misdirected measurement was measured in weeks of bench
work.
