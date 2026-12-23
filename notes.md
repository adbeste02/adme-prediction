# Project notes

Running log for the ADME prediction project. Date each entry. Bring the
"Questions" section to conversations when something is stuck.

---

## Questions to ask

-

## Problems encountered

-

## Decisions made and why

-

## Things that surprised me

-

---

## Phase 1 answers

**From `explore_molecules.py`:**

1. Ranked these by logP from memory, then compared with the table. Where my
   intuition was off, and why:

2. PFOS descriptors vs the drugs. What this suggests about applying a
   drug-trained model to PFAS:

3. Atorvastatin violates Lipinski's rules but sells enormously. What that
   says about rules of thumb as features:

**From `explore_dataset.py`:**

4. RMSE of a mean-prediction baseline: ___
   RMSE of using RDKit calculated logP directly: ___

5. Test scaffolds unseen in training — random split: ___%
   scaffold split: ___%

6. What kinds of molecules this dataset contains, and what it would not
   generalize to:

---

## Results log

| Date | Model | Split | RMSE | MAE | R² | Notes |
|---|---|---|---|---|---|---|
| | | | | | | |
