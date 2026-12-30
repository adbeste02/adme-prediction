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
   intuition was off, and why: I knew that colesterol and PFOS had high LogP,
   but I did not know that atorvastatin had such a high logP as well. Caffeine 
   and penicillin G having a low logP makes sense based on what I know, though I
   had little knowledge about metformin beforehand. 

2. PFOS descriptors vs the drugs. What this suggests about applying a
   drug-trained model to PFAS: PFOS has 1 lipinski violation, but it is molecular 
   weight, and it is only the second largest molecule after atorvastatin. However,
   None of the rest of the drugs have such a high concentration of perflourinated 
   carbon bonds, making it more challenging to model due to the different physical 
   nature and the lack of previous information. 

3. Atorvastatin violates Lipinski's rules but sells enormously. What that
   says about rules of thumb as features: Based on my current knowledge and what I 
   could find on the internet, it seems that Lipinski rule violations are not 
   dealbreakers, but just require more consideration about delivery. Based on 
   research on the internet, 1 violation requires a design note, while 2 requires 
   more research on whether it needs an active channel for uptake, a possible 
   prodrug formulation, or to take another way than orally

**From `explore_dataset.py`:**

4. RMSE of a mean-prediction baseline: 1.20
   RMSE of using RDKit calculated logP directly: 1.752

5. Test scaffolds unseen in training — random split: 42.7%
   scaffold split: 0%

6. What kinds of molecules this dataset contains, and what it would not
   generalize to: This dataset contains mostly drugs-like molecules. The 
   mean MW is 383, with quartiles at 306 and 457, which matches up with
   typical drugs. Mean logP is 3.28, which is typical for medicinal drugs.
   75% of molecules have more than 3 rings, and the mean for heavy atoms is
   27, all traits of drug-like molecules. 

**From 'analysis.py' :**

7. Does uncertainty track error? Quote the Spearman rho. roh = 0.102
   which would mean the correlation is very weak. When one model is 
   wrong about a molecule, usually the rest are. This means we can not
   trust variations in the model to determine whether the LogD prediction
   of a molecule is accurate. 

8. Where does RMSE start degrading with similarity? Propose a
   threshold below which predictions should not be trusted. RMSE starts 
   degrading around the 60% similarity point, as it drops from 0.536 to 0.782. 
   The cuttoff should probably be at 60% (mayb 62%, as thats the start of the 
   lower range)

9. Open output/worst_predictions.png and look at the structures as a
   chemist. What do the failures share? Charged groups? Unusual
   scaffolds? Very large molecules? Write 3-4 sentences -- this is
   the part of the project nobody else can write. The group of molecules 
   with the largest number of worst predictions often contain carboxylic acids.
   This is for two reasons. One, only 7.5% of the molecules in the data contain
   carboxylic acids. Two, the PKA of carboxylic acids are from 4-5 usually. The 
   models are testing at a pH of 7.4, meaning almost all of the carboxylic acids 
   are deprotonated. MolLogP only looks at the neutral version of the molecule, 
   so the LogD was off because of that. 

**From 'train_gnn.py' :**

1. GNN test RMSE vs the gradient boosting baseline. Which won, and
   by how much relative to run-to-run variation?
   GNN was better by about 0.073 RMSE on average, with the best being 0.104
   and the worst being 0.032, meaning neural networks are better than the best
   traditional method

2. Look at output/gnn_training.png. Did validation RMSE flatten or
   start rising? What does that say about capacity vs data size?
   RMSE started to flatten aroudn 50, but it kept incrementally getting smaller.
   Then it plateaued and started to increase at 71

3. If the GNN did not win, what would you need to make it win --
   more data, a different architecture, or pretraining?
   The first option would be more data, as that would allow higher accuracy. The 
   second option is a smaller model, dropping hidden_dim from 128 to 64 would 
   cause more generalization. 


---

## Results log

scaffold split
[descriptors]  (15 features)
  mean (dummy)         RMSE 1.167  MAE 0.929  R2 -0.004
  ridge                RMSE 1.040  MAE 0.817  R2  0.202
  random forest        RMSE 0.915  MAE 0.710  R2  0.383
  gradient boosting    RMSE 0.913  MAE 0.711  R2  0.385

[fingerprint]  (2,048 features)
  mean (dummy)         RMSE 1.167  MAE 0.929  R2 -0.004
  ridge                RMSE 0.955  MAE 0.728  R2  0.327
  random forest        RMSE 0.927  MAE 0.718  R2  0.367
  gradient boosting    RMSE 0.877  MAE 0.688  R2  0.433

[combined]  (2,063 features)
  mean (dummy)         RMSE 1.167  MAE 0.929  R2 -0.004
  ridge                RMSE 0.872  MAE 0.668  R2  0.440
  random forest        RMSE 0.764  MAE 0.592  R2  0.570
  gradient boosting    RMSE 0.738  MAE 0.565  R2  0.598

random split
[descriptors]  (15 features)
  mean (dummy)         RMSE 1.192  MAE 0.960  R2 -0.000
  ridge                RMSE 0.963  MAE 0.754  R2  0.348
  random forest        RMSE 0.783  MAE 0.587  R2  0.569
  gradient boosting    RMSE 0.789  MAE 0.598  R2  0.562

[fingerprint]  (2,048 features)
  mean (dummy)         RMSE 1.192  MAE 0.960  R2 -0.000
  ridge                RMSE 0.869  MAE 0.674  R2  0.469
  random forest        RMSE 0.867  MAE 0.661  R2  0.471
  gradient boosting    RMSE 0.792  MAE 0.605  R2  0.558

[combined]  (2,063 features)
  mean (dummy)         RMSE 1.192  MAE 0.960  R2 -0.000
  ridge                RMSE 0.796  MAE 0.611  R2  0.555
  random forest        RMSE 0.669  MAE 0.502  R2  0.685
  gradient boosting    RMSE 0.650  MAE 0.488  R2  0.703

Summary: test RMSE
split                          random  scaffold  penalty
features    model                                       
combined    gradient boosting   0.650     0.738    0.088
            mean (dummy)        1.192     1.167   -0.025
            random forest       0.669     0.764    0.095
            ridge               0.796     0.872    0.076
descriptors gradient boosting   0.789     0.913    0.124
            mean (dummy)        1.192     1.167   -0.025
            random forest       0.783     0.915    0.132
            ridge               0.963     1.040    0.077
fingerprint gradient boosting   0.792     0.877    0.085
            mean (dummy)        1.192     1.167   -0.025
            random forest       0.867     0.927    0.060
            ridge               0.869     0.955    0.086

Notes: The scaffold had higher RMSE and MAE for combined, descriptor
and the fingerprint than the random. This is most likely due to the 
scaffolding method grouping similar molecules into families that were 
kept together in either the test or train data. In the random, often 
similar molecules were in the train and test dataset, leading to the 
model seeming more accurate. The only category this was not true was 
for the dummy mean, which is just noise difference between the random 
and scaffolding set. The other thing of note is the descriptors have 
the largest penalties compared to fingerprints and combines. However,
combined with gradient boosting still has the lowest RMSE of the 
scaffolded methods.

**From 'analysis.py' results**

================================================================
1. ENSEMBLE UNCERTAINTY
================================================================
  10 models trained          

  Ensemble RMSE 0.724, R2 0.614
  Mean uncertainty (SD) 0.239, range 0.094-0.645

  Spearman correlation, uncertainty vs absolute error: rho = 0.102 (p = 3.6e-02)
  True value within +/- 2 SD of the ensemble mean: 51.7%
  (A calibrated Gaussian interval would give about 95%. Ensemble
   spread alone measures model disagreement, not measurement noise,
   so under-coverage here is expected -- not a bug to hide.)

  RMSE by uncertainty bin:
 bin  n  mean_uncertainty  RMSE   MAE
   1 84             0.146 0.556 0.446
   2 84             0.195 0.731 0.550
   3 84             0.230 0.658 0.517
   4 84             0.270 0.821 0.638
   5 84             0.352 0.817 0.631

================================================================
2. APPLICABILITY DOMAIN
================================================================
  Computing nearest-neighbour similarities
  Similarity to nearest training molecule: mean 0.551, range 0.211-1.000
  Test molecules with similarity < 0.40: 132 of 420

  Spearman correlation, similarity vs absolute error: rho = -0.190 (p = 8.6e-05)
  (Negative means: less similar to training -> larger errors.)

  RMSE by similarity bin:
 bin  n similarity_range  mean_similarity  RMSE    R2
   1 84        0.21-0.34            0.292 0.883 0.537
   2 84        0.34-0.46            0.394 0.779 0.503
   3 84        0.46-0.62            0.537 0.782 0.648
   4 84        0.63-0.75            0.694 0.536 0.742
   5 84        0.75-1.00            0.836 0.575 0.673

================================================================
3. CHEMICAL ERROR ANALYSIS
================================================================

  Worst 10 predictions:
 measured  predicted  error  uncertainty  nn_similarity  MolWt
    -1.01       1.32   2.33         0.20           0.32 318.35
    -0.93       1.30   2.23         0.30           0.27 255.27
    -1.27       0.95   2.22         0.19           0.35 335.39
     4.20       2.22  -1.98         0.26           0.25 646.65
    -1.48       0.50   1.98         0.21           0.32 168.18
    -0.12       1.79   1.91         0.34           0.61 299.40
     0.20       2.11   1.91         0.26           0.39 366.81
     2.03       0.15  -1.88         0.19           0.30 262.35
     1.91       0.03  -1.88         0.24           0.43 176.18
     1.23       3.10   1.87         0.35           0.36 620.69

  How the worst 20 differ from the test set (largest gaps first):
       descriptor  worst_20_mean  all_test_mean  difference  pct_difference
     FractionCSP3           0.21           0.30       -0.09           -29.7
NumRotatableBonds           4.25           5.19       -0.94           -18.1
    NumHAcceptors           4.55           5.20       -0.65           -12.6
         BalabanJ           1.92           1.73        0.20            11.4
          NOCount           5.75           6.16       -0.41            -6.7
            MolMR          99.53         106.32       -6.79            -6.4
        RingCount           3.50           3.70       -0.20            -5.3
 NumAromaticRings           2.85           2.71        0.14             5.1

  Worst 20: mean uncertainty 0.274 vs 0.239 overall
  Worst 20: mean similarity 0.429 vs 0.551 overall


**From 'train_gnn.py' results**

SEED = 42
================================================================
TRAINING
================================================================
  epoch   1  train loss 1.4398  valid RMSE 1.0995  best 1.0995 (ep 1)
  epoch  10  train loss 0.5230  valid RMSE 0.8476  best 0.8476 (ep 10)
  epoch  20  train loss 0.3910  valid RMSE 0.9032  best 0.8261 (ep 17)
  epoch  30  train loss 0.2986  valid RMSE 0.8197  best 0.8174 (ep 23)
  epoch  40  train loss 0.2485  valid RMSE 0.7955  best 0.7885 (ep 37)
  epoch  50  train loss 0.2092  valid RMSE 0.7629  best 0.7629 (ep 50)
  epoch  60  train loss 0.1918  valid RMSE 0.7724  best 0.7548 (ep 57)
  epoch  70  train loss 0.1467  valid RMSE 0.7604  best 0.7548 (ep 57)
  epoch  80  train loss 0.1358  valid RMSE 0.7772  best 0.7509 (ep 71)
  epoch  90  train loss 0.1119  valid RMSE 0.7571  best 0.7509 (ep 71)
  epoch 100  train loss 0.1060  valid RMSE 0.7518  best 0.7509 (ep 71)
  early stop at epoch 101: no improvement for 30 epochs
  trained in 37s, best validation RMSE 0.7509 at epoch 71
  training curves written to output/gnn_training.png

================================================================
TEST SET (touched once)
================================================================
  GNN:  RMSE 0.635  MAE 0.501  R2 0.703
  Best conventional: gradient boosting (combined)  RMSE 0.738  R2 0.598

  The GNN is 0.104 RMSE better than the best hand-designed representation.

SEED = 0
  trained in 40s, best validation RMSE 0.7741 at epoch 91
  GNN:  RMSE 0.662  MAE 0.508  R2 0.677
  The GNN is 0.076 RMSE better than the best hand-designed representation.
SEED = 1
  trained in 27s, best validation RMSE 0.7534 at epoch 44
  GNN:  RMSE 0.707  MAE 0.550  R2 0.632
  The GNN is 0.032 RMSE better than the best hand-designed representation.
SEED = 2
  trained in 31s, best validation RMSE 0.7607 at epoch 63
  GNN:  RMSE 0.655  MAE 0.504  R2 0.684
  The GNN is 0.084 RMSE better than the best hand-designed representation.