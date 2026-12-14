# IML exam study guide

Dec 10, 2026 · @Arnau

## How to use this guide

The final exam is on **Tuesday 15 December 2026**. It covers T1 to T10 plus T12 up to slide 61, the theory behind the labs (Works 1 to 3), and the mandatory readings and videos linked from the slides. The expected format is about 20 multiple-choice and 5 open questions, with no calculator.

- Each topic section explains the ideas you need, in the order the course taught them. For the full derivations, go to the matching file in *Theory Study Notes*.
- Each topic ends with **practice questions** (multiple choice and open). Answers are hidden in toggles, so try them first.
- Hand calculations in the exam use small numbers. The practice problems show the kind of arithmetic you can do on paper (distances, entropy with simple logs, k-means steps, confusion-matrix metrics).
- The last section lists every mandatory reading and video with the key ideas from each one. Where a reading only repeats the slides, the guide says so and points to the section that covers it.

The final mark is 0.4 × Exam + 0.6 × Work, and it only counts if Exam ≥ 3.5 and Work ≥ 4.5.

## T1–T2. What machine learning is, and supervised learning

Machine learning builds programs that improve at a task from data instead of being explicitly programmed. Supervised learning does this from labelled pairs (x, y), picking a hypothesis that minimises a cost function, usually with gradient descent.

### Definitions

- **Samuel (1959):** ML gives computers the ability to learn *without being explicitly programmed*.
- **Simon:** learning is any process by which a system *improves performance from experience*.
- **Mitchell (1998):** a program learns from experience **E** with respect to task **T** and performance measure **P** if its performance at T, measured by P, improves with E. A well-posed learning problem is the triple ⟨T, P, E⟩.

The spam example is a typical exam question. **T** = classifying emails as spam or not. **P** = the fraction of emails classified correctly. **E** = watching you label emails as spam or not.

**Why use ML?** Hand-coding the knowledge is too hard or costly (the *knowledge engineering bottleneck*). Systems can also adapt to individual users, and ML can find new knowledge in large databases (data mining). ML makes sense when (1) a pattern exists, (2) we cannot write it down mathematically and (3) we have data on it. The data is the essential ingredient, which is why ML is also called *learning from data*.

**Designing a learner** takes four choices: the training experience, the target function (what to learn), how to represent it, and the learning algorithm. The learner outputs a hypothesis h, which is tested on test data, and the result feeds back to the learner.

### Paradigms

| Paradigm | Given | Find | Examples |
| --- | --- | --- | --- |
| Supervised (prediction) | Pairs (x, y) | A mapping from a new x to its y | Regression (continuous y), classification (discrete y) |
| Unsupervised (understanding) | Only x | Structure in the data | Clustering, density estimation, dimensionality reduction |
| Reinforcement (control) | A system you act on: actions a, percepts p, reward r | A policy from percepts to actions that maximises long-term reward | Flying a helicopter, backgammon |

Semi-supervised learning uses a few labelled and many unlabelled examples. Active learning lets the learner ask for labels. Recommender systems predict the items a user will like from user–user or item–item similarity.

**History in one line per decade:** 1950s Samuel's checkers player → 1960s Perceptron (Rosenblatt), whose limits were shown by Minsky and Papert → 1970s symbolic AI, expert systems and ID3 → 1980s backpropagation and decision trees → 1990s SVMs, boosting, random forests and EM → 2000s large-scale data → 2010s deep learning (CNNs, AlphaGo 2016) → 2020s transformers, LLMs and generative AI.

### Elements of a supervised problem

There is an **unknown target function** g: X → Y. We only see the training pairs (x₁, y₁), …, (xₙ, yₙ). A **learning algorithm** searches a **hypothesis set H** and returns a **final hypothesis f ≈ g**. A dataset has *instances* (examples, samples), described by *features* (attributes, dimensions). The feature to predict is the *target* (label, class, dependent variable).

**Linear regression** is the running example. Hypothesis f(x) = w₀ + w₁x. Cost = mean squared error:

```latex
J(w_0,w_1)=\frac{1}{2N}\sum_{i=1}^{N}\left(w_0+w_1x_i-y_i\right)^2
```

The ½ only cancels the 2 that appears when you differentiate, so the minimum is the same. Each point (w₀, w₁) of parameter space is one line in data space. The cost surface for linear regression is a convex bowl, drawn as elliptical contour lines, with a single minimum.

### Gradient descent

Start from a guess, then repeatedly step in the direction that decreases the cost fastest, which is minus the gradient. Update both parameters *simultaneously*:

```latex
w_j := w_j - t\,\frac{\partial J}{\partial w_j},\qquad \frac{\partial J}{\partial w_0}=\frac1N\sum_i (f(x_i)-y_i),\qquad \frac{\partial J}{\partial w_1}=\frac1N\sum_i (f(x_i)-y_i)\,x_i
```

- **Learning rate t:** too small makes it slow. Too large makes it overshoot, oscillate or diverge. A *fixed* t can still converge, because the gradient itself shrinks near the minimum.
- **Convex** function: the chord between any two points of the graph lies above the graph. For a differentiable function, the graph lies above every tangent. With a convex cost, every local minimum is the global one. A non-convex surface can have several valleys, so the result depends on the starting point.
- A direction Δx is a descent direction only if ∇fᵀΔx < 0. Steepest descent uses Δx = −∇f.

### Evaluation splits

1. **Train / test:** learn on D\_train and estimate performance on D\_test (this simulates new data).
2. **Train / validation:** to choose between models, train both on D\_train and pick the one that does better on D\_validation.
3. **Train / validation / test:** the validation score of the model you picked is *optimistically biased*, because you chose it for scoring well there. An untouched test set gives an honest estimate.

### Practice: T1–T2

**MCQ 1.** In Mitchell's definition, for a system that learns to play chess by playing against itself, what is E? (a) Winning games (b) Percentage of games won (c) Games played against itself (d) Playing chess

- Answer

  (c). T = playing chess, P = percentage of games won, E = the games played against itself.

**MCQ 2.** Gradient descent with a very large learning rate on a convex cost will most likely: (a) converge faster to the minimum (b) overshoot and possibly diverge (c) get stuck in a local minimum (d) need more data

- Answer

  (b). A convex cost has no spurious local minima, so (c) is wrong. A huge step jumps over the bowl.

**MCQ 3.** Predicting whether a tumour is malignant from an image is: (a) regression (b) classification (c) clustering (d) reinforcement learning

- Answer

  (b). The output is discrete and labels are available.

**Open 1.** One step of gradient descent. Data: (x, y) = (1, 2) and (2, 4). Start at w₀ = 0, w₁ = 1 with t = 0.5 and cost J = 1/(2N) Σ (f − y)². Compute the new parameters.

- Answer

  Predictions: f(1) = 1 and f(2) = 2, so the errors (f − y) are −1 and −2. ∂J/∂w₀ = (−1 − 2)/2 = −1.5. ∂J/∂w₁ = (−1·1 + (−2)·2)/2 = −2.5. w₀ = 0 − 0.5·(−1.5) = 0.75 and w₁ = 1 − 0.5·(−2.5) = 2.25. Both parameters move up, towards the true line y = 2x.

**Open 2.** Why do we need a separate test set if we already use a validation set to choose the model?

- Answer

  The model was chosen *because* it scored best on the validation set, so its validation score is optimistic: part of that score is luck on that particular split. The test set played no part in the choice, so it gives an unbiased estimate of how the chosen model will do on new data.

## T3. Lazy learning: k-NN, IBL and case-based reasoning

Lazy learners store the training data and do all the work when a query arrives. They predict from the most similar stored examples. Every method here relies on one assumption: **similar problems have similar solutions**.

### Lazy versus eager

|  | Eager | Lazy |
| --- | --- | --- |
| Training | Builds a compact model (ID3, ANN, RBF networks) | Stores and organises the examples |
| Prediction | Applies the model (fast) | Searches, compares and infers (slow) |
| Approximation (guess at target fnc) | One **global** approximation, committed before any query | Many **local** approximations, one per query |

Both solve the same learning task. They differ in **when** generalisation happens, not in whether learning happens. Lazy learning has four advantages: it approximates the target locally, adapts easily to changes (just add examples), suits complex or incomplete domains, and one stored dataset can serve several problems. Its costs are large storage and slow queries.

### Nearest neighbour and Voronoi diagrams

1-NN gives the query the output of its closest stored example: x\_nn = argmin d(x, x\_q), h(x\_q) = f(x\_nn). The NN relation is **not symmetric**: A can be B's nearest neighbour while B is not A's.

A **Voronoi diagram** splits the space into one convex cell per training point. Every location in a cell is closer to that point than to any other, so the cells *are* 1-NN's decision regions. The cell edges lie on the perpendicular bisectors between neighbouring points. Cells are small where data is dense. **Changing the metric changes the diagram.** Euclidean distance gives straight edges at any angle. Manhattan distance gives edges that are horizontal, vertical or at 45°.

&#91;image: 1-NN Voronoi cell and 5-NN vote\]

*T3 slide 19. Left: the cell of e1 is the region where e1 is the nearest neighbour. Right: 5-NN classifies q1 as negative by majority vote.*

&#91;image: Voronoi diagrams under Euclidean and Manhattan distance\]

*T3 slide 21. The same 20 points under Euclidean (left) and Manhattan (right) distance give different cells, so 1-NN gives different decision regions.*

### Instance-based learning (Aha, Kibler and Albert, 1991)

IBL is nearest neighbour plus three things: attributes **normalised** to \[0, 1\], a policy for **missing values**, and **incremental** processing (one instance at a time; starts empty). An instance-based learner is defined by four choices: the distance measure, the number of neighbours, an optional weighting function, and how to combine the neighbours.

- **IB1:** classify each new instance with the instances stored so far, record whether the prediction was right, then store it. It keeps *everything*.
- **IB2:** stores only **misclassified** instances. This cuts storage, because points far from the class boundary are already classified correctly. It is noise-sensitive, though: noisy points are exactly the ones that get misclassified, so they get stored.
- **IB3:** IB2 plus **"wait and see"**. It keeps a classification record per stored instance and only uses instances whose accuracy is significantly good (it drops the bad ones). This makes it tolerant to noise. By significantly good, it means that its accuracy is significantly (CI) better than just guessing the instance's class by how common it is.

### k-NN

Training just saves the data. To predict, find the k closest examples, then take the **majority vote** (classification) or the **mean** (regression).

- **Small k:** a flexible boundary with low bias and high variance, sensitive to noise. **Large k:** a smooth boundary with high bias and low variance, robust to noise, but it can wash out local structure. With k = N, it always predicts the majority class.
- Use an **odd k** in binary problems to avoid ties. **Choose k by cross-validation**, never on the test set.
- **Distance-weighted k-NN:** each neighbour gets weight wᵢ = 1/d(x\_q, xᵢ)² and the prediction is Σwᵢf(xᵢ) / Σwᵢ. Weighting only the k nearest is a *local* weighted method. Weighting *all* points is a *global* one, which works because far points get almost no weight.
- **Normalise first.** Distances are dominated by large-scale attributes. Use the z-score (x − mean)/σ or min–max (x − min)/(max − min). Compute the statistics on the training data and apply the same transform to the query.
- **Problems:** the choice of k; imbalanced classes (the majority class dominates the neighbourhoods); irrelevant features (they add noise to every distance, so remove them with feature selection or PCA); a single metric for all attributes; slow queries; and large memory.
- **Curse of dimensionality:** a region covering half of each axis covers 0.5^d of the volume (50% in 1D, 25% in 2D, about 3% in 5D). In high dimensions data is sparse and the "nearest" neighbours are not near, so generalisation is poor. k-NN suits about 20 or fewer attributes with plenty of data.
- **Feature policy:** scale, encode categoricals with a meaningful distance, select features, and validate everything (including preprocessing) inside cross-validation. Preprocessing defines the neighbourhood, so it is part of the model.

**Worked example (Mondrian).** Seven paintings were standardised and ranked by distance to the query: 3 (Yes), 1 (No), 4 (Yes), 5 (No), 7 (No), 2 (No), 6 (Yes). Then 1-NN → Yes, 3-NN → Yes (2 vs 1), 5-NN → No (3 vs 2) and 7-NN → No (4 vs 3). The answer flips as k grows.

### Case-based reasoning (Aamodt and Plaza, 1994)

CBR is IBL with rich, structured cases. It solves a new problem by **adapting** the solution of a similar past problem, which is "reasoning by remembering". A **case** = problem description + solution (+ outcome). A case is a concrete episode, *not a rule*. A new problem is a case without its solution part. Cases can be stored as flat feature–value lists (simple), objects (for structured data), graphs, plans or logic formulas.

**Assumptions:** similar problems have similar solutions; the world is regular (what worked yesterday works today); and situations repeat.

**The 4R cycle:**

1. **Retrieve** the most similar case(s) using a similarity measure. Similarity is the central concept. It stands in for *reusability*: how easily the old solution can be adapted.
2. **Reuse** the solution: copy it, vote or average over several cases, or adapt it.
3. **Revise:** test the proposed solution (by simulation or in the real world) and repair it if it fails.
4. **Retain:** store the confirmed new case. This is the learning step. You can also learn similarity weights or indexing, or *forget* cases (carefully, because old is not the same as useless).

&#91;image: CBR cycle\]

*T3 slide 61. The 4R cycle of Aamodt and Plaza around the case base and its four knowledge containers.*

The case base holds four **knowledge containers**: vocabulary, case, similarity and adaptation knowledge.

**Global similarity** is a weighted average of local (per-feature) similarities: sim(q, c) = Σ wᵢ·simᵢ(qᵢ, cᵢ) / Σ wᵢ. In the car example (weights 6, 1, 1, 6, 6, total 20), case 1 scores 0.86 and case 2 scores 0.585. Case 2 loses because it mismatches a heavily weighted feature.

**Adaptation:** *null* (copy the solution; used by CBR-Lite), *manual*, or *automatic*. Automatic adaptation can be *substitution* (swap parts: chicken for beef, brake light for headlight), *transformation* (change the structure: add a skinning step, add check-in for flights) or *generative* (replay how the old solution was derived; the hardest).

**Large case bases** need indexing (kd-trees, retrieval nets). The **ACBR** variant adds a *Review* step (update each case's goodness, then forget bad cases). CBR is good for classification and diagnosis and harder for synthesis (design, planning). Its pros: fast solutions, no need for a full domain model, easy knowledge acquisition, and it improves over time. Its cons: old cases may be bad, the case base can be biased, the best case may not be retrieved, and it still needs similarity and adaptation knowledge.

### Practice: T3

**MCQ 1.** Which IBL algorithm stores only the instances it misclassifies, without any noise filtering? (a) IB1 (b) IB2 (c) IB3 (d) CNN

- Answer

  (b) IB2. IB3 adds the "wait and see" record to filter noisy instances. IB1 stores everything.

**MCQ 2.** Increasing k in k-NN generally: (a) increases variance (b) makes the boundary more irregular (c) increases bias and reduces sensitivity to noise (d) speeds up training

- Answer

  (c). Training time does not change, because k-NN has no training phase beyond storing the data.

**MCQ 3.** In the CBR cycle, the phase in which the system learns is: (a) Retrieve (b) Reuse (c) Revise (d) Retain

- Answer

  (d) Retain: the new solved case is added to the case base.

**MCQ 4.** Switching from Euclidean to Manhattan distance in 1-NN: (a) never changes predictions (b) changes the shape of the Voronoi cells and so possibly the predictions (c) only matters for regression (d) removes the need for normalisation

- Answer

  (b).

**Open 1.** Training points: A = (0, 0) class +, B = (2, 0) class −, C = (0, 3) class −, D = (1, 1) class +, E = (3, 3) class −. Query q = (1, 2). Classify q with 1-NN and 3-NN using the Manhattan distance.

- Answer

  d(q, A) = 1 + 2 = 3. d(q, B) = 1 + 2 = 3. d(q, C) = 1 + 1 = 2. d(q, D) = 0 + 1 = 1. d(q, E) = 2 + 1 = 3. 1-NN: D, so the answer is **+**. 3-NN: D (+) and C (−), then a three-way tie at distance 3 for the third slot (A +, B −, E −). This is worth saying in the exam. Break the tie with a stated rule, for example take the first in the data order (A), which gives + by 2 to 1. Distance weighting also removes it: + gets 1/1² + 1/3² = 1.11 and − gets 1/2² + 1/3² = 0.36, so the answer is **+**.

**Open 2.** Explain why k-NN needs normalised attributes and give one example where omitting normalisation changes the result.

- Answer

  Distances add up differences across attributes, so an attribute with a large range (salary, in euros) swamps one with a small range (age, in years). Then the neighbours are effectively chosen by salary alone. Example: with salary in euros, two people aged 20 and 60 with the same salary look identical, while two people of the same age with salaries 30,000 and 30,500 look 500 apart. After min–max scaling, the age difference dominates as it should.

**Open 3.** Describe the CBR cycle and explain the difference between substitution and transformation adaptation, with an example of each.

- Answer

  Retrieve similar cases → Reuse (adapt) the solution → Revise (test and repair) → Retain (store the new case). Substitution replaces components of the old solution while keeping its structure (CHEF: chicken instead of beef). Transformation changes the structure itself, adding, removing or reordering steps (a skinning step for chicken, or a check-in step when reusing a train plan for a flight).

## T4. Model evaluation, imbalance and overfitting

Evaluate on data the model never trained on. Pick the metric that matches the class balance and the cost of each error. Diagnose bias or variance before deciding whether to add data or change the model.

**Evaluation vs selection.** *Evaluation* estimates how good a model is: metrics say *what* you measure, techniques say *how*. *Selection* uses evaluation to choose among candidate models or hyperparameters, with probabilistic measures (AIC, BIC) or resampling (CV, bootstrap).

### Metrics from the confusion matrix

|  | Actual + | Actual − |
| --- | --- | --- |
| Predicted + | TP | FP (type I error, false alarm) |
| Predicted − | FN (type II error, miss) | TN |

```latex
Acc=\frac{TP+TN}{N}\quad Prec=\frac{TP}{TP+FP}\quad Rec=TPR=Sens=\frac{TP}{TP+FN}\quad Spec=\frac{TN}{TN+FP}\quad FPR=\frac{FP}{FP+TN}=1-Spec\quad F_1=\frac{2PR}{P+R}
```

- **Precision** (also called PPV): of everything I flagged positive, how much really is? **Recall** (sensitivity, TPR): of all real positives, how many did I find? **Specificity**: of all real negatives, how many did I correctly leave out?
- **Accuracy misleads** in three cases: class skew (with 97% negatives, "always negative" scores 97%), different error costs (a missed cancer costs far more than an extra test), and when you only care about the most confident predictions.
- **F1** is the harmonic mean of precision and recall. It is high only if both are high. The Fβ version weights recall more when β > 1. **Precision@N** = the precision among the top-N ranked results (used in retrieval).
- **Macro average** calculates the F1 metric independent for each class and then takes the unweighted average. **Micro average** adds up the Tp, FP and FN across all classes, then calculates F1 (gives more influence to classes with more instances).
- Always check the matrix orientation: the slides use both predicted-in-rows and true-in-rows.

**Curves.** Sweeping the decision threshold over a confidence score gives one confusion matrix per threshold.

- **ROC curve:** TPR (y) against FPR (x). The ideal point is the top-left corner. The diagonal is random guessing. **AUC** = area under the curve (1 is perfect, 0.5 is random). ROC curves are **insensitive to class distribution**, because TPR and FPR are each computed within one class. They also help pick a threshold when errors have different costs. Two curves can cross, meaning each model wins in a different region.
- **PR curve:** precision against recall. It is better when **negatives vastly outnumber positives**: a few hundred false positives barely move the FPR when there are millions of negatives, but they wreck precision. The baseline precision equals the fraction of positives.

&#91;image: ROC curves\]

*T4 slide 18. The ideal point is the top-left corner and the diagonal is random guessing. The curves of Alg 1 and Alg 2 cross, so the better model depends on the costs of FP and FN.*

### Techniques

**Golden rule: never test on the training data.** The training score is optimistic.

- **Holdout:** train/test, typically 70/30. **Three-way split:** train / validation / test, for example 60/20/20. Train candidates on train, select on validation, and report once on test.
- Use realistic, **unbiased** test data, a representative sample. Asking only people with glasses how they will vote is a biased sample. **Time-ordered data:** test must come *after* train (never predict April with July). Watch for seasonality.
- **k-fold CV:** split into L folds. Train on L−1, test on the remaining one, rotate, and add up the results. Each example is tested exactly once. 5 or 10 folds are typical, and large datasets can use fewer. **LOOCV** (L = N) has low bias but high variance and cost, so it is for tiny datasets. Example: correct counts per fold of 11, 17, 16, 13 and 16 out of 20 → 73/100 = 73%.
- **Variants:** *stratified* (keeps class proportions per fold), *grouped* (all records of one patient in the same fold), *blocked/rolling* (time order), *repeated* (several random partitions).
- **Pitfalls:** *leakage*. Scaling, imputation, feature selection and SMOTE must be fitted **inside each training fold**, never on the whole dataset first. *Repeated peeking* at CV scores while selecting makes the score optimistic. Other pitfalls are dependent samples split across folds and folds with too few positives.
- **Bootstrap: **resampling technique to estimate the uncertainty of a model by repeatedly sampling from the original dataset with replacement.

### Imbalanced data

The **trivial classifier** "nobody has cancer" is 99% accurate and useless. Even a good detector with 1% FPR and 100% recall, at 1% prevalence, has precision of only about 50% (10 true positives against about 10 false positives out of 1,000 people).

There are three families of fixes: sampling, cost-sensitive methods and kernel/active-learning methods. The course covers **sampling**. Balance the **training** data only, and evaluate on an **untouched imbalanced test set**.

- **Random undersampling** of the majority class can lose important information.
- **Random oversampling** of the minority class duplicates points, which risks overfitting.
- **SMOTE** creates synthetic minority points by interpolating between a minority point and one of its minority-class neighbours.
- **Reweighting:** w\_c = n / n\_c. With 990 vs 10 examples, the weights are about 1.01 and 100.

### Overfitting, underfitting and the bias–variance trade-off

|  | Train error | Test error | Cause | Fix |
| --- | --- | --- | --- | --- |
| **Underfitting** (high bias) | High | High | Model too simple or too few features (spam from the word "free" alone) | More capacity, better features, less regularisation |
| **Overfitting** (high variance) | Low | High | Model too complex, too little or too uniform data; it fits noise | More data, fewer features, regularisation, pruning, simpler model |

As model capacity grows, bias falls and variance rises, so the generalisation error is **U-shaped**. The best capacity sits at the bottom of the U.

&#91;image: Bias-variance trade-off\]

*T4 slide 58. Bias falls and variance rises with capacity. The generalisation error is lowest at the optimal capacity.*

**Regularisation:** f\* = argmin \[ (1/n) Σ L(f(xᵢ), yᵢ) + λΩ(f) \]. This is fit to the data plus a complexity penalty (Occam's razor). λ = 0 gives a wiggly overfit. A huge λ gives an almost flat line that underfits.

**Learning curves** plot J\_train and J\_cv against the number of training examples m.

- **High bias:** both errors are high and close together, so more data will not help. Change the model or the features.
- **High variance:** J\_train is low, J\_cv is high, and the gap is large. More data, regularisation or a simpler model helps.
- If J\_cv is still dropping at the largest m, more data should still help.

**Rockfall case study (LIDAR point clouds).** The data is extremely imbalanced (5,939 non-rockfall clusters vs 65 rockfalls). The pipeline chooses a resampler, then tunes the models, then selects features. Balanced accuracy at Degotalls went 0.78 (baseline) → 0.85 (resampling) → 0.89 (tuning) → 0.91 (feature selection). Each step adds value, and plain accuracy would have hidden the baseline's failure.

### Statistical tests

- **Sign test:** count on how many datasets each classifier wins. Under H0 (equally good) each should win about half, so a binomial test gives the p-value.

* **Wilcoxon signed-ranks test:** take the score difference on each dataset, rank the absolute differences from smallest to largest, and sum the ranks of the datasets each classifier won. A big gap between the two sums gives a small p-value. Unlike the sign test, it accounts for how large the wins are.

- **Friedman test:** for more than 2 classifiers. Rank the classifiers on each dataset, average each one's ranks, and test whether the averages differ more than chance. Rejecting H0 only says that not all classifiers are equal, not which ones differ, so a post-hoc test follows:

* **Nemenyi test:** compares every pair of classifiers. Two differ if their average ranks differ by at least the critical difference (CD).
* **Bonferroni correction:** run pairwise tests, but divide the significance level by the number of comparisons m (α/m), so the chance of any false positive stays at α. Bonferroni–Dunn applies it to comparisons against one control classifier.
* **Holm correction:** a stepwise, less strict version of Bonferroni. Sort the p-values from smallest to largest and compare the i-th one with α/(m − i + 1), stopping at the first that is not significant.

### Practice: T4

**MCQ 1.** A test set has 990 negatives and 10 positives. Which metric is *least* informative for comparing detectors? (a) Recall (b) Precision (c) Accuracy (d) Area under the PR curve

- Answer

  (c). The trivial "always negative" classifier already scores 99%.

**MCQ 2.** Training error 2% and validation error 25%, with the gap shrinking slowly as data is added. The best next step is: (a) add more features (b) collect more data or regularise (c) reduce λ to 0 (d) use a more complex model

- Answer

  (b). This is high variance.

**MCQ 3.** Which is a data leakage error? (a) Stratifying the folds (b) Standardising the full dataset before running 10-fold CV (c) Using the validation set to choose k (d) Reporting test accuracy once

- Answer

  (b). The mean and σ then include information from the validation folds.

**MCQ 4.** ROC curves, compared with PR curves: (a) change when the class ratio of the test set changes (b) do not depend on the class ratio (c) plot precision on the y axis (d) cannot be summarised by an area

- Answer

  (b).

**Open 1.** A classifier gives TP = 40, FN = 10, FP = 20, TN = 930. Compute accuracy, precision, recall, specificity and F1 (fractions are fine).

- Answer

  N = 1000. Acc = 970/1000 = 0.97. Prec = 40/60 = 2/3 ≈ 0.67. Rec = 40/50 = 0.8. Spec = 930/950 ≈ 0.98. F1 = 2·(2/3)·(0.8)/(2/3 + 0.8) = (16/15)/(22/15) = 16/22 ≈ 0.73. Accuracy looks excellent, but one in three alarms is false.

**Open 2.** Explain why oversampling must be applied only to the training folds in cross-validation.

- Answer

  If you oversample (or run SMOTE) before splitting, copies of the same minority point, or synthetic points built from it, land in both the training and the validation folds. The model is then tested on near-duplicates of training points, which inflates the score. Also, the real deployment data is imbalanced, so the test fold must keep the true class ratio to give a realistic estimate.

**Open 3.** Sketch the bias–variance trade-off and mark the underfitting and overfitting zones. How does the regularisation strength λ move a model along this curve?

- Answer

  With complexity on the x axis, bias decreases and variance increases, and their sum (the test error) is U-shaped. Left of the minimum is underfitting, right of it is overfitting. Increasing λ reduces the effective complexity, so it moves the model to the left. Too large a λ underfits, too small a λ overfits, and λ is chosen by validation.

## T5. Support vector machines

An SVM picks the separating hyperplane with the **largest margin**. Only the closest points (the support vectors) define it. Slack variables with a penalty C tolerate errors, and kernels make the boundary non-linear without ever computing the mapping.

### Why maximise the margin

Many hyperplanes separate linearly separable data. A perceptron finds *one* of them. An SVM finds the one farthest from the hardest points, so no prediction is very uncertain. The slide scenarios teach the rules in order: first classify the training points correctly, then maximise the margin. With an outlier, use a soft margin. With concentric classes, map to a higher dimension.

**Statistical learning theory** justifies this. A fat margin leaves the separator little freedom to move, so the model is less complex. With probability 1 − η, test error ≤ training error + √\[(h(log(2N/h) + 1) − log(η/4)) / N\]. Here **h is the VC dimension** (h = m + 1 for a linear classifier in m dimensions) and N is the training size. The bound grows with h and shrinks with N. Empirical risk falls and the confidence term rises with complexity, so the guaranteed risk is U-shaped (the bias–variance picture again). The idea is that a more complex model lowers training error but raises the extra term, and more data shrinks the extra term. For SVMs, maximising the margin keeps h low, so a low training error also comes with a good guarantee on test error. 1-NN has infinite VC dimension.

### Linear SVM (hard margin)

Labels are y ∈ {+1, −1}. The classifier is f(x) = sign(wᵀx + b). The distance from a point to the hyperplane is r = y(wᵀx + b)/‖w‖. The **functional** margin y(wᵀx + b) can be inflated just by scaling w, so we fix the scale: |wᵀx + b| = 1 for the closest points. The two margin planes are then wᵀx + b = ±1, and the **margin is ρ = 2/‖w‖**. Maximising the margin means minimising ‖w‖:

&#91;image: Margin and support vectors\]

*T5 slide 27. The circled points on the dashed margin lines are the support vectors. ρ is the margin width and r is a point's distance to the hyperplane.*

```latex
\min_{w,b}\ \tfrac12 w^\top w\quad\text{s.t.}\quad y_i(w^\top x_i+b)\ge 1\ \ \forall i
```

This is a quadratic objective with linear constraints: a convex QP with a unique optimum. Using Lagrange multipliers (αᵢ) and the KKT conditions gives the **dual **(mathematically equivalent ways of formulating the optimization problem):

```latex
\max_\alpha\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_j y_iy_j\,x_i^\top x_j\quad\text{s.t.}\ \sum_i\alpha_iy_i=0,\ \alpha_i\ge0
```

The solution is w = Σ αᵢyᵢxᵢ and f(x) = Σ αᵢyᵢ xᵢᵀx + b. Points with **αᵢ > 0 are the support vectors**. All others have αᵢ = 0 and could be deleted without changing the boundary. The data appear **only through inner products**, both in training and in prediction. That is the door to kernels.

**The dual in plain terms.** It is the primal problem rewritten with one weight αᵢ per training point instead of w and b. Its maximum equals the primal's minimum ½‖w‖², so solving it gives the widest margin. Why: for any α the dual value is a lower bound on ½‖w‖² (weak duality), and for SVMs the two meet at the optimum (strong duality). Pushing the bound up therefore finds the smallest ‖w‖.

- i and j both run over the training points. The double sum covers every pair and is just ½‖w‖² written out with w = Σαᵢyᵢxᵢ. In each pair term, αᵢαⱼ is how much both points count, yᵢyⱼ is +1 for the same class and −1 otherwise, and xᵢᵀxⱼ is how similar the two points are.
- Σαᵢyᵢ = 0: the total α on the + points equals the total α on the − points.
- b is not in the dual. Get it from any support vector: b = yₛ − Σαᵢyᵢ xᵢᵀxₛ. This works because support vectors lie exactly on a margin plane: yₛ(wᵀxₛ + b) = 1.
- Prediction never needs w: f(x) = sign(Σαᵢyᵢ xᵢᵀx + b), summed over the support vectors only. Every other point has αᵢ = 0, so a new x only needs its kernel value with each support vector. Swapping xᵢᵀx for K(xᵢ, x) gives a non-linear SVM, even when the mapping has infinite dimensions (RBF).
- 1D example: − at 0 and 1, + at 3 and 4. The support vectors 1 and 3 get α = ½, giving w = 1, b = −2, a separator at x = 2 and margin 2. From the dual: the balance forces α₁ = α₃ = α, the double sum over the pairs (1,1), (3,3), (1,3), (3,1) is α² + 9α² − 3α² − 3α² = 4α², so the objective is 2α − 2α², largest at α = ½.
- Kernel example: − at x = 0, + at x = ±2, so no single threshold works. With φ(x) = (x, x²), K(x, z) = xz + x²z² is computed from the original numbers. Solving the dual with K gives f(x) = sign(x²/2 − 1), which predicts + when |x| > √2: a non-linear rule found without ever building φ or w.
- Workflow: solve the dual → one αᵢ per point (αᵢ > 0 marks the support vectors) → b from a support vector → predict with f(x) = sign(Σαᵢyᵢ K(xᵢ, x) + b).

There are three main motivations behind using the dual:

- Kernels: in the dual, the data only appears as dot products xᵢᵀxⱼ. Replace those with K(xᵢ, xⱼ) and you get a non-linear SVM, even in an infinite feature space.

* Support vectors pop out: the solution gives αᵢ > 0 only for the points that matter, so the model is sparse and cheap to use.
* Size: the number of unknowns is N (one α per point), not the dimension of the feature space, so huge or infinite feature spaces aren't a problem.

### Soft margin

Real data is noisy and not separable. **Slack variables** ξᵢ ≥ 0 relax the constraints to yᵢ(wᵀxᵢ + b) ≥ 1 − ξᵢ, and the objective becomes ½‖w‖² + CΣξᵢ.

- ξ = 0: on or outside the margin. 0 < ξ ≤ 1: inside the margin but on the correct side (a margin violation). ξ > 1: misclassified.
- **C is the regularisation knob.** *Small C*: violations are cheap, so the margin is wide, more errors are allowed and the model is simpler (risk of underfitting). *Large C*: violations are expensive, so the margin is narrow and the model fits the training data hard (risk of overfitting). *C = ∞*: the hard margin.
- The dual is identical except for the box constraint **0 ≤ αᵢ ≤ C**. The slack variables do not appear in the dual. αᵢ = 0: not a support vector. 0 < αᵢ < C: support vector exactly on the margin. αᵢ = C: support vector inside the margin or misclassified.
- Prediction: the score wᵀx + b > 0 gives +1. You can also abstain ("don't know") when the score lies between −t and t.

&#91;image: Soft margin with slack variables\]

*T5 slide 46. Points inside the margin or on the wrong side get slack ξᵢ > 0 and are paid for through C.*

### Non-linear SVM and the kernel trick

Map the inputs with φ into a higher-dimensional **feature space** where the classes become linearly separable. For example, 1-D points with one class in the middle become separable after mapping x → (x, x²). Computing φ explicitly can be very expensive, or even infinite-dimensional. Because the dual only needs inner products, we replace xᵢᵀxⱼ with a **kernel** K(xᵢ, xⱼ) = φ(xᵢ)ᵀφ(xⱼ), computed directly in the input space. This is the **kernel trick**.

**Example:** K(x, y) = (1 + x₁y₁ + x₂y₂)² equals the inner product of the 6-D vectors φ(x) = (1, √2x₁, √2x₂, x₁², x₂², √2x₁x₂). So one cheap 2-D computation replaces a 6-D one.

**Mercer's condition:** a valid kernel must be symmetric and positive (semi-)definite, so the kernel (Gram) matrix is PSD and the QP stays convex. This guarantees that the kernel behaves as a valid inner product of some feature space.

| Kernel | K(xᵢ, xⱼ) | Notes |
| --- | --- | --- |
| Linear | xᵢᵀxⱼ | Original space |
| Polynomial | (τ + γ xᵢᵀxⱼ)^p | Degree p sets the boundary's complexity |
| Gaussian RBF | exp(−γ‖xᵢ − xⱼ‖²) | Infinite-dimensional feature space. Large γ gives very local, wiggly boundaries (overfit); small γ gives smooth ones |
| Sigmoid | tanh(γ xᵢᵀxⱼ + τ) | Behaves like a neural-network unit; not always PSD |

The kernel dual is the same as before with xᵢᵀxⱼ replaced by K(xᵢ, xⱼ), and f(x) = Σ αᵢyᵢK(xᵢ, x) + b. The design choices are the kernel, its parameters and C, all chosen by cross-validation.

**Worked example (slides).** The 1-D points 1, 2, 4, 5, 6 have labels +, +, −, −, +. With K = (xy + 1)² and C = 100, the solver gives α = (0, 2.5, 0, 7.333, 4.833), so the support vectors are 2, 5 and 6. Check: Σαy = 2.5 − 7.333 + 4.833 = 0. The result is f(z) = 0.667z² − 5.333z + 9, where b = 9 comes from f(2) = 1. f is negative for 2.4 < z < 5.6 (class −). The boundary is a hyperplane in feature space but two points on the original line.

### Practice: T5

**MCQ 1.** In a trained soft-margin SVM, a training point with αᵢ = 0: (a) is misclassified (b) lies exactly on the margin (c) does not affect the decision boundary (d) has ξᵢ > 1

- Answer

  (c). Only points with α > 0 (the support vectors) enter w.

**MCQ 2.** Increasing C in a soft-margin SVM: (a) widens the margin (b) narrows the margin and penalises training errors more (c) has no effect on separable data (d) changes the kernel

- Answer

  (b).

**MCQ 3.** The kernel trick is possible because: (a) the data is always linearly separable in input space (b) the dual problem and the decision function depend on the data only through inner products (c) the SVM has no parameters (d) φ is always finite-dimensional

- Answer

  (b).

**MCQ 4.** The VC dimension of a linear classifier in 10 dimensions is: (a) 10 (b) 11 (c) 20 (d) infinite

- Answer

  (b). It is m + 1.

**Open 1.** An SVM has w = (3, 4) and b = −2. (i) What is the margin width? (ii) Classify x = (1, 1) and give its distance to the hyperplane. (iii) Is x = (0.5, 0.25) inside the margin?

- Answer

  (i) ‖w‖ = 5, so ρ = 2/5 = 0.4. (ii) wᵀx + b = 3 + 4 − 2 = 5 > 0, so the class is **+1**. The distance is 5/5 = 1. (iii) wᵀx + b = 1.5 + 1 − 2 = 0.5. Since 0 < 0.5 < 1, the point lies inside the margin on the + side. If it were a + training point, its slack would be ξ = 1 − 0.5 = 0.5.

**Open 2.** Show that K(x, y) = (xᵀy)² for x, y ∈ ℝ² corresponds to an explicit map φ, and give φ.

- Answer

  (x₁y₁ + x₂y₂)² = x₁²y₁² + 2x₁x₂y₁y₂ + x₂²y₂² = ⟨φ(x), φ(y)⟩ with φ(x) = (x₁², √2x₁x₂, x₂²). The kernel computes a 3-D inner product without building φ.

**Open 3.** Explain the role of C and of γ (RBF) in terms of overfitting and underfitting, and how you would choose them.

- Answer

  C trades margin width against training errors. A large C fits the training set tightly (overfit risk) and a small C gives a wide, tolerant margin (underfit risk). γ sets the width of the RBF: a large γ makes each support vector's influence very local, giving a wiggly boundary that overfits, while a small γ gives a nearly linear boundary that underfits. Choose both with a grid search under cross-validation on the training data, then report on a held-out test set.

## T6. Feature selection

Feature selection keeps a **subset of the original features** chosen by some criterion, to fight the curse of dimensionality. Every method is a combination of a search direction, a search strategy, an evaluation criterion and a selection principle.

### Why and what

In theory more features never hurt, because a perfect learner would ignore the useless ones. In practice more features mean more parameters, sparser data and overfitting. The number of samples needed grows **exponentially** with the dimension. Removing irrelevant and redundant features improves speed, accuracy, interpretability and data cost, and reduces noise.

**Selection vs projection.** *Selection* keeps original variables, which keep their meaning ("age" stays "age"). *Projection* builds new variables as combinations of the old ones: PCA and SOM (unsupervised), LDA and PLS (supervised). Selection can also be unsupervised (correlation or mutual information between inputs) or supervised (correlation or mutual information with the output).

With M features there are **2^M subsets**, so exhaustive search is only feasible for small M. A subset is a binary vector (1 = feature kept).

### The four perspectives

Every feature-selection method is described by four independent choices about how it searches the 2^M possible subsets. You pick one option for each:

- **Direction**: where the search starts and which way it moves.
- **Strategy**: how much of the search space it visits.
- **Criterion**: the score used to compare two subsets.
- **Principle**: whether that score comes from the final learner itself.

A separate **stopping criterion** says when to end: a target number of features m, no further improvement, or a time budget. The usual pairings are SFG, SBG and bidirectional with a heuristic (or exhaustive) strategy, and random generation with a non-deterministic one.

**1. Direction**

- **SFG** (sequential forward generation): start with no features. At each step, try adding each remaining feature, score every result, and keep the addition that scores best.
- **SBG** (sequential backward generation): start with all features. At each step, try removing each one and drop the feature whose removal hurts the score least. It is not SFG in reverse: it can end at a different subset, for example keeping two features that only help together, which SFG may never pick.
- **Bidirectional:** run SFG and SBG at the same time, one step each. SFG may not add a feature that SBG has removed, and SBG may not remove one that SFG has added, so the growing and shrinking subsets end at the same subset.
- **Random generation:** jump to random subsets (or make random changes to the current one) and keep the best seen so far.

**2. Strategy**

- **Exhaustive:** score every one of the 2^M subsets, in any order (forward and backward then give the same result). Cost O(2^M), but it is the *only* strategy that guarantees the optimum.
- **Heuristic:** follow one greedy path: commit to the best move at each step and never undo it. At most M steps and about M²/2 subsets scored. Fast, but it can miss the best subset.
- **Non-deterministic** (random, for example genetic algorithms or simulated annealing): the best-so-far subset keeps improving with time, but you never know whether it is optimal. It goes with random generation.

**3. Criteria** (how a subset is scored)

A subset is good if knowing its feature values tells you a lot about the class.

- **Information:** entropy H = −Σ pᵢ log₂ pᵢ and information gain IG(A) = H(D) − Σ (|Dⱼ|/|D|)·H(Dⱼ). Also mutual information. *Intuition:* entropy is how hard it is to guess the class (0 if all examples share one class, 1 for a 50/50 split), and IG is how much easier that guess gets once you know A.
- **Distance:** class separability, measured with Euclidean, Manhattan, Chebyshev, Minkowski, Canberra and so on. *Intuition:* using only the subset's features, examples of different classes should lie far apart, for example a large distance between the mean of the + class and the mean of the − class.
- **Dependence:** correlation with the class, such as Pearson ρ ∈ \[−1, 1\] (linear association only). *Intuition:* a good feature rises and falls together with the class label.
- **Consistency:** find the smallest subset with P(C | subset) = P(C | all features). An *inconsistency* is two examples with the same feature values but different classes. *Intuition:* a good subset never shows two identical-looking examples with different classes. We want the subset to separate between classes as well as all the features do.
- **Accuracy:** the score of a classifier trained on the subset. *Intuition:* just train the classifier on those features and see how well it does; wrappers use this, while filters use the four cheaper criteria above.

**4. Principle (where the score comes from)**

|  | Filter | Wrapper | Embedded |
| --- | --- | --- | --- |
| How it works | Scores features with a cheap measure (information, distance, dependence, consistency) *before* and independently of learning | Uses the target learner's accuracy (via CV) to score each subset | Selection happens *during* training (LASSO, decision-tree splits, RF importance) |
| Pros | Fast, scales to big data, model-independent (reusable with any learner) | Model-aware: finds the best subset *for this model*, exploits the learner's bias | Uses all data without a separate validation split; no retraining per subset |
| Cons | Ignores the model, so the subset may be suboptimal for it; relevance is hard to define | Slow (many models), overfitting risk, chosen features may not be the most explanatory | Tied to one learner |

**Example: the four choices together.** Features A, B and C, with a decision tree as the learner. A greedy forward wrapper first scores {A}, {B} and {C} by the tree's CV accuracy and keeps the best, say {A}. It then scores {A, B} and {A, C} and keeps {A, C}. Adding B no longer improves accuracy, so it stops with {A, C}. The choices were: direction forward, strategy heuristic, criterion accuracy, principle wrapper. It scored 5 subsets. An exhaustive search would score all 7, and would also find {B, C} if that pair were the best.

### Output, evaluation and drawbacks

- **Ranking** methods return features ordered by relevance; you need to know m to cut the list. **Minimum-subset** methods return the smallest good subset, unordered.
- FS is evaluated on inferability (accuracy), interpretability, data reduction (number of features) and speed.
- **Drawbacks:** results depend on the training-set size; some targets really need many features; backward search is slow; and the result may still be large.

### Representative algorithms

- **FOCUS:** Exhaustive search with SFG, keeping the feature subset with the fewest features that satisfies the consistency criterion. A subset is consistent if instances with identical values for the selected features always have the same class label.
- **MIFS:** Heuristic search with SFG. At each iteration, we greedily add the feature that maximizes a score based on mutual information. A feature is rewarded for providing information about the class (reducing uncertainty) and penalized if it provides redundant information already captured by previously selected features. I(C; f) − β·Σ\_{s∈S} I(f; s).
- **Las Vegas Filter:** Random, non-deterministic search of feature subsets, where we evaluate each subset using the consistency criterion. The objective is to find a small subset that satisfies consistency.
- **Las Vegas Wrapper:** Random, non-deterministic search of feature subsets, but now we use a wrapper approach. For each candidate subset, we train a model using only those features and evaluate its performance (e.g., classification accuracy). We select the subset that achieves the best performance.
- **Relief:** It does not directly select features, but assigns weights to them using a distance-based evaluation criterion. For each instance in the training data, we find its nearest hit (nearest neighbour with the same class) and nearest miss (nearest neighbour with a different class). For each feature, we increase its weight if the hit has a similar value and the miss has a different value. Finally, we can select features by applying a threshold to their weights or ranking them and choosing the best ones. wⱼ ← wⱼ − diff(j, I, H)²/m + diff(j, I, J)²/m.

### Practice: T6

**MCQ 1.** Which approach evaluates feature subsets by training the final classifier on each one? (a) Filter (b) Wrapper (c) Embedded (d) Projection

- Answer

  (b).

**MCQ 2.** The only search strategy guaranteed to find the optimal subset is: (a) heuristic forward (b) random (c) exhaustive (d) bidirectional

- Answer

  (c).

**MCQ 3.** In Relief, a feature's weight increases when: (a) it differs a lot between an instance and its nearest hit (b) it differs a lot between an instance and its nearest miss (c) it is highly correlated with another feature (d) it has many missing values

- Answer

  (b).

**MCQ 4.** PCA is an example of: (a) supervised selection (b) unsupervised projection (c) a wrapper (d) a consistency measure

- Answer

  (b).

**Open 1.** A dataset has 8 examples, 4 positive and 4 negative. Attribute A has three values: a₁ → (2+, 2−), a₂ → (2+, 0−), a₃ → (0+, 2−). Attribute B has two values: b₁ → (2+, 2−), b₂ → (2+, 2−). Compute IG(A) and IG(B). Which one would a filter keep?

- Answer

  H(D) = −½ log₂ ½ − ½ log₂ ½ = 1. A: H(a₁) = 1, H(a₂) = 0, H(a₃) = 0. Weighted entropy = (4/8)·1 + (2/8)·0 + (2/8)·0 = 0.5, so **IG(A) = 0.5**. B: both branches have entropy 1. Weighted entropy = 1, so **IG(B) = 0**. Keep A. B tells you nothing about the class.

**Open 2.** Compare filters and wrappers. When would you prefer each?

- Answer

  Filters score features with a cheap, model-independent statistic. They are fast, scale to thousands of features and their result can be reused with any learner, but they may miss interactions and the subset may not suit the final model. Wrappers score subsets with the actual learner's CV accuracy. They are model-aware and usually more accurate for that model, but they cost many trainings and can overfit the selection. Use filters for very high dimensions or as a first pass, and wrappers when the feature count is moderate and you care about one specific learner.

**Open 3.** Why does MIFS subtract a redundancy term? What happens if β = 0?

- Answer

  Two features that are each highly informative about the class may carry the *same* information (for example, height in cm and height in inches). The term βΣI(f; s) penalises a candidate that shares information with features already chosen. With β = 0, MIFS becomes a plain ranking by I(C; f) and may pick many redundant copies.

## T7–T8. Clustering: hierarchical, K-Means, Fuzzy C-Means and EM

Clustering groups unlabelled data so that points within a group are similar and points in different groups are not. **Clustering is subjective**: the same data can sensibly have 2, 4 or 6 clusters, so the features, the scaling and the distance define the answer. The course contrasts four approaches. HAC builds a tree. K-Means gives hard assignments. FCM gives soft fuzzy memberships. EM gives soft probabilistic ones.

### Unsupervised learning in general

Unsupervised learning has two goals: *summarisation* (describe the data compactly) and *understanding* (discover concepts). It is hard because there is no ground truth and few validation criteria. The course has three families: **clustering** (hierarchical, centroid, distribution, density, subspace), **factor analysis** (PCA, ICA, NMF, SVD) and **visualisation** (SOM, MDS).

**Data preparation** comes before clustering: choose features that express the intended similarity, handle missing values and outliers, scale features, apply the same transform to new points, and document the choices.

### Distances

A **metric** satisfies four properties: symmetry d(A, B) = d(B, A); d(A, A) = 0; d(A, B) = 0 only if A = B; and the **triangle inequality** d(A, B) ≤ d(A, C) + d(C, B).

**Minkowski:** d = (Σ|xᵢ − yᵢ|^r)^(1/r). r = 1 is Manhattan, r = 2 is Euclidean, r → ∞ is "sup" (the max difference). For differences of (4, 3): Euclidean = 5, Manhattan = 7, sup = 4.

**Cosine** compares directions. **Pearson** compares mean-centred profiles. The dissimilarities 1 − cos and 1 − corr are **not metrics**, because they can break the triangle inequality. Use Jaccard for binary sets where shared absences don't count.

**Clustering:** group objects so that within-cluster similarity is high and between-cluster similarity low.

**Types of clusterings:**

- **Hierarchical: **Clusters are organized in a nested tree structure. Smaller clusters are progressively merged into larger ones (or vice versa). **Partitional: **Divides the dataset into separate clusters without a hierarchical structure.
- **Exclusive: **Each object belongs to exactly one cluster. **Overlapping: **An object can belong to multiple clusters simultaneously. **Fuzzy: **Objects have a membership degree (between 0 and 1) for each cluster, rather than a strict assignment.
- **Complete: **Every object is assigned to a cluster.  **Partial: **Some objects are deliberately left unassigned, usually because they are considered noise or outliers.

**Types of clusters:**

- **Well separated: **A cluster is a group of objects where every object is closer to objects within its cluster than to objects outside it.
- **Prototype / center-based: **Objects belong to the cluster whose representative center they are closest to. The center is a centroid (mean, for numerical data) or a medoid (actual representative object). Typically produces globular clusters.
- **Graph / contiguity-based: **Objects form a cluster if they are connected through neighboring objects in a graph. A cluster is a connected component. Noise points can sometimes bridge otherwise separate clusters.
- **Density-based: **A cluster is a dense region of objects separated from other dense regions by areas of low density. Can identify irregularly shaped clusters and handle noise.
- **Conceptual: **Objects belong together because they share a particular property or concept, even if they are not necessarily close in terms of distance.

### Hierarchical agglomerative clustering (HAC)

Start with every point as its own cluster. Repeatedly **merge the two most similar clusters** and update the proximity matrix, until one cluster is left. The result is a **dendrogram**: leaves are points, and the height of a merge is the linkage distance. Cut it horizontally to get a partition. Big gaps between merge heights suggest good cuts; the height at which two clusters merge in the dendogram represents the distance between them at the moment. Rotating branches does not change the tree. *Divisive* (top-down) clustering splits instead of merging.

Once a cluster holds several points, HAC needs a rule (linkage) for the distance between two *clusters*, so it can fill the proximity matrix and pick the closest pair to merge.

| Linkage | Cluster distance = | Behaviour |
| --- | --- | --- |
| **Single** | the *closest* pair (min distance, max similarity) | **Chaining**: long, straggly clusters |
| **Complete** | the *farthest* pair (max distance, min similarity) | Compact, spherical clusters |
| **Group average** | the mean over all pairs | A compromise between single and complete |
| **Centroid** | the distance between centroids | Merges the clusters whose centroids are closest |

After merging i and j, single link updates d(i∪j, k) = min(d(i, k), d(j, k)) and complete link uses the max. Each update is O(1), so HAC costs **O(n²)** overall (O(n³) if done naively).

**Example (slides).** Distances: ab = 2, ac = 5, ad = 6, bc = 3, bd = 5, cd = 4. **Single:** {a, b} at 2, then c at 3 (min(5, 3)), then d at 4. That is a staircase (chaining). **Complete:** {a, b} at 2, then {c, d} at 4 (because {a, b}–c = max(5, 3) = 5 > 4), then everything at max(5, 6, 3, 5) = 6.

&#91;image: Single-link vs complete-link dendrograms\]

*T7 slide 61. The four-point example: single link merges at 2, 3 and 4 (chaining); complete link merges at 2, 4 and 6.*

### K-Means

1. Choose k and pick k random seeds.
2. **Assign** each point to its nearest centroid.
3. **Update** each centroid to the mean of its points.
4. Repeat until no assignment changes.

K-Means minimises **SSE = Σₗ Σ\_{x∈Cₗ} ‖x − μₗ‖²**. Neither step can increase SSE, so it **always converges, but to a local optimum**. The global optimum is NP-hard. Cost is **O(t·k·n·m)**: linear, much cheaper than HAC.

- **Weaknesses:** you must choose k; it is sensitive to the initial seeds (so do multiple restarts or seed with HAC); outliers pull the mean; it only finds convex, roughly spherical clusters; and the mean must be defined (no categorical data).
- **k-modes **(categorical data)**:** The centre is the mode, the most frequent attribute in the cluster, and the distance the number of attributes that don't match. **k-prototypes **(mixed data)**:** The centre is the mean of the numeric attributes and the mode for the categorical ones, and the distance is the squared Euclidean distance on the numeric part added to γ times the number of mismatches on the categorical part. γ balances how much the categories count.
- **Bisecting K-Means:** start with one cluster. Repeatedly pick a cluster (the largest or most heterogeneous), split it with 2-means several times, and keep the best split. It gives a top-down hierarchy and is less sensitive to initialisation.

### Fuzzy C-Means (FCM)

In fuzzy sets (Zadeh), membership is a degree in \[0, 1\]. In FCM each point k has a membership uᵢₖ in every cluster i, with **Σᵢ uᵢₖ = 1**. FCM minimises J = Σₖ Σᵢ uᵢₖm ‖xₖ − vᵢ‖² by alternating two updates:

```latex
v_i=\frac{\sum_k u_{ik}^m x_k}{\sum_k u_{ik}^m}\qquad u_{ik}=\left(\sum_{j=1}^{c}\left(\frac{\lVert x_k-v_i\rVert}{\lVert x_k-v_j\rVert}\right)^{2/(m-1)}\right)^{-1}
```

Basically, we iteratively update the cluster centers by calculating the weighted mean of all data points, where the weights are their membership degrees raised to the **fuzzifier** parameter m. Then, we recompute the membership of each point to every cluster based on its distance to the cluster centers.&#32;

- The fuzzifier parameter m controls how memberships are distributed:
  - When m → 1, memberships become increasingly crisp (similar to K-means), with each point essentially belonging to one cluster.
  - When m increases, memberships become softer and more evenly distributed across clusters, meaning points can have significant membership in multiple clusters. A large m gives diffuse memberships, all near 1/c.
- Typical settings: stop when the change in the centres ‖Vₜ − Vₜ₋₁‖ < ε (for example 0.01) or after T = 100 iterations.
- **To get a crisp result**, assign each point to the cluster where its membership is largest.
- **Choosing c:** minimise the performance index P(c) = Σ u^m (‖x − v‖² − ‖v − x̄‖²), which is within-cluster spread minus between-cluster spread.
- **Cons:** slow, sensitive to initialisation and noise. Because memberships must sum to 1, an outlier still gets high membership somewhere. FCM grades are **not probabilities**.

### EM and Gaussian mixture models

A **GMM** models the density as p(x) = Σⱼ πⱼ N(x | μⱼ, Σⱼ), with mixing weights πⱼ ≥ 0 that sum to 1.. The covariance type sets the cluster shape: *full* (any ellipse), *diagonal* (axis-aligned ellipses), *tied* (all share one shape) or *spherical* (circles). **EM** (Dempster, Laird and Rubin, 1977) finds maximum-likelihood parameters when some variables are hidden; here the hidden variable is which component generated each point.&#32;

GMM assumes that the data was generated by a mixture of several Gaussian distributions. It uses probabilistic membership, where each point has a probability of belonging to a cluster.

The whole dataset is a mix of K Gaussian blobs, one blob per cluster. Each blob has a centre μ, a shape Σ (circle or ellipse) and a size π (what share of the points it holds). The EM the algorithm finds the best μ, Σ and π for every blob. You can't compute them directly, because you don't know which blob each point came from.

&#91;image: Gaussian mixture model and covariance types\]

*T8. A GMM is a weighted sum of Gaussians. The covariance type (full, diagonal, tied, spherical) fixes each cluster's shape.*

EM alternates two steps:

- **E-step:** compute the responsibilities P(Cⱼ | x) = πⱼ p(x | Cⱼ) / Σₗ πₗ p(x | Cₗ) using Bayes' rule, it basically computes the probability that it came from each blob
- **M-step:** re-estimate π, μ and Σ from the points weighted by those responsibilities.
- Repeat until the log-likelihood stops increasing. EM converges to a local optimum, so it depends on the initialisation.

To initialise, the K is chosen and give each blob a starting guess. You choose K yourself, then give each blob a starting guess: The μ can come from a quick K-means run, Σ is the covariance of the whole dataset and π 1/K for all blobs. EM is usually run several times from different starts, keeping the run with the highest likelihood.

EM is a **soft, probabilistic K-Means**: the E-step corresponds to K-Means' assignment step and the M-step to its update step. Other uses of EM: filling in missing data and semi-supervised learning. In the "purple points" example, red and blue Gaussians are recovered from unlabelled data, with means 2.90 and 6.83 against true values 2.81 and 6.97.

|  | K-Means | FCM | EM (GMM) |
| --- | --- | --- | --- |
| Assignment | Hard | Soft (grades) | Soft (posterior probabilities) |
| Model | Centroids | Centroids + memberships | Weights, means, covariances |
| Cluster shape | Spherical | Spherical | Ellipses (with full covariance) |
| Objective | Minimise SSE | Minimise J\_m | Maximise likelihood |

### Practice: T7–T8

**MCQ 1.** Which linkage is most prone to the chaining effect? (a) Complete (b) Single (c) Group average (d) Ward

- Answer

  (b).

**MCQ 2.** K-Means is guaranteed to: (a) find the global minimum of SSE (b) converge to a local minimum of SSE (c) find the correct k (d) handle non-convex clusters

- Answer

  (b).

**MCQ 3.** Which is *not* a metric in general? (a) Manhattan (b) Euclidean (c) 1 − cosine similarity (d) Chebyshev (sup)

- Answer

  (c). It can violate the triangle inequality.

**MCQ 4.** In FCM, letting the fuzzifier m → 1: (a) makes all memberships equal to 1/c (b) makes the partition crisp (c) makes the algorithm diverge (d) turns it into EM

- Answer

  (b).

**MCQ 5.** The E-step of EM for a GMM computes: (a) new means (b) the responsibilities P(component | x) (c) the number of components (d) the dendrogram

- Answer

  (b).

**Open 1.** Run K-Means by hand on the 1-D points {1, 2, 6, 7, 8} with k = 2 and initial centroids 1 and 2. Give each iteration and the final SSE.

- Answer

  Iteration 1: 1 → c₁. Points 2, 6, 7 and 8 are closer to 2, so they go to c₂. New centroids: μ₁ = 1 and μ₂ = (2 + 6 + 7 + 8)/4 = 5.75. Iteration 2: 2 is at distance 1 from μ₁ and 3.75 from μ₂, so it moves to c₁. Now c₁ = {1, 2} and c₂ = {6, 7, 8}, so μ₁ = 1.5 and μ₂ = 7. Iteration 3: no change, so it has converged. SSE = 0.25 + 0.25 + 1 + 0 + 1 = **2.5**. The bad seeds (both on the left) cost one extra iteration but still reached the obvious solution.

**Open 2.** Points A = 0, B = 1, C = 4, D = 6 on a line. Build the single-link and complete-link dendrograms and give the merge heights.

- Answer

  Distances: AB = 1, AC = 4, AD = 6, BC = 3, BD = 5, CD = 2. Single: AB at 1, CD at 2, then {A, B}–{C, D} = min(4, 6, 3, 5) = **3**. Complete: AB at 1, CD at 2, then max(4, 6, 3, 5) = **6**. The tree shapes are the same but the top merge heights differ.

**Open 3.** FCM with m = 2 and c = 2. A point is at distance 1 from v₁ and distance 2 from v₂. Compute its memberships.

- Answer

  With m = 2 the exponent is 2/(m − 1) = 2. u₁ = 1 / \[(1/1)² + (1/2)²\] = 1/1.25 = **0.8**. u₂ = 1 / \[(2/1)² + (2/2)²\] = 1/5 = **0.2**. They sum to 1.

**Open 4.** Compare K-Means and EM with Gaussian mixtures. When would you prefer EM?

- Answer

  Both alternate an assignment step and a parameter update, and both converge to local optima that depend on initialisation. K-Means assigns each point wholly to the nearest centroid and assumes equal-sized spherical clusters. EM assigns posterior probabilities and models each cluster with its own covariance and weight, so it handles elliptical, overlapping clusters of different sizes and expresses uncertainty for borderline points. Prefer EM when clusters overlap or have different shapes, or when you need membership probabilities. K-Means is cheaper.

## T9. Factor analysis, PCA and ICA

Factor analysis explains many correlated observed variables with a few hidden factors. PCA rotates the axes onto the orthogonal directions of maximum variance (the eigenvectors of the covariance matrix) and keeps the top ones. ICA instead looks for **statistically independent, non-Gaussian** sources, which lets it unmix signals.

### Factor analysis

**Observable** variables are measured directly. **Latent** variables (factors) are inferred from them: "quality of life" is inferred from wealth, health, education and so on. FA models each observed variable as a **linear combination of factors plus error**. It has two uses: to explore patterns and to reduce the number of variables.

The steps are: select variables → build the correlation matrix → extract factors → **rotate** for interpretability → interpret → validate. A good factor makes sense and has a simple structure (no variable loads heavily on several factors).

FA has three problems: there is no statistical criterion to test the solution against, there are infinitely many possible rotations, and it is often used to "save" poorly designed research. **EFA** (exploratory) finds the structure. **CFA** (confirmatory) tests a hypothesised structure.

|  | PCA | FA |
| --- | --- | --- |
| Direction | Components = combinations of the variables | Variables = combinations of the factors (+ error) |
| Explains | **Total variance** | **Covariances/correlations** (shared variance) |
| Purpose | Data reduction | Understanding the underlying constructs |

PCA has no error term and explains all of the variance. It's a descriptive way to compress data. FA explains only the variance the variables share, with a separate error for each variable. It's a model of hidden causes.

### PCA

PCA is an orthogonal linear transformation (a **rotation** of the axes). PC1 is the direction of greatest variance, PC2 is the orthogonal direction with the next greatest variance, and so on. The components are **uncorrelated**.

**Algorithm:**

1. Subtract the mean from each variable. Standardise too if units differ; that is the same as working on the correlation matrix.
2. Compute the covariance matrix C (d × d, symmetric; variances on the diagonal). Covariance > 0 means the two variables increase together, < 0 means one rises as the other falls, and 0 means uncorrelated.
3. Find the eigenvectors and eigenvalues: C·u = λ·u. **Eigenvectors are the PCs, and eigenvalue = the variance along that PC.** A symmetric matrix has orthogonal eigenvectors. Normalise them to length 1.
4. Sort by λ in descending order and keep the top p eigenvectors (the *feature vector*).
5. Project: TransformedData = FeatureVectorᵀ × DataAdjust.
6. (Optional) Reconstruct: DataAdjust ≈ FeatureVector × TransformedData, then add the mean back. This is exact with all components and approximate with fewer.

**How many components?** The proportion of variance explained by PCᵢ is λᵢ/Σλ. Keep enough for 80–95% of the variance, look for the elbow of the **scree plot **(PCs x eigenvalues plot, before the elbow components explain substantial variance and after components contribute little additional variance), or keep components with λ > 1 (the Kaiser rule, on the correlation matrix). In the slides' 2-D example the eigenvalues are 1.284 and 0.049, so PC1 holds about 96% of the variance.

**Eigenvector check:** A = \[\[2, 3\], \[2, 1\]\] and u = (3, 2) give Au = (12, 8) = 4u, so λ = 4.

**Limitation:** PCA only guarantees *uncorrelated* components (second-order statistics). It is linear and sensitive to scale.

The eigenvalues are the columns of the matrix. The covariance matrix is symmetric, so its eigenvectors are orthogonal: only in 2D, if PC1 = (a, b), then PC2 =  ±(−b, a). An eigenvector v and -v are the same PC, as flipping the sign only mirrors the scores on that axis; what matters is the relative signs within one eigenvector.

**Tips:** If cov(x, y) > 0, PC1 should have a positive slope. To verify an eigenvector, check that Cov · v = λ · v.&#32;

### ICA

**The cocktail party problem:** n microphones record different mixtures of n speakers. The goal is to recover each voice. This is **blind source separation**: you know neither the sources nor how they were mixed.

**Model:** x = A·s. Here x are the observed mixtures, A is the unknown **mixing matrix** and s are the independent sources. ICA estimates an unmixing matrix W such that ŝ = Wx ≈ s (WA = I). We want to estimate W so that ŝ are statistically independent and as non-Gaussian as possible.

**Key idea (central limit theorem):** a sum of independent variables is *more Gaussian* than the variables themselves. So the projection wᵀx that is *least* Gaussian corresponds to a single source. **ICA maximises non-Gaussianity.**

Two assumptions:

- The sources are **statistically independent**: p(y₁, y₂) = p(y₁)p(y₂). This is stronger than uncorrelated.
- The sources are **non-Gaussian**. At most one can be Gaussian, because a mix of Gaussians is again Gaussian and the structure is lost. *If two Gaussian sources are independent, then their covariance matrix is the identity matrix, thus rotations of those components con produce other independent components, so the original sources cannot be uniquely identified. Them being non-Gaussian allows us to exploit the CLT.*

Three measures of non-Gaussianity:

- **Kurtosis:** It measures how different a distribution is from a Gaussian distribution; a Gaussian variable has excess kurtosis equal to zero. kurt(y) = E{y⁴} − 3(E{y²})². It is 0 for a Gaussian, > 0 for a supergaussian (peaky, heavy tails) and < 0 for a subgaussian (flat) variable. Simple, but sensitive to outliers. We can maximize the absolute kurtosis. *A gaussian distribution has kurtosis equal to 3, thats why substracting 3 makes its excess kurtosis zero.*
- **Entropy:** the Gaussian has the *maximum* entropy among all continuous probability distributions for a given variance (this is tied with the next point).
- **Negentropy:** It measures the difference between the entropy of a Gaussian variable and that of our variable, assuming equal variance. The more non-Gaussian the distribution, the larger its negentropy. J(y) = H(y\_gauss) − H(y) ≥ 0, and 0 only for a Gaussian. It is robust but hard to compute, so it is approximated with functions like log cosh. We can maximize the negentropy of wᵀx.

**FastICA** is a fixed-point iteration: w ← E{x(wᵀx)³} − 3w, then normalise w. FastICA finds the most non-Gaussian combination of observations, assumes it represents one source, removes its contribution from the subsequent search, and repeats the process to find the remaining sources.

**ICA's ambiguities:** you cannot recover the sources' **scale (or sign)**, nor their **order**. You also need at least as many sensors as sources, as with n observations, you can find at most n independent sources.&#32;

|  | PCA | ICA |
| --- | --- | --- |
| Finds | Directions of maximum **variance** | Directions of maximum **independence** |
| Components | Uncorrelated, Gaussian assumption | Independent, non-Gaussian |
| Statistics | 2nd order (covariance) | Higher order (kurtosis, negentropy) |
| Axes | Orthogonal | Not necessarily orthogonal |
| Order of components | Ranked by variance | Arbitrary |
| Best for | Dimension reduction, compression | Blind source separation, feature extraction |

&#91;image: PCA vs ICA axes\]

*T9 slide 58. On the same data, PCA gives orthogonal axes of maximum variance, while ICA gives non-orthogonal axes that follow the two independent source directions.*

ICA applications: EEG, ECG and fMRI artefact removal, image denoising, face recognition, finance (hidden factors), and topic extraction. In the sklearn demo (sine + square + sawtooth, mixed), FastICA recovers the three waveforms but PCA does not.

### Practice: T9

**MCQ 1.** The eigenvalue associated with a principal component equals: (a) the mean of the data along that axis (b) the variance of the data along that component (c) the number of variables (d) the correlation between PC1 and PC2

- Answer

  (b).

**MCQ 2.** ICA cannot separate sources that are: (a) non-Gaussian (b) all Gaussian (c) independent (d) sounds

- Answer

  (b). A mixture of Gaussians is Gaussian, so there is no unique unmixing.

**MCQ 3.** Which statement about PCA vs ICA is correct? (a) ICA components are always orthogonal (b) PCA uses higher-order statistics (c) ICA can recover the order and amplitude of the sources exactly (d) PCA components are uncorrelated, while ICA components are independent

- Answer

  (d).

**MCQ 4.** Why should you standardise variables before PCA when they are in different units? (a) PCA needs integers (b) a large-scale variable would dominate the variance and therefore PC1 (c) to make the data Gaussian (d) it is not needed

- Answer

  (b).

**Open 1.** Centred data has covariance matrix C = \[\[2, 1\], \[1, 2\]\]. (i) Find the eigenvalues and unit eigenvectors. (ii) What fraction of the variance does PC1 explain? (iii) Project the centred point x = (1, 3) onto PC1.

- Answer

  (i) det(C − λI) = (2 − λ)² − 1 = 0 gives λ = 3 and λ = 1. For λ = 3: u₁ = (1, 1)/√2. For λ = 1: u₂ = (1, −1)/√2. (ii) 3/(3 + 1) = **75%**. (iii) z₁ = u₁ᵀx = (1 + 3)/√2 = 4/√2 = 2√2 ≈ 2.83.

**Open 2.** Explain the cocktail party problem and why ICA, but not PCA, solves it.

- Answer

  Several microphones each record a different linear mixture x = As of independent speakers s. We want s without knowing A. PCA only decorrelates: it finds orthogonal directions of maximum variance, and many rotations of decorrelated data remain possible, so the voices stay mixed. ICA uses higher-order statistics. By the central limit theorem, mixtures are more Gaussian than the sources, so searching for maximally non-Gaussian (most independent) projections recovers each voice, up to scale, sign and order. This requires at least as many microphones as speakers and non-Gaussian sources.

**Open 3.** Explain the difference between PCA and factor analysis.

- Answer

  PCA builds components as linear combinations of the observed variables, to capture as much total variance as possible. It is a descriptive data-reduction tool. FA assumes hidden factors generate the observed variables (variables = loadings × factors + unique error) and tries to explain their shared covariance. It aims to understand latent constructs, and it involves a rotation choice.

## T10. Visualisation: SOM and MDS

Both methods build a low-dimensional map that keeps the neighbourhood relations of high-dimensional data. A **SOM** is a competitive neural network whose grid of prototypes is pulled towards the data. **MDS** rebuilds coordinates from a distance matrix alone.

### Visualising high-dimensional data

The DIKW chain is data → information → knowledge → wisdom. More information does not mean more meaning: "less is more". There are three strategies for high-dimensional data: **eliminate dimensions** (feature selection), **divide and conquer** (many 2-D plots, such as Iris pair plots), and **latent/projection models** (MDS, SOM, GTM).

A projection can never preserve all distances, so each method minimises its own **distortion** E, summed over pairs of points (d\_x = original distance, d\_y = projected distance):

| Method | E | Emphasis |
| --- | --- | --- |
| MDS, PCA | (d\_x − d\_y)² | All distances equally, so large distances dominate (global structure). It keeps the global layout right (far groups stay far), but close points may get squashed together |
| Sammon | (d\_x − d\_y)² / d\_x | Divides by d\_x, so errors on **small** distances weigh more (local structure). It keeps local neighbourhoods accurate |
| CCA | (d\_x − d\_y)²·e^(−d\_y) | Small projected distances (local). Far pairs can stretch freely, so it can unfold curved shapes |
| SOM | d\_x²·h(d\_y) | Neighbourhood on the map grid. It keeps the topology: who is next to whom. |

• PCA keeps the directions of maximum variance, with a linear projection. It can squash structure that isn't along those directions.

• MDS keeps the distances between points: points far apart stay far apart, close ones stay close.

• SOM keeps the neighbourhoods (topology): similar inputs land on nearby cells of a 2D grid. It's non-linear.

### Self-organising maps (Kohonen, 1982)

SOMs are inspired by **cortical maps**: nearby stimuli activate nearby areas of the brain. A SOM is an **unsupervised, competitive** neural network. The input layer is fully connected to an output grid (1-D or, usually, 2-D) of neurons. Each neuron has a **weight vector (a prototype)** with the same dimension as the input. The goal is a **topology-preserving** map: neighbouring neurons respond to similar inputs.

&#91;image: SOM output layers\]

*T10 slide 26. A 1-D chain or a 2-D grid of neurons. The red box is the neighbourhood of neuron i, which shrinks during training.*

**Algorithm:**

1. Initialise the weights randomly.
2. Pick an input x.
3. Find the **winner, or best matching unit (BMU)**: the neuron k with the smallest ‖x − wₖ‖. This is the *competitive* part.
4. Update the winner **and its neighbours**: wᵢ ← wᵢ + α(t)·φ(i, k)·(x − wᵢ). This is the *cooperative* part. φ is usually a Gaussian of the grid distance between i and k, equal to 1 at the winner.
5. Shrink both the learning rate α(t) and the neighbourhood radius over time. Repeat for many epochs.

- There are two **training phases**: *unfolding* (a large neighbourhood spreads the map over the data; high α and φ) and *fine-tuning* (a small neighbourhood matches the neurons closely to the data; low α and φ).
- **Quality measures.** The *quantisation error* is the mean distance from each input to its BMU (how well the prototypes represent the data). The *topological error* is the fraction of inputs whose 2nd-best unit is **not** adjacent to the BMU on the grid. A high topological error means the map is folded or twisted, or the problem is complex.
- **K-Means is a special case of SOM**: if the neighbourhood is only the winner (φ = 0 for every other neuron), SOM becomes online K-Means with prototypes as centroids. SOM clusters and projects *at the same time*.

&#91;image: SOM unfolding over a square\]

*T10 slide 35. A 2-D grid learning a square input space over 0 to 100,000 steps: it starts as a tangle, unfolds, then fine-tunes to cover the space.*

**Example (Fausett).** Inputs i1 = (1, 1, 0, 0), i2 = (0, 0, 0, 1), i3 = (1, 0, 0, 0) and i4 = (0, 0, 1, 1), with two neurons, α = 0.6 and winner-only updates. For i1, N2 = (0.8, 0.4, 0.7, 0.3) is closest (distance about 0.99, against about 1.36 for N1). It moves to 0.4·N2 + 0.6·i1 = (0.92, 0.76, 0.28, 0.12). After many epochs N1 ≈ (0, 0, 0.5, 1), the mean of i2 and i4, and N2 ≈ (1, 0.5, 0, 0), the mean of i1 and i3. Each prototype becomes a cluster centre.

### Multidimensional scaling

MDS takes a matrix of **proximities** (similarities or dissimilarities) between n objects and finds points in m dimensions (usually 2) whose Euclidean distances reproduce those proximities as closely as possible. Example: from the table of distances between US cities alone, MDS rebuilds the map. Its axes come out as north–south and east–west, but they could be rotated or reflected.

&#91;image: MDS of US city distances\]

*T10 slide 52. From the distance matrix alone, MDS recovers a map with clusters (New York, Boston, Washington) and interpretable dimensions (north/south, east/west).*

**Taxonomy.** The course focuses on **classical metric MDS**.

- By the *type of data*: **metric** MDS uses interval or ratio distances, and **non-metric** MDS uses ranks or ordinal data, fitting a monotone relationship.&#32;
- By the *number of matrices*: **classical** MDS uses one matrix, **replicated** MDS several, and **weighted** MDS (INDSCAL) adds individual differences.&#32;

**Classical MDS algorithm:**

1. Square the proximities to get P⁽²⁾. *Motive: the squared Euclidean distance between two points is dij2=(xi1-xj1)2+ (xi2-xj2)2, when this is expanded, we get that squared distances are directly related to dot products: dij2= ||xi||2 + ||xj||2 - 2xiTxj. So if we can recover the matrix of dot products between all pairs of points, we can recover their coordinates through eigendecomposition. *
2. **Double-centre** them: B = −½ J P⁽²⁾ J, with J = I − (1/n)·𝟏𝟏ᵀ. This turns squared distances into inner products around the centroid. * Motive: looking back at the expanded function, we only want the dot product and want to get rid of ||xi||2 and ||xj||2 which represent the squared distances of the points from the origin, but we don't know the origin. Double-centering means substracting the mean of each column and row, adding the overall mean, and multiplying everything by minus one half; so every term that depends only on one object gets eliminated. When we double-centre, the terms involving the individual squared norms disappear, so Bij = xiTxj , so it removes the arbitrary choice of origin.*
3. Take the m largest positive eigenvalues Λₘ of B and their eigenvectors Eₘ. *Motive: now we have B = XXT, where X is the matrix containing the coordinates of our points and B the matrix of dot products. With eigendecomposition we can get B=EΛET. m are the dimensions in which we will be able to project the coordinates.*
4. The coordinates are **X = Eₘ Λₘ½**.

With Euclidean input distances, classical MDS gives the same configuration as PCA. Both solve an eigenproblem and keep the largest eigenvalues, but MDS needs **only the distances**, not the original features.

**Reading an MDS map:** look for clusters and interpretable dimensions. The axes have no intrinsic meaning, and their orientation and sign are arbitrary. In the 4-city example, cph comes out at (−62.8, −33.0) and aar at (18.4, 12.0), which are about 93 apart, matching the input.

**Pros:** no linearity or normality assumptions, it works on any (dis)similarity data (for example perceptual judgements), and it reveals dimensions without predefined attributes. **Cons:** it gives only a global picture; with many dimensions it becomes as complicated as the data; and interpreting the dimensions is subjective.

### Practice: T10

**MCQ 1.** In a SOM, the neighbourhood radius and learning rate: (a) increase over time (b) decrease over time (c) are constant (d) are learned by backpropagation

- Answer

  (b).

**MCQ 2.** A high topological error in a SOM suggests: (a) prototypes are far from the data (b) the map is folded or twisted, so neighbouring inputs land on non-adjacent units (c) too few epochs of fine-tuning only (d) the data is linearly separable

- Answer

  (b). Option (a) describes a high quantisation error.

**MCQ 3.** The input that classical MDS needs is: (a) labelled data (b) only a matrix of pairwise distances or proximities (c) a covariance matrix of features (d) a trained SOM

- Answer

  (b).

**MCQ 4.** Sammon's mapping differs from metric MDS because it: (a) ignores small distances (b) weights errors by 1/d\_x, giving more importance to preserving small (local) distances (c) uses ranks (d) needs labels

- Answer

  (b).

**Open 1.** A SOM neuron has w = (0.2, 0.8). The input is x = (1, 0), the learning rate is α = 0.5 and φ = 1 (it is the winner). Compute the new weight. A grid neighbour with φ = 0.5 has w = (0, 0). Compute its update too.

- Answer

  Winner: w + 0.5·1·(x − w) = (0.2, 0.8) + 0.5·(0.8, −0.8) = **(0.6, 0.4)**. Neighbour: (0, 0) + 0.5·0.5·(1, 0) = **(0.25, 0)**. The neighbour moves towards the input too, but less. That is what preserves the topology.

**Open 2.** Explain why K-Means can be seen as a special case of SOM, and what SOM adds.

- Answer

  If the neighbourhood function covers only the winner, each input moves only its nearest prototype towards itself. That is online K-Means: the prototypes converge to cluster means. SOM adds the cooperative neighbourhood on a fixed low-dimensional grid. Neighbours of the winner also move, so nearby units end up with similar prototypes. The grid becomes an ordered, topology-preserving 2-D map that can be visualised (for example with U-matrices or component planes), not just a set of unordered centroids.

**Open 3.** Describe the steps of classical MDS and explain what double centring does.

- Answer

  Square the distances, double-centre with B = −½ J D² J, take the top m eigenpairs and set X = EₘΛₘ^½. Double centring subtracts the row and column means (and adds back the grand mean) of the squared-distance matrix. That converts it into the Gram matrix of inner products of points centred at the origin. Since B = XXᵀ, its eigen-decomposition gives the coordinates.

## T12. Bias and fairness (slides 1–61)

Algorithms are not objective. They inherit and amplify bias from data, design choices and user feedback loops. Fairness has several competing formal definitions, mitigation can act before, during or after training, and the EU regulates it through its trustworthy-AI requirements and the risk-based AI Act. Recommender systems add multiple stakeholders whose fairness needs differ.

### Definitions

- **Bias:** an inclination or prejudice for or against a person or group, especially one considered unfair. In ML, a property of data, models or processes that skews outcomes systematically.
- **Fairness:** impartial treatment without favouritism or discrimination. An algorithm is fair if its predictions do not favour or discriminate against individuals or groups based on **sensitive attributes** (race, sex, age, religion, disability and so on).
- **Discrimination vs bias:** discrimination is unfairness due to human prejudice and stereotypes (intentional or not). Bias is unfairness due to data collection, sampling or measurement. Discrimination can be *explainable* (systemic, statistical) or *unexplainable* (direct, indirect). The legal types are overt discrimination, *disparate treatment* and *disparate impact* (linked to demographic parity).
- **Equality** gives everyone the same treatment. **Equity** levels the playing field so every group can actually succeed.

### Real cases (know one line each)

| Case | Domain | What went wrong |
| --- | --- | --- |
| **Gender Shades** (2018) | Vision | Commercial gender classifiers were worst on **darker-skinned women** and best on lighter-skinned men |
| **Word embeddings** (Bolukbasi) | NLP | man : woman :: programmer : homemaker. Embeddings learn the stereotypes in the text |
| **Obermeyer et al.** | Health | Past **cost** was used as a proxy for health need. Less is spent on Black patients, so at equal scores they were sicker. Black patients flagged for extra care fell by more than half. A bad proxy encodes historical inequality |
| **Amazon hiring** (2015) | Hiring | Trained on 10 years of male-dominated CVs, it penalised female-associated words. Scrapped |
| **COMPAS** (ProPublica) | Justice | Black non-reoffenders were wrongly labelled high risk 45% vs 23% (white). White reoffenders were labelled low risk 48% vs 28%. **Errors go in opposite directions for different groups** |

Bias can enter at every stage: world → data (historical inequality), data (sampling bias), design and deployment, and application.

### The bias feedback loop (Mehrabi et al., 2022)

Bias cycles through **Data → Algorithm → User → Data**:

- **Data → algorithm:** measurement, omitted variable, representation, aggregation, sampling, longitudinal data fallacy, linking.
- **Algorithm → user:** algorithmic, user interaction, presentation, ranking, popularity, emergent, evaluation.
- **User → data:** historical, population, self-selection, social, behavioural, temporal, content production.

&#91;image: Bias loop: data, algorithm, user\]

*T12 slide 24 (Mehrabi et al.). Each arrow of the loop carries its own bias types.*

Users react to biased outputs, and those reactions become new training data, so the loop can amplify itself.

AI becomes unfair when data is inaccurate or insufficient, when groups were under-represented in development, when variables correlate with a protected class without being causal, or when less discriminatory models exist but are not used.

### Fairness definitions (Corbett-Davies and Goel)

There are many formal definitions ("21 definitions of fairness"), and some contradict each other.

- **Anti-classification:** the model does not use protected attributes or their direct proxies.
- **Classification parity:** error measures (FPR, FNR and so on) are equal across groups.
- **Calibration:** given the risk score, outcomes are independent of group, so a score of 0.7 means the same for everyone.

These conflict. COMPAS was roughly *calibrated* but violated *classification parity*. When base rates differ between groups you generally cannot satisfy both.

**Mitigation:** *pre-processing* (fix the data: reweighting, resampling, transforming), *in-processing* (add fairness constraints or penalties to the learning objective) and *post-processing* (adjust outputs: thresholds per group, re-ranking). Use post-processing when the model must stay a black box.

### Regulation

The **EU Ethics Guidelines for Trustworthy AI (2019)** set **7 key requirements**:

1. Human agency and oversight
2. Technical robustness and safety
3. Privacy and data governance
4. Transparency
5. **Diversity, non-discrimination and fairness**
6. Societal and environmental well-being
7. Accountability

The **EU AI Act (Regulation 2024/1689)** takes a **risk-based approach** with four levels:

| Risk level | Treatment | Examples |
| --- | --- | --- |
| **Unacceptable** | Prohibited | Social scoring, manipulative systems |
| **High** | Allowed with requirements + ex-ante conformity assessment | Education, employment, essential services, law enforcement, migration |
| **Transparency** (limited) | Allowed with information duties | Chatbots, deepfakes (must disclose) |
| **Minimal** | No restrictions | Spam filters, games |

&#91;image: AI Act risk pyramid\]

*T12. The seven trustworthy-AI requirements (left) translated into the AI Act's risk pyramid and the legal requirements for high-risk systems (right).*

High-risk systems must provide risk management; high-quality, **representative** data; documentation and logging; transparency to users; human oversight; and robustness, accuracy and cybersecurity. Obligations fall on both providers and deployers, with post-market monitoring. The EU's single cross-sector framework contrasts with China's service-specific rules. The legal basis is the EU Charter: **Art. 21** (non-discrimination) and **Art. 23** (equality between women and men, allowing positive action).

### Bias in recommender systems

A recommender has a choice set (catalogue), preference capture, a user profile, an algorithm and the recommendations. The user is in the loop but outside the system's control. The pipeline is: user interacts → data acquired → pre-processed → model trained → evaluated → predicts → recommendations → user reacts → new data. **Bias can enter at every arrow.**

- **Where bias arises (Di Noia et al., 2022):** data (imbalanced user groups), algorithms (stereotypes, **popularity bias**: the rich get richer), presentation (position, size, colour) and user cognition (serial position effect, confirmation bias).
- **Data biases:** selection bias (ratings are *missing not at random*: users rate what they choose), conformity, **exposure** (users can only click what they were shown) and **position** (the top of the list gets more clicks). **Model biases:** inductive, popularity, unfairness. **User biases:** population, behavioural, content, linking, temporal.
- **Stakeholders:** **consumers** (users), **providers** (item suppliers, such as teachers on a course platform) and the **system** (the platform).
- **Perspectives affected:** economic (provider revenue), legal (rights), social (ageism, sexism), security (attacks) and technological (amplification).
- **Objectives affected:** utility, coverage, diversity, novelty, serendipity, and visibility/exposure.
- **Consumer fairness** concerns users' quality of service, outcomes and participation costs. **Provider fairness** concerns equal exposure and visibility for items and providers. **Consumer–provider fairness** is needed in two-sided matching (jobs, dating, real estate).
- **Granularity:** *individual* (similar individuals get similar outputs), *group* (protected groups treated alike) and *sub-group* (across many attribute combinations).
- **Bias-aware pipeline:** identify goals → identify stakeholders → define the bias notion → develop and analyse → mitigate → iterate. Mitigation techniques again split into pre-processing, in-processing and post-processing (re-ranking).

### Practice: T12

**MCQ 1.** Requiring equal false-positive and false-negative rates across groups is: (a) anti-classification (b) classification parity (c) calibration (d) demographic parity of inputs

- Answer

  (b).

**MCQ 2.** A recommender re-ranks its output lists to give more exposure to small providers without retraining the model. This is: (a) pre-processing (b) in-processing (c) post-processing (d) anti-classification

- Answer

  (c).

**MCQ 3.** Under the EU AI Act, an AI system used to screen job applicants is: (a) prohibited (b) high-risk (c) minimal risk (d) outside the Act

- Answer

  (b). Employment is a listed high-risk area.

**MCQ 4.** The Obermeyer health-care case is mainly an example of: (a) popularity bias (b) a biased proxy (measurement) variable encoding historical inequality (c) position bias (d) adversarial attack

- Answer

  (b).

**MCQ 5.** Removing the "race" column from the training data guarantees fairness. (a) True (b) False

- Answer

  (b). Other features (postcode, name, purchase history) act as proxies. That is why anti-classification on its own is weak.

**Open 1.** Explain the data–algorithm–user bias loop with a recommender-system example.

- Answer

  Historical interaction data over-represents popular items (data bias). The algorithm learns this and recommends popular items more (algorithm → user: popularity and ranking bias). Users mostly see and click those items, partly because of position and exposure bias (user behaviour). Those clicks are logged as new training data, which is even more skewed towards popular items (user → data). The loop amplifies popularity, hurts the exposure of niche providers (provider unfairness) and reduces diversity and novelty for users.

**Open 2.** Using COMPAS, explain why fairness definitions can conflict.

- Answer

  COMPAS scores were roughly calibrated: a given score meant about the same reoffending probability for Black and white defendants. But because the base rates of re-arrest differed between groups, a calibrated score necessarily produced different error rates. Black non-reoffenders got more false "high risk" labels (45% vs 23%) and white reoffenders more false "low risk" labels (48% vs 28%). So calibration held while classification parity failed. When base rates differ, both cannot hold at once, and choosing a definition is a value judgement for the context.

**Open 3.** List the seven EU requirements for trustworthy AI and describe the AI Act's risk pyramid.

- Answer

  The seven requirements: human agency and oversight; technical robustness and safety; privacy and data governance; transparency; diversity, non-discrimination and fairness; societal and environmental well-being; accountability. The AI Act has four levels: unacceptable (banned), high (allowed with requirements such as representative data, documentation, human oversight, robustness and a conformity assessment), transparency/limited (disclosure duties) and minimal (no restrictions).

## Labs: the theory behind Works 1–3

The lab slides add a few methods that are not in the theory slides: random forests, k-NN retention policies, Demšar's statistical tests, instance reduction, DBSCAN, BIRCH, k-medoids, K-Means++, cluster validation indices and Isomap. These are fair exam material, so this section covers them at the same level as the theory.

### Work 1: the ML workflow

The workflow is: import data → clean → split train/test → create model → train → predict → evaluate and improve. The Machine Learning Mastery tutorial frames a project as five steps: **define the problem → prepare the data → evaluate algorithms → improve results → present results**. The tutorial uses Iris, and its "evaluate algorithms" step means comparing several models with stratified 10-fold CV, then checking the best one on a validation hold-out.

### Work 2: classification with k-NN, SVM and random forests

**Preprocessing.** The data comes as predefined **stratified 10-fold** CV files (.arff). Normalise or standardise ranges, handle mixed types (categorical vs numerical), and impute missing values (for example with the median). SVM and k-NN need scaling. RF does not.

**SVM in sklearn.** SVC and NuSVC handle multi-class with **one-vs-one**. LinearSVC is the linear kernel only. The hyperparameters are C, kernel, gamma and degree. **Tune C and γ together** with grid search, because they interact.

**Random forest (Ho, 1995; Breiman, 2001).** An ensemble of decision trees:

- **Bagging:** each tree is trained on a **bootstrap sample** (drawn with replacement).
- **Random feature subset at every split** (for example √(number of features)). This decorrelates the trees.
- Prediction is the **majority vote** (classification) or the mean (regression).
- Averaging many deep, low-bias, high-variance trees **lowers variance**, so there is less overfitting than with a single tree.
- It gives **feature importance** (impurity decrease), handles many features, is robust to noise, and needs little scaling or tuning. Hyperparameters: n\_estimators, criterion (gini or entropy), max\_depth, max\_features, min\_samples\_leaf.
- A decision tree splits recursively on the most informative feature (lowest impurity, Gini or entropy). The same feature can appear in several branches.

**k-NN design (what you implemented).** Distances: Euclidean, Manhattan, Clark or Canberra, and heterogeneous ones (HEOM, HVDM, IVDM) for mixed data. k ∈ {3, 5, 7}. There are two voting schemes:

- **Majority class**, with an explicit tie-break.
- **Inverse distance weighted**, where each vote counts 1/d.

There are four **retention policies** (what to do with each newly solved query):

| Policy | Rule |
| --- | --- |
| Never retain (NR) | The case base is never changed |
| Always retain (AR) | Store every solved query |
| Different class (DF) | Store only the incorrectly solved ones (like IB2) |
| Oblivion by goodness (OG) | Each retrieved case c gets reward r = 1 if its class equals the query's class, else 0. Update G\_t(c) = G\_{t−1}(c) + α(r − G\_{t−1}(c)) with α = 0.2. Good cases tend towards 1, bad ones towards 0 and are forgotten |

**Statistics recap.** *Descriptive* statistics summarise (mean, median, mode, variance, IQR, skewness, kurtosis, covariance, correlation). *Inferential* statistics generalise from a sample to the population (hypothesis tests, p-values, type I/II errors, confidence intervals, ANOVA, chi-square). Bayes: P(A|B) = P(B|A)P(A)/P(B).

**Demšar (2006): comparing classifiers over multiple datasets.** This is a mandatory reading.

We have the scores of classifiers on N datasets and we want to know whether the differences are real or luck.&#32;

- **Two classifiers:** use the **Wilcoxon signed-ranks test**. Rank the absolute differences per dataset and compare the rank sums of positive and negative differences. It is robust to outliers and non-normality. The **sign test** (count wins, losses and ties, binomial) is valid but weaker. **Avoid paired t-tests and averaging scores over datasets.**
- **More than two classifiers:** use the **Friedman test**, a non-parametric repeated-measures ANOVA. Rank the algorithms on each dataset (1 = best; ties share the average rank), then test whether the average ranks differ. If H₀ is rejected, run a **post-hoc** test:
  - **Nemenyi** for all pairs: two classifiers differ if their average ranks differ by at least the **critical difference (CD)**.
  - **Bonferroni–Dunn** for each classifier vs a **control**.
  - Holm, Hochberg and Hommel are stepwise alternatives.
- Show the result with a **CD diagram**: average ranks on a line, with a bar joining classifiers that are not significantly different.
- Never run many pairwise t-tests: that inflates the family-wise error.

&#91;image: Critical difference diagrams\]

*Work 2, session 2. In a CD diagram, methods joined by a bar are not significantly different. Lower average rank is better.*

**Instance reduction** shrinks the stored training set for k-NN (and the slides also apply it before SVM and RF).

| Type | Keeps | Effect | Methods |
| --- | --- | --- | --- |
| **Condensation** | Border points | High reduction; training accuracy kept, test accuracy may drop | CNN, RNN, FCNN, GCNN |
| **Edition** | Interior points (removes noise and border) | Low reduction; smooths boundaries, removes noise | ENN, RENN, RNGE, ENNTh |
| **Hybrid** | Smallest subset keeping or improving test accuracy | Removes both interior and border points | DROP1–4, DEL |

- **CNN** (condensed NN) builds the set incrementally, adding each instance that the current set misclassifies. It is consistent but order-dependent and not minimal. **RNN** then removes redundant instances.
- **ENN** (edited NN, Wilson) removes each instance that is misclassified by the majority of its k neighbours. It cleans noise and boundaries.
- **DROP** uses each instance's k neighbours and its *associates* (the instances that have it as a neighbour). Remove an instance if at least as many associates are classified correctly without it. DROP3 = ENN noise filter + DROP2 and is one of the best.
- Search direction can be *incremental*, *decremental*, *batch* or *mixed*. Evaluation can be a *filter* (partial k-NN rule) or a *wrapper* (leave-one-out over the full training set: more accurate but expensive).
- Methods are compared on storage reduction, noise tolerance, generalisation accuracy and time.

### Work 3: clustering, validation and dimensionality reduction

**DBSCAN** (Ester et al., KDD'96) is density-based. Its parameters are **Eps** (the radius) and **MinPts**.

- **Core point:** at least MinPts points within Eps (counting itself). **Border point:** not core, but inside a core point's neighbourhood. **Noise:** neither.
- A cluster is the set of points density-reachable from a core point, following edges from core points to their neighbours.
- **Strengths:** finds **arbitrary shapes**, handles **noise**, and **does not need k**. **Weaknesses:** fails with **varying densities** and in **high dimensions**, and is sensitive to Eps and MinPts. Cost is O(n²), or O(n log n) with spatial indexes.
- **Choosing parameters:** MinPts ≥ D + 1 and at least 3 (larger for bigger datasets). Choose Eps at the knee of the **k-distance graph**. Too small an Eps leaves most points as noise; too large merges everything.

&#91;image: DBSCAN core, border and noise points\]

*Work 3, session 1. With Eps = 1 and MinPts = 4: the core point has at least 4 points in its circle, the border point lies inside a core point's circle, and the noise point is in neither.*

**BIRCH** (Zhang et al., 1996) incrementally builds a height-balanced **CF-tree**, then clusters the leaves with any algorithm. A **clustering feature** is CF = (N, LS, SS): the count, linear sum and square sum. CFs are additive, so merging two subclusters just adds their CFs, and the centroid = LS/N. Example: the points (3, 4), (2, 6), (4, 5), (4, 7), (3, 8) give CF = (5, (16, 30), (54, 190)). The parameters are the branching factor and the threshold (the maximum subcluster diameter). It is **O(n) in a single scan**, but numeric-only, order-sensitive and biased towards spherical clusters.

**K-Means family:**

- **K-Means++** seeding: pick the first centre at random. Pick each next one with probability proportional to its squared distance from the nearest chosen centre, which favours far points. Then run normal K-Means.
- **Choosing k automatically:** X-means (BIC or AIC), G-means.
- **k-prototypes** handles mixed data: d = Σ(numeric differences)² + γ·(number of categorical mismatches). γ balances the two parts.
- **k-medoids / PAM:** the cluster representative is a real data point (the **medoid**), so it is **robust to outliers**. PAM swaps a medoid with a non-medoid whenever that lowers the cost. It is O(k(n−k)²) per iteration, so it suits small data. **CLARA** runs PAM on samples. **CLARANS** does randomised neighbour search.
- FCM is implemented by alternating optimisation (see T7–T8). Its variants include GIFP-FCM and suppressed FCM.

**Cluster validation.**

- **Internal indices** (no labels; also used to choose k): high intra-cluster similarity and low inter-cluster similarity. Examples: **Silhouette** s(i) = (b − a)/max(a, b), where a is the mean distance to the point's own cluster and b the mean distance to the nearest other cluster; s ∈ \[−1, 1\], higher is better. **Davies–Bouldin** (lower is better), **Calinski–Harabasz** (higher is better), BIC, and within- vs between-cluster variance.
- **External indices** (ground-truth labels): **purity** = (1/nᵢ)·max\_j nᵢⱼ per cluster. **Rand index** RI = (a + d)/(a + b + c + d) counts pairs that agree: *a* are together in both partitions, *d* are apart in both. **ARI** corrects RI for chance (0 for random, 1 for perfect). Others: Fowlkes–Mallows, (normalised) mutual information, Jaccard, homogeneity, completeness and V-measure.
- Every algorithm "finds" clusters even in **uniform random data**, so validation is essential.

**Dimensionality reduction.** *Projection* methods (PCA, ICA, FA) differ from *manifold learning* (Isomap, LLE, t-SNE, UMAP), which assumes the data lies near a low-dimensional manifold. PCA can run on the SSCP, covariance or **correlation** matrix. Use the correlation matrix when variances or units differ. sklearn has PCA, **IncrementalPCA** (mini-batches for data that does not fit in memory) and **KernelPCA** (non-linear).

**Isomap** (Tenenbaum et al., 2000) preserves **geodesic** distances, not Euclidean ones. Euclidean distance can "jump" across a Swiss roll.

1. Build a **k-NN (or ε) neighbourhood graph** with Euclidean edge weights.
2. Compute **shortest paths** (Floyd–Warshall or Dijkstra) to approximate geodesic distances.
3. Run **classical MDS** on that geodesic distance matrix.

Isomap is non-linear, non-iterative and globally optimal. If k is too large, "short-circuit" edges cut across folds. If k is too small, the graph becomes disconnected. New points cannot be mapped directly.

&#91;image: Isomap Swiss roll\]

*Work 3, session 4. On the Swiss roll, the Euclidean distance (dashed) jumps across the manifold. The geodesic distance (solid) follows it, and that is the distance Isomap preserves.*

### Practice: labs

**MCQ 1.** Random forests reduce overfitting mainly by:\
(a) pruning each tree heavily (b) averaging many decorrelated trees built on bootstrap samples with random feature subsets (c) using a linear kernel (d) boosting misclassified points

- Answer

  (b).

**MCQ 2.** According to Demšar, to compare 5 classifiers on 20 datasets you should use: (a) repeated paired t-tests (b) the Friedman test, then Nemenyi if it is significant (c) average accuracy (d) the Wilcoxon test on all pairs without correction

- Answer

  (b).

**MCQ 3.** ENN (edited nearest neighbour) mainly removes: (a) interior points (b) noisy and border points (c) all points of the minority class (d) duplicates

- Answer

  (b).

**MCQ 4.** DBSCAN struggles most with: (a) non-convex clusters (b) noise (c) clusters of very different densities (d) unknown k

- Answer

  (c).

**MCQ 5.** Isomap differs from classical MDS in that it: (a) uses geodesic (graph shortest-path) distances instead of Euclidean ones (b) needs labels (c) is linear (d) uses kurtosis

- Answer

  (a).

**MCQ 6.** k-medoids is preferred over K-Means when: (a) data has outliers or only a distance matrix is available (b) data is huge (c) clusters are non-convex (d) speed is critical

- Answer

  (a).

**Open 1.** Points on a line: 1, 2, 3, 4, 10, 20, 21. DBSCAN with Eps = 1 and MinPts = 3 (counting the point itself). Label each point as core, border or noise, and give the clusters.

- Answer

  Neighbourhoods within distance 1: 1 → {1, 2} (2 points). 2 → {1, 2, 3} (3, core). 3 → {2, 3, 4} (3, core). 4 → {3, 4} (2 points). 10 → {10} (1). 20 → {20, 21} (2). 21 → {20, 21} (2). Core: 2 and 3. Border: 1 and 4 (each within Eps of a core point). Noise: 10, 20 and 21, because 20 and 21 have no core point near them. One cluster {1, 2, 3, 4}. With MinPts = 2, points 20 and 21 would form a second cluster.

**Open 2.** Three clusters contain the true labels (A: 5, B: 1), (A: 1, B: 4, C: 1) and (A: 2, C: 3). Compute each cluster's purity and the overall purity.

- Answer

  Cluster I: 5/6 ≈ 0.83. Cluster II: 4/6 ≈ 0.67. Cluster III: 3/5 = 0.60. Overall = (5 + 4 + 3)/17 = 12/17 ≈ **0.71**. This is the weighted average, the sum of the dominant counts over N.

**Open 3.** Three classifiers are tested on four datasets with these accuracies. D1: A 0.90, B 0.85, C 0.80. D2: A 0.70, B 0.75, C 0.65. D3: A 0.88, B 0.88, C 0.80. D4: A 0.95, B 0.90, C 0.92. Compute the Friedman average ranks.

- Answer

  Ranks (1 = best). D1: A 1, B 2, C 3. D2: B 1, A 2, C 3. D3: A and B tie, so each gets 1.5, and C gets 3. D4: A 1, C 2, B 3. Averages: A = (1 + 2 + 1.5 + 1)/4 = **1.375**. B = (2 + 1 + 1.5 + 3)/4 = **1.875**. C = (3 + 3 + 3 + 2)/4 = **2.75**. The Friedman test checks whether these differ more than chance allows. If so, Nemenyi compares each gap with the CD.

**Open 4.** Two BIRCH subclusters have CF₁ = (3, (6, 9), (14, 29)) and CF₂ = (2, (8, 2), (32, 2)). Give the merged CF and its centroid.

- Answer

  CFs add: CF = (5, (14, 11), (46, 31)). Centroid = LS/N = (14/5, 11/5) = **(2.8, 2.2)**. Additivity is why BIRCH can summarise data in a single scan.

## Mandatory readings and videos

Most readings are the original sources of the slide content, so the topic sections above already cover their core. This section lists every assigned reading with the pages required and the extra points the reading adds beyond the slides. The **only reading flagged MANDATORY in capitals is Demšar (2006)**. It is summarised in full in the Labs section.

Readings with a link were checked online for this guide. The summaries of the books and chapters without a link (Zheng, Tan et al., Naik, the SOM and MDS introductions) come from the standard content of those texts, not from re-reading the exact course copy. Skim the assigned pages once to confirm.

### Readings

| Topic | Reading (required part) | What to take from it |
| --- | --- | --- |
| T1 | [A brief history of machine learning](https://www.dataversity.net/a-brief-history-of-machine-learning/) (Dataversity) | Milestones: Hebb 1949 (how neurons interact, the basis of neural networks); Samuel 1952 (checkers, coined "machine learning"); Rosenblatt 1957 (perceptron); nearest neighbour 1967 (start of pattern recognition); multilayer networks in the 1960s; backpropagation in the 1970s–80s; ML separating from AI and growing in the 1990s with the internet; Schapire 1990 (boosting: weak learners combined into a strong one); LSTM 1997 |
| T2 | [A Gentle Introduction to Supervised ML](https://arxiv.org/abs/1805.05052) (A. Jung, Aalto, 2018), Sections 2–4 | ML as "low-level AI": turning raw perception into predictions that feed higher-level decisions. A cleaning robot predicts its location from camera features. The **elements of an ML problem**: features x and label y, a **hypothesis space** (for example linear maps h(x) = wᵀx), and a **loss function**, giving the **empirical risk** (average training loss). **Empirical risk minimisation** solves it, by closed form for least squares or by **gradient descent** |
| T3 | [Aha, Kibler and Albert (1991), Instance-based learning algorithms](https://link.springer.com/article/10.1007/BF00153759), Sections 1–2 (pp. 37–48) | Defines IBL: concept description = stored instances + similarity function + classification function, plus a concept-description updater. IB1 (NN with normalisation and missing values), IB2 (store only misclassified instances: less storage, noise-sensitive), IB3 (keeps a classification record per instance and accepts or drops it by a confidence-interval test: noise tolerant). Compares IBL to eager learners such as decision trees |
| T3 | [Aamodt and Plaza (1994), Case-Based Reasoning](https://www.iiia.csic.es/~enric/papers/AICom.pdf), Sections 1–3 (pp. 1–9) | The source of the **4R cycle** (Retrieve, Reuse, Revise, Retain) and of CBR as both problem solving and *sustained learning*. Names the variants: exemplar-based, instance-based, memory-based, case-based (rich cases + adaptation) and analogy-based (cross-domain). History: Schank's dynamic memory, Kolodner's CYRUS |
| T4 | [The bias–variance tradeoff](https://djsaunde.wordpress.com/2017/07/17/the-bias-variance-tradeoff/) (blog) | Bias = E\[estimate\] − true value. Variance = spread of the estimate across training samples. **MSE = Bias² + Variance** (+ irreducible noise for prediction). Complexity lowers bias and raises variance, so the error is U-shaped. Manage it with cross-validation |
| T4 | A. Zheng, *Evaluating Machine Learning Models* (O'Reilly, 2015), Chapters 2–3 | Ch. 2, **evaluation metrics**: accuracy, confusion matrix, per-class accuracy, log-loss, ROC and AUC (classification); precision–recall, precision@k and NDCG (ranking); RMSE and quantile errors (regression); and the caution to use offline metrics that match the business metric. Ch. 3, **offline evaluation**: hold-out, k-fold CV, **bootstrap**, and validation for hyperparameter tuning |
| T5 | [Burges (1998), A Tutorial on SVMs for Pattern Recognition](https://www.microsoft.com/en-us/research/publication/a-tutorial-on-support-vector-machines-for-pattern-recognition/), Sections 2, 3 and 4 | §2 VC dimension and the risk bound ("structural risk minimisation"): choose the model family that minimises the bound. §3 Linear SVM: the separable case (margin 2/‖w‖, Lagrangian, KKT conditions, dual), and the non-separable case (slack variables, C). §4 Non-linear SVM: kernels, Mercer's condition, polynomial, RBF and sigmoid kernels |
| T6 | [Guyon and Elisseeff (2003), An Introduction to Variable and Feature Selection](https://www.jmlr.org/papers/volume3/guyon03a/guyon03a.pdf) (JMLR), Sections 1, 2, 3 and 4.1 | A **checklist** for FS (domain knowledge → normalise → suspect interdependence → prune → rank → …). **Variable ranking** (§2) by correlation or mutual information is simple and scalable, but it ignores redundancy and interactions. §3 makes three key points: (1) presumably redundant variables can still help by reducing noise; (2) perfectly correlated variables are truly redundant; (3) **a variable useless by itself can be useful together with others** (the XOR example). §4.1 compares **filters, wrappers and embedded** methods: wrappers treat the learner as a black box with greedy forward or backward search; embedded methods are more efficient |
| T7 | Tan, Steinbach and Kumar, *Introduction to Data Mining*, Ch. 8: pp. 487–490, §8.1.1–8.1.2, §8.3 | §8.1: what clustering is, *hierarchical vs partitional*, *exclusive vs overlapping vs fuzzy*, *complete vs partial*. Cluster types: well-separated, prototype-based, graph-based (contiguity), density-based. §8.3: agglomerative clustering with MIN (single), MAX (complete), group average and **Ward's** method (the merge that least increases SSE); O(n²) space and O(n³) time (O(n² log n) with heaps); merges are final, so there is no global objective |
| T8 | [Cannon, Dave and Bezdek (1986), Efficient implementation of FCM](https://ieeexplore.ieee.org/document/4767775), Sections I–II (pp. 248–249). Optional, "if you need to clarify concepts" | The FCM objective J\_m, the constraint that memberships sum to 1, the alternating update of centres and memberships, and the role of m. Their speed-up uses look-up tables |
| T9 | G. R. Naik, *Introduction: Independent Component Analysis*, Section 1 | The ICA model x = As, BSS and the cocktail party, independence vs uncorrelatedness, non-Gaussianity via the central limit theorem, ambiguities of scale and order, and whitening (PCA) as preprocessing before ICA |
| T10 | *An introduction to Self-Organizing Maps*, pp. 299–315 | The concepts of the SOM algorithm: competition (BMU), cooperation (neighbourhood), adaptation (decaying learning rate and radius), U-matrix and component-plane visualisation. **Formulas need not be memorised**: understand what SOM does |
| T10 | *An introduction to MDS*, pp. 4–12 | Proximity data, metric vs non-metric MDS, classical MDS via double centring and eigen-decomposition, and how to read the map (clusters and dimensions; arbitrary axes). The slides' four-city example comes from here |
| T12 | [Corbett-Davies and Goel (2018), The Measure and Mismeasure of Fairness](https://arxiv.org/abs/1808.00023) | Three families: **anti-classification**, **classification parity** and **calibration**. All three have limits. Anti-classification can hurt when protected traits carry real signal. Classification parity is distorted by **different base rates** (inframarginality), and in general cannot hold together with calibration. They argue instead for **calibrated risk scores with a single threshold**, while checking the data for measurement and sampling bias |
| T12 | [Mehrabi et al., A Survey on Bias and Fairness in ML](https://arxiv.org/abs/1908.09635) | The **data → algorithm → user** bias loop and its taxonomy of bias types; definitions of fairness (individual vs group: demographic parity, equalised odds, equal opportunity, counterfactual fairness); and **pre-, in- and post-processing** mitigation |
| W2 | [**Demšar (2006)**, Statistical Comparisons of Classifiers over Multiple Data Sets](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf) (JMLR). **MANDATORY** | Two classifiers: Wilcoxon signed-ranks (not a paired t-test, not averages). More than two: Friedman → Nemenyi (all pairs) or Bonferroni–Dunn (vs control), shown on CD diagrams. See the Labs section |
| W3 | [Ester et al. (1996), DBSCAN](http://www2.cs.uh.edu/~ceick/7363/Papers/dbscan.pdf) (linked), and [Tenenbaum et al. (2000), Isomap](https://wearables.cc.gatech.edu/paper_of_week/isomap.pdf) (optional) | DBSCAN: Eps-neighbourhood, core points, *directly density-reachable* → *density-reachable* → *density-connected*; a cluster is a maximal density-connected set; noise is whatever is left. Isomap: neighbourhood graph → shortest paths → MDS |

Optional readings marked as such in the slides are He and Garcia (2009) on imbalanced learning, the rockfall paper, a Medium article on PCA, and Tharwat (2020) on ICA.

### Videos linked in the slides

| Topic | Video | Key message |
| --- | --- | --- |
| T1 | [How to use ML in real-world applications](https://youtu.be/eWOlf33_39Y) (Loginworks) | Motivation: where ML is used |
| T1 | [What is Machine Learning?](https://youtu.be/6tzt64XKNyQ) (Galvanize) | Learning from data instead of explicit rules |
| T1 | [CMU 10-601 Lecture 1](https://youtu.be/m4NlfvrRCdg), minutes 0:55–7:53 | Mitchell's T/P/E definition and course framing |
| T1 | [Caltech: The Learning Problem](https://youtu.be/mbyG85GZ0PI) (Abu-Mostafa), 0:00–45:00 | The learning diagram: unknown target f, data, hypothesis set H, learning algorithm, final g ≈ f. Learning needs a pattern, no analytic solution, and data |
| T1 | [Top 10 ML applications](https://youtu.be/ahRcGObyEZo) (Edureka) and [two chatbots talking](https://youtu.be/WnzlbyTZsQY) (Cornell) | Application examples (NLP) |
| T2 | [Supervised vs unsupervised learning](https://youtu.be/kE5QZ8G_78c) (Simplilearn) | Labelled vs unlabelled data; classification and regression vs clustering |
| T3 | [kNN: how it works](https://youtu.be/k_7gMp5wh5A) (Victor Lavrenko) | Voronoi regions, the effect of k, distance choice |
| T4 | [Diagnosing bias vs variance](https://youtu.be/fZ1T7xWkImE) and [Learning curves](https://youtu.be/GwhzRS5uUBM) (Andrew Ng's lectures) | Train and CV error vs polynomial degree or λ, plus learning-curve diagnosis (see T4) |
| T5 | [SVM Part 1: Main ideas](https://youtu.be/efR1C6CvhmE) (StatQuest) | Maximal-margin classifier → soft margin (chosen by CV) → support vector classifier → kernels for non-separable data |
| T7 | [What is ML / unsupervised](https://youtu.be/ukzFI9rgwfU) (Simplilearn) and a [hierarchical clustering video](https://youtu.be/EUQY3hL38cw) | Unsupervised learning and agglomerative vs divisive clustering |
| T8 | [EM algorithm: how it works](https://youtu.be/REypj2sy_5U) (Victor Lavrenko) | The red/blue "purple points" example: E-step responsibilities, M-step weighted means and variances |
| T9 | [PCA](https://youtu.be/g-Hb26agBFg) (Luis Serrano) | Projection onto the direction of maximum spread; covariance matrix; eigenvectors |
| T10 | [Clustering: SOM](https://youtu.be/K4WuE7zlOZo) (Caltech, Ciro Donalek) and [SOM introduction](https://youtu.be/0qtvb_Nx2tA) | BMU, neighbourhood, map unfolding, visualisation |
| T12 | [21 fairness definitions and their politics](https://youtu.be/jIXIuYdnyyk) (Arvind Narayanan) | Many fairness definitions are mutually incompatible. Choosing one is a value judgement (the COMPAS debate) |
| T12 | [How to argue: philosophical reasoning](https://youtu.be/NKEhdsnKKHs) (Crash Course Philosophy) | Ethics background, optional |
| W1 | [Python ML tutorial](https://youtu.be/7eh4d6sabA0) (Mosh) and the [ML Mastery step-by-step](https://machinelearningmastery.com/machine-learning-in-python-step-by-step/) | The end-to-end workflow |
| W3 | [DBSCAN Part 1](https://youtu.be/sKRUfsc8zp4) and [Part 2](https://youtu.be/6jl9KkmgDIw) | Core, border and noise; density reachability; parameter choice |

### Practice: readings

**MCQ 1.** According to Guyon and Elisseeff, which statement is true? (a) A variable useless on its own is always useless (b) Two variables useless by themselves can be useful together (c) Filters always beat wrappers (d) Correlated variables are always fully redundant

- Answer

  (b). The XOR-type example. They also show that highly (but not perfectly) correlated variables can still add information.

**MCQ 2.** Which hierarchical linkage, described in Tan et al. §8.3, merges the pair of clusters that gives the smallest increase in SSE? (a) Single (b) Complete (c) Ward (d) Centroid

- Answer

  (c).

**MCQ 3.** In Aamodt and Plaza's terms, a CBR system that stores rich cases and adapts their solutions is: (a) exemplar-based (b) case-based reasoning proper (c) analogy-based (d) memory-based

- Answer

  (b). Analogy-based reasoning works across domains.

**Open 1.** Summarise Corbett-Davies and Goel's view of the three fairness definitions and their recommendation.

- Answer

  Anti-classification (do not use protected attributes) can make decisions worse, even for the protected group, when those attributes carry legitimate predictive information. Classification parity (equal error rates) is driven by differences in base rates. Because of inframarginality, equal error rates can require treating similar-risk people differently, and parity is generally incompatible with calibration. Calibration is necessary but not sufficient. Their recommendation is to estimate calibrated risk scores as accurately as possible, apply the same threshold to everyone, and carefully check for biased labels, measurement error and unrepresentative samples.
