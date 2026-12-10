# Model Evaluation (Theory 4): Study Notes

Oct 19, 2026 · @Arnau

## 1. Introduction to model evaluation

This lecture (Theory 4 of *Introduction to Machine Learning*, MSc in Artificial Intelligence, University of Barcelona, Dr. Maria Salamó Llorente) belongs to the supervised learning block of the course, in the part on overfitting and model selection. Its question is deceptively simple: once a model has been learned, how do we know whether it is any good? The lecture answers in five steps: why and how we evaluate (this section), the **metrics** used to measure performance, the **techniques** used to estimate it reliably, the phenomena of **overfitting and underfitting**, and a closing **case study** on rockfall detection.

### 1.1 Why evaluate a model?

The lecture gives two reasons. The first is **to know how well the model works**. The result has to be reported; scientific or business decisions are made on the basis of it; and above all it answers the practical question of whether the model can be used in real life. The second reason is **to compare models**: to choose which of several candidate models is best, and to tune the parameters of a given model, since each setting of the parameters produces a slightly different model that must be compared with the others.

### 1.2 Evaluation versus selection

The slides separate two closely related notions.

**Model evaluation** is the process of assessing a property or properties of a model. It is often valuable to assess the efficacy of a model that has been learned, and such an assessment is frequently *relative*: the aim is to decide which of several alternative models is best suited to a specific application. Evaluation has two ingredients, the **evaluation metrics**, which say *what* is measured, and the **evaluation techniques**, which say *how* the measurement is obtained from data.

**Model selection** is the process of choosing among many candidate models for a predictive modeling problem. The slides name two families of tools for it: **probabilistic measures** and **resampling methods**. Evaluation therefore comes first, and selection uses evaluation to pick a winner.

On the side of metrics, the slides state that there are many evaluation metrics by which a model may be assessed, and group them into measures relating to **predictive efficacy** and metrics based on **ROC analysis**. Both are developed in section 2.

### 1.3 Why we cannot simply test on the training data

The key conceptual point of the introduction is about techniques. A learning algorithm must **interpolate** appropriate predictions for regions of the instance space that are *not* included in the training data. A model is useful only if it predicts well for new cases, not if it merely reproduces the examples it was built from. Evaluation techniques are therefore designed to give **more reliable estimates of the accuracy** of the models learned by an algorithm than would be obtained by assessing them on the training data. The reason is that a model has been fitted to the training data, so its performance there is optimistic; this idea returns in section 4 as overfitting.

## 2. Evaluation metrics

A metric turns the behavior of a model on a data set into numbers. For classification, almost every metric is built from one object, the confusion matrix.

### 2.1 The confusion matrix

The slides introduce the **confusion matrix** with the question "how can we understand what types of mistakes a learned model makes?". It is a table that counts, for every pair (true class, predicted class), how many instances fell into that pair. The first example has three classes (cat, dog, rabbit) and is drawn with the true label on the vertical axis and the predicted label on the horizontal axis. The three true cats were all predicted as dog (row cat: 0, 3, 0), the single dog was correctly predicted (0, 1, 0), and the two rabbits were correctly predicted (0, 0, 2). Correct predictions lie on the diagonal; everything off the diagonal is a mistake, and its position says *which* mistake. Here the matrix reveals that the model never recognizes cats and systematically confuses them with dogs, something a single accuracy figure (3 of 6 correct) would not show.

For **two-class problems** the matrix has four cells. One class is called positive (1) and the other negative (0):

|  | Actually positive | Actually negative |
| --- | --- | --- |
| **Predicted positive** | True positives (TP) | False positives (FP) |
| **Predicted negative** | False negatives (FN) | True negatives (TN) |

A **true positive** is a positive instance predicted positive; a **false positive** is a negative instance wrongly predicted positive (a false alarm); a **false negative** is a positive instance that was missed; and a **true negative** is a negative instance correctly predicted negative. A caution on conventions: the slide above puts the predictions in the rows and the true classes in the columns, whereas another table on the slides, and the cat/dog plot, put the true classes in the rows. The cell contents are the same; only the orientation differs, so always check the axis labels before reading a matrix. The two-class example on the slides has true cats predicted as cat 49 times and as dog once, and true dogs predicted as cat twice and as dog 48 times.

### 2.2 Accuracy and its limits

The simplest summary is **accuracy**, the fraction of all predictions that are correct, and its complement the **error rate**:

```latex
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}, \qquad ErrorRate = 1 - Accuracy
```

In the cat/dog example (taking either class as the positive one) accuracy is (49 + 48) / 100 = 97%. Accuracy is easy to understand but the slides explain why it is often not an adequate measure, for three reasons:

- **Class skew.** If 97% of the instances are negative, a classifier that always answers "negative" already scores 97%, so a 98% accuracy is hardly an achievement. The slides ask exactly this: is 98% accuracy good if 97% of the instances are negative?
- **Differential misclassification costs.** Errors are not equally costly. In a medical domain, a false positive results in an extraneous test, but a false negative results in a failure to treat a disease, so getting a positive wrong costs more than getting a negative wrong. Accuracy treats both errors alike.
- **Interest in high-confidence predictions.** Sometimes we only care about a subset of the predictions, the ones the model is most sure of, rather than about all of them.

### 2.3 Precision, recall and related metrics

The lecture therefore introduces metrics for evaluating *binary* classification that look at the two kinds of error separately. Many names exist for closely related quantities: precision, recall, sensitivity, specificity, true positive rate, true negative rate, positive predictive value (PPV), negative predictive value (NPV), type I error and type II error. They are all ratios of cells of the confusion matrix:

```latex
Precision = \frac{TP}{TP + FP}, \qquad Recall = \frac{TP}{TP + FN}
```

```latex
TP\ Rate = \frac{TP}{TP + FN}, \qquad FP\ Rate = \frac{FP}{FP + TN}
```

**Precision** answers "what percent of our (positive) predictions are accurate?": among the instances predicted positive, the fraction that really are. **Recall** answers "how many of the accurate predictions did we capture?", more precisely, among the instances that really are positive, the fraction the model found. Recall and the **true positive rate** are the same quantity. The **false positive rate** is the fraction of real negatives wrongly flagged positive.

The slide with the diagnostic-test table connects this vocabulary. The "condition" (as determined by a **gold standard**) is the true class and the "test outcome" is the prediction. **Sensitivity** is TP divided by the number of condition-positive cases, which is again recall; **specificity** is TN divided by the number of condition-negative cases. Positive predictive value is TP divided by the number of positive test outcomes, which is precision, and negative predictive value is TN divided by the number of negative test outcomes. A **type I error** is a false positive and a **type II error** is a false negative. The slides note that specificity/sensitivity are very similar to precision/recall and are often used in medicine, and that even the diagram is not complete (it lacks precision and recall, given on the next slide). For example, for the cat/dog matrix with cat as the positive class, precision is 49/51 ≈ 0.96 and recall is 49/50 = 0.98 (a worked illustration added here).

Because precision and recall pull in different directions, a model can be improved on one at the expense of the other. The **F1 score** combines them in a single number, "good for ranking/sorting" models. It is the harmonic mean of precision and recall, and is only high when both are high. The general **F-measure** adds a parameter β that sets how much recall matters relative to precision; β = 1 is the usual choice and gives F1:

```latex
F_1 = 2\cdot\frac{precision \cdot recall}{precision + recall}, \qquad F\text{-}measure = \frac{(1+\beta)^2 \cdot TP}{\beta^2 \cdot TP + FP + FN}
```

The slides write the F-measure with (1 + β)² in the numerator; this form agrees with F1 when β = 1, so the two formulas are consistent for the usual case (the more common textbook formula for general β is slightly different, so check the convention before using other values; this remark is supplementary).

Finally, **precision at N** asks how many accurate examples are captured among the top N ranked examples. It is often used in information (document) retrieval, where a system returns a ranked list and only the first results matter.

### 2.4 Curves: evaluating at all confidence levels

Many classifiers do not just output a class, but a *confidence* that an instance is positive. Turning that confidence into a yes/no decision requires a **threshold**, and each threshold gives a different confusion matrix. Two curves summarize the behavior over all thresholds.

A **precision/recall (PR) curve** plots precision against recall (the TP rate) as the confidence threshold is varied. Raising the threshold returns fewer, more certain positives (high precision, low recall); lowering it captures more positives at the cost of more false alarms. The slides' figure shows precision falling as recall increases, from near 1.0 at low recall down to a floor at recall 1.0. That floor, the *default precision*, is determined by the fraction of instances that are positive (a classifier that labels everything positive has recall 1 and precision equal to that fraction). The ideal point is at the top right, precision and recall both equal to 1.

A **Receiver Operating Characteristic (ROC) curve** plots the TP rate against the FP rate as the same threshold is varied. The ideal point is the top-left corner (all positives found, no false alarms), and the diagonal is the expected curve for random guessing. In the slides' comparison, two algorithms (Alg 1 and Alg 2) cross each other: different methods can work better in different parts of ROC space, which depends on the cost of false positives versus false negatives. The second figure compares three classifiers, labelled worthless (the diagonal), good and excellent; the closer a curve hugs the top-left corner, the better the classifier.

The lecture makes several comments on the two types of curve. **Both** allow predictive performance to be assessed at various levels of confidence, assume binary classification tasks, and are sometimes summarized by the **area under the curve**. **ROC curves** are insensitive to changes in class distribution (the curve does not change if the proportion of positive and negative instances in the test set is varied, because TP rate and FP rate are each computed within one class), and they can identify optimal classification thresholds for tasks with differential misclassification costs. **Precision/recall curves** show the fraction of predictions that are false positives and are well suited for tasks with lots of negative instances, where a few false positives out of a very large number of negatives would barely move the FP rate but would hurt precision noticeably (the explanation is supplementary).

## 3. Evaluation techniques

Metrics say what to measure; evaluation techniques say on which data and by which procedure to measure it. The lecture opens with what it calls the basic rule of model validation: **do not test your model on data it has been trained with**. Everything in this section is a way of obeying that rule while still using the available data as efficiently as possible.

### 3.1 Testing on realistic data, and the problem of bias

The ideal evaluation uses data from the real-life use case in which the model will eventually operate. Often this is impossible and one can only evaluate on simulated data, and testing on a biased dataset can lead to an inaccurate estimate of performance (the slide's cartoon caption, "I thought our results were better", captures the disappointment that follows). The slides therefore distinguish two kinds of data. **Unbiased data** represents the diversity of the target distribution on which predictions will be made; in other words, it is a random, representative sample, which is the good scenario. **Biased data** does not accurately reflect the target population. The slides' example is asking only people with glasses whom they will vote for instead of a random sample of the population. Training on biased data can lead to inaccuracies, although there are methods to correct bias (not detailed in the lecture).

### 3.2 The holdout method

The simplest evaluation strategy is to simulate exploitation data. The available dataset D is divided into two disjoint sets:

```latex
D = D_{train} \cup D_{test}
```

D\_train is used to learn the model (training), D\_test is used to compute the performance of the method (evaluation), and finally the model is applied to new data and one hopes that it predicts correctly (exploitation). The slides call this the naive approach: a labelled dataset is split into a training set, which feeds the learning method to produce a learned model, and a test set, which is passed through that model to obtain an accuracy estimate. Because the test examples played no role in learning, the estimate is an honest simulation of what happens on unseen data.

Two considerations apply. First, can the data be split randomly? If not, the split may cause underfitting (the slides refer back to a concept discussed earlier in the course), and in general the test and training sets should be interchangeable, differing only in size. Second, is there enough data? The slides ask whether one could tell if a car is American or Japanese from only 50 examples, and whether a test set carved out of so few examples would be big enough to report model performance accurately.

### 3.3 The three-way split: training, validation and test

When the learning process itself has choices to make (which model family, which hyperparameters), those choices must also be evaluated on data. If they were evaluated on the test set, the test set would become part of the training process and the final accuracy estimate would be optimistic. The solution is the **three-way split**: the training data is partitioned further into a training set and a **validation set**. Several candidate models are learned on the training set, the validation set is used to select the best of them, and only the selected model is evaluated, once, on the untouched test set. In the slide's diagram the learning process (learn models, then select model) sits entirely inside the box that receives the training data, while the test set is kept outside it. This is the link with the model-selection idea of section 1.2.

The slides give typical proportions: the training set usually takes 60 to 80 percent of the data, the test set 20 to 30 percent, and the validation set often 20 percent. Two examples are given: a three-way split with 60 percent training, 20 percent validation (labelled CV in the slide) and 20 percent test, or a two-way split with 70 percent training and 30 percent test.

The split should not always be random. When **time** matters, the test data must come after the training data: the slide asks whether July 2011 stock prices can be used to predict April 2011 prices, the implied answer being no, because that would let the model use the future to explain the past. Some datasets are also affected by **seasonality**. The slide shows monthly sales over 24 months and asks "Is it a good test set?". The chart itself is not legible enough to read exact values, but the point of the question is that a test set covering only some months (for instance only the high-season ones) will not represent the whole yearly cycle, so its accuracy estimate would be misleading (this reading is a supplementary interpretation of the slide's question).

### 3.4 Cross-validation

**Cross-validation** is a popular method for validating models. It is used often when a holdout plan is difficult to design or was not designed at the beginning, and when the dataset is small and one wants to use all the data for good model training rather than set part of it aside.

The procedure for **L-fold cross-validation** is as follows. The labelled dataset is partitioned into L subsamples (folds) D\_1, ..., D\_L. For each i from 1 to L, the model is trained on the union of all folds except the i-th, and evaluated on the held-out fold D\_i, giving an evaluation score e\_val(D\_i). Every example is therefore used for testing exactly once and for training L-1 times. The overall estimate is the sum of the L per-fold results:

```latex
D_{train} = \bigcup_{j \neq i} D_j, \qquad D_{val} = D_i, \qquad E_{val} = \sum_{i=1}^{L} e_{val}(D_i)
```

Here e\_val(D\_i) is the performance on fold i and E\_val is the total. If L equals the number of examples N, each fold has a single example and the process is called **leave-one-out**; otherwise it is called L-fold cross-validation.

The slides illustrate it with five subsamples s1 to s5: in iteration 1 the model is trained on s2 to s5 and tested on s1, in iteration 2 trained on s1, s3, s4, s5 and tested on s2, and so on. In the worked example with 100 instances and five folds of 20, the numbers of correct predictions are 11/20, 17/20, 16/20, 13/20 and 16/20. Summing them gives 11 + 17 + 16 + 13 + 16 = 73 correct out of 100, so the cross-validated accuracy is 73/100 = 73%. (Because the folds are of equal size, this equals the mean of the five fold accuracies.)

**How many folds?** The common choice is 5-fold or 10-fold cross-validation (the slides jokingly add that this is probably because these numbers sound nice). For large datasets even 3-fold is quite accurate, whereas for smaller datasets a bigger L is preferred; leave-one-out is used for the smallest datasets. The later slide on variants adds that k is a design choice with no universal best value: sample size, computation, dependence between observations and the variance of the estimator should all be considered. Leave-one-out has low bias in the size of the training set but can have high variance and high cost, since it requires n trainings.

The slides list several variants for situations where plain random folds are inadequate.

| Variant | What it does |
| --- | --- |
| Stratified k-fold | Preserves approximately the class proportions within each fold. |
| Grouped CV | Keeps all records from one subject, patient, device or site in the same fold. |
| Blocked or rolling CV | Respects temporal order, for use when future observations must not inform the past. |
| Repeated k-fold | Repeats the procedure with different random partitions, reducing the dependence on one random partition at additional computational cost. |
| Leave-one-out (LOOCV) | Uses n folds; low bias but high variance and cost. |

### 3.5 Cross-validation pitfalls

Cross-validation is easy to misuse. The slides list five pitfalls. **Leakage** occurs when any information from the validation fold enters fitting, feature engineering or tuning. A closely related case is **preprocessing outside CV**: scaling, imputation, feature selection and target encoding must be fit inside each training fold, never on the full dataset before splitting. **Repeated peeking** means that choosing a model after many CV experiments makes the reported CV score optimistic, because the score has effectively been used for selection. **Dependence** refers to random folds leaking information across people, sites, devices, duplicates or time, which is why grouped and blocked variants exist. Finally, **class imbalance** can leave a fold with too few positive cases for stable estimates, so stratification and reporting of uncertainty are recommended.

### 3.6 Imbalanced data

The lecture then devotes a block to imbalance, which the slides describe as "everywhere". The slide titles name several facets: between-class imbalance, within-class imbalance, intrinsic and extrinsic imbalance, relativity and rarity, and the combination of imbalance with small sample size. The slides do not define these terms further, and the figure on data complexity is not readable enough to describe, so they are only listed here. The motivating question is: can we build a classifier that can find the needles in the haystack, for example short people (class 1) against tall people (class 2) when one class is much rarer?

In many problems classes have very unequal frequency: cancer diagnosis (99 percent healthy, 1 percent disease), e-commerce (90 percent do not buy, 10 percent buy), or security (more than 99.99 percent of Americans are not terrorists). The same happens with multiple classes, and it creates problems for both training and evaluating a model.

The evaluation problem is the **trivial classifier**. If 99 percent of people do not have cancer, a classifier that simply predicts that nobody has cancer is right 99 percent of the time, yet it is useless since it never finds a patient. The opposite scenario is just as instructive: if the classifier makes only a 1 percent mistake on healthy patients and finds all cancer patients, then roughly 50 percent of the people that it tells have cancer are actually healthy. (Check with 1,000 people: 10 sick and 990 healthy; 1 percent of 990 is about 10 false positives against 10 true positives, so precision is about 10/20 = 50 percent.) Accuracy hides this entirely, which is why section 2 introduced precision, recall and the curves.

The slides name three families of solutions: sampling methods, cost-sensitive methods, and kernel and active-learning methods. Only the first is covered; the rest is out of scope, with the survey by H. He and E. A. Garcia ("Learning from Imbalanced Data", IEEE TKDE, 2009) given as optional reading.

### 3.7 Sampling methods and reweighting

Sampling methods modify the data distribution so that a balanced dataset is created. The slides stress an important rule: learning is often done on balanced classes, but the **final results must be estimated on an imbalanced held-out test set**, because that is what the real data looks like. Balancing only the training data keeps the evaluation honest.

Two directions exist. Treating the majority class means **undersampling**: down-sample, i.e. randomly choose a subset of the majority class, or use the bootstrap (repeated down-sampling with replacement). Treating the minority class means **oversampling**: up-sample the small class by repeating minority points, or use the **Synthetic Minority Oversampling Technique (SMOTE)**, which generates new synthetic minority examples (the slides name the technique but do not describe how it generates them), or assign larger weights to the minority samples.

The formal description of random sampling uses S for the training set, S\_min and S\_maj for the sets of minority and majority samples, and E for the set of generated samples. In **random oversampling** the minority class is expanded: the new minority set has size |S\_min| + |E|, and the new training set |S\_min| + |S\_maj| + |E|. Its drawback is overfitting due to multiple tied (duplicated) instances. In **random undersampling** the majority class is shrunk: the new majority set has size |S\_maj| - |E| and the new training set |S\_min| + |S\_maj| - |E|, at the cost of losing important concepts.

**Reweighting** avoids changing the data. Larger weights are assigned to samples from the smaller class. A commonly used scheme is linear in class size:

```latex
w_c = \frac{n}{n_c}, \qquad n = \sum_c n_c
```

where n\_c is the number of examples in class c and n is the total sample size. A class with few examples gets a large weight, so that each class contributes comparably to the training objective. For instance, with 990 healthy and 10 sick examples the weights would be 1000/990 (about 1.01) and 1000/10 = 100 (a supplementary numerical illustration).

## 4. Overfitting and underfitting

### 4.1 Which model is better?

The slides motivate the topic with a figure of data points fitted by two models. The **blue** model is a wiggly curve that passes through every training point, so it has zero training error. The **black** model is a simple line that misses some points and therefore has error on the training set. The question is which is better. Evaluation as discussed above gives the answer: the blue curve fits the training data perfectly but oscillates between and beyond the points, so it will almost certainly predict new points badly, whereas the black line captures the overall trend. Training error alone is therefore not a reliable guide to quality.

### 4.2 Overfitting (high variance)

A model **overfits** the training data when it describes features that arise from noise or variance in the data, rather than from the underlying distribution from which the data were drawn. Overfitting usually leads to a loss of accuracy on out-of-sample data. The model memorizes the training data, so it cannot generalize well to new data: it has a low training error and a high test error. The slides tie this to **variance**, the error caused by a model being too sensitive to the particular training data it saw. In the slides' example figure, a straight line and a curved (polynomial) model are fitted to a small sample of random points drawn from a distribution for which the linear model is the better fit; the curve bends to follow individual points, which is precisely fitting noise. The earlier figure carries the same message: the model has no error but does not seem to represent the data well.

The slides give two causes. The first is **too much model complexity**, typically too many features. The second is **too little data or not enough data diversity**: the more data available, the more complex a model one can afford, and redundant data adds no information and so does not improve the model. Approaches listed to avoid overfitting include using low-variance learners, the minimum description length technique, pruning, regularization and stopping criteria (the slides name these without detailing most of them).

### 4.3 Underfitting (high bias)

In **underfitting**, both the training error and the test error are high. This is linked to **bias**, the error caused by a model being too simple and making overly strong assumptions. "Too simple" can mean too few features, or features used in a way that is not complex enough. The slides give two examples: predicting whether an email is spam using only the word "free" (probably not enough, more words are needed) and predicting housing prices using only the year of construction (more features such as size, location and number of windows are needed). A straight line fitted to clearly curved data is the typical graphical picture.

### 4.4 The bias-variance trade-off

The slides plot error rate against model complexity (capacity) with three curves. The **bias** curve falls as capacity grows, because a more flexible model can represent the true pattern; the **variance** curve rises, because a more flexible model is more sensitive to the particular training sample; and the **generalization error** curve, which combines them, is U-shaped. A dashed vertical line marks the **optimal capacity**, where generalization error is lowest; to its left is the **underfitting zone** (bias dominates) and to its right the **overfitting zone** (variance dominates). Choosing a model is therefore a trade-off: reducing bias by adding complexity increases variance and vice versa. An external blog post on the bias-variance trade-off is given as optional reading.

### 4.5 Addressing overfitting

The slides list three remedies. **More data** helps, a problem that the course keeps meeting. **Reducing the number of features or the dimension** can be done by selecting which features to keep, by reducing dimension, or by selecting which model to use. And **regularization** ("putting the brakes").

**Regularization** plays a key role in many machine learning algorithms. Fitting the training data exactly is generally undesirable because it fits the noise in the training examples and is doomed to predict poorly on unseen data; a simple model that fits the training data well is more likely to capture the regularities and generalize. A **regularizer** is a term that quantifies the complexity of a model. Several regularizers exist, with different statistical and computational properties, and there is no universally best one: the approach must be chosen depending on the dataset.

The slides' figures show a free fit versus a restrained fit: an unrestricted high-degree polynomial (blue) swings wildly between a few data points, while the regularized fit (green) stays close to the smooth target (red). A second figure shows four fits for increasing penalty strength lambda = 0, 0.5, 10 and 1000: with lambda = 0 the curve is wild, intermediate values smooth it, and with a very large lambda the curve flattens almost into a horizontal line, which is too simple (an underfitting case). Strength of regularization is therefore itself a bias-variance dial.

Formally, given data (x\_1, y\_1), ..., (x\_n, y\_n) and a hypothesis space H of functions f, the regularized estimate is

```latex
f^{*} = \arg\min_{f \in \mathcal{H}} \; \frac{1}{n} \sum_{i} \mathcal{L}\big(f(x_i), y_i\big) + \Omega(f)
```

where L is the loss on each example and Omega(f) is the complexity penalty. The slide summarizes it as **fit to data plus complexity penalty**, an expression of Occam's razor (simpler hypotheses are better): regularization encodes a notion of complexity to be minimized. (The slides do not show how lambda enters the formula; in the figures it is the weight of the penalty, which is the usual convention and is stated here as a supplementary reading.)

### 4.6 Learning curves

A **learning curve** plots model error against the number of training examples m. With J\_train the error on the training set and J\_cv the error on a cross-validation set, the same learning procedure is trained on increasing sample sizes and evaluated on a fixed validation protocol. Learning curves answer two questions at once: is the algorithm working correctly, and where is the next improvement likely to come from? In the slide figures a horizontal line marks the desired performance.

The interpretation rests on two things: the error level and the gap between the curves. In **high bias**, J\_train is high (the model struggles even on data it has seen), J\_cv is also high, and the gap is small because both errors are poor. More training data alone usually changes little, so model capacity and features matter most. In **high variance**, J\_train is low (the model fits the training examples) while J\_cv stays much higher, leaving a large gap; more training data usually helps close it, so sample size matters most for variance. A high, persistent error floor can also reflect irreducible noise, and a narrowing gap suggests more data may help.

The slides summarize the use of the curves in three steps: plot both errors against m, read the pattern (high and close suggests bias, a wide gap suggests variance), and choose the lever (change the model for bias, add data for variance). The table gives the patterns and suggested actions.

| Pattern | Diagnosis | Possible next action |
| --- | --- | --- |
| Both losses high and close | High bias or weak features | Increase capacity, improve representation, or revisit labels. |
| Training low, validation high | High variance | Collect diverse data, regularize, simplify, or use augmentation. |
| Validation still decreasing | More data may help | Estimate the marginal value of more representative data. |
| Curves unstable | High estimator variance or dependence | Repeat splits, use grouped or blocked CV, and report uncertainty. |

Two videos (diagnosing bias/variance and learning curves) and chapters 2 and 3 of Alice Zheng's *Evaluating Machine Learning Models* are suggested as further material.

## 5. Case study: rockfall detection

The lecture closes with an applied example in which imbalance, resampling, model selection and evaluation all appear together. It is based on the paper *End-to-End Intelligent Framework for Rockfall Detection* by Zoumpekas, Puig, Salamó, García-Sellés, Blanco Nuñez and Guinau, whose code is public (links on the last slides).

### 5.1 Problem and data

Rockfalls, like landslides, are sudden detachments of rock from a slope that endanger roads and people. The input data come from **LIDAR** (3D laser scanning) of rock walls: a scanner captures a dense **point cloud** of the wall, and repeated scans at different times make it possible to detect changes. Two real sites are used, Degotalls and Castellfollit. The process has six stages shown in the slides: capture of the point cloud, detection of deformations, clustering of the changed points, computation of statistics for each cluster, a heuristic discard of clusters, and finally machine learning to decide which clusters are actual rockfalls (the slides label these stages a) to f) and show them only as pictures, so this description of each stage is brief).

The data are extremely **imbalanced**. In the Degotalls case the figure shows 5,939 negative clusters against 65 positive ones, and in Castellfollit 10,333 negatives against 38 positives (counts as read from the bar charts; the vertical axis is logarithmic). This is exactly the needles-in-a-haystack situation of section 3.6, and a trivial classifier would be right more than 99 percent of the time while finding no rockfalls.

### 5.2 The framework

The intelligent framework takes normalized point-cloud data from a database and passes it through a pipeline. First, **resampler selection** tries several imbalance methods and keeps the best three. Next, for each, **model parameterization and selection** tunes several classifiers (a best configuration per model); then **feature selection** is applied to each model, giving the best pipeline per model; the pipelines are compared and the best intelligent pipeline is chosen, which produces both rockfall forecasts and a ranking of feature importance. This is the three-way logic of section 3.3 applied at every stage: choices are made by validation, and the final results are reported separately.

### 5.3 Results

The resampling table compares many methods (for example cluster centroids, ProWSyn, SMOTE-IPF, SWIM, SMOTE, ADASYN, CCR and others) using an accuracy measure written Acc\_b and the error in percent; the slides do not define Acc\_b (it is presumably a balanced accuracy, which is my interpretation and not stated). In Degotalls the best resamplers are cluster centroids (Acc\_b 0.89), ProWSyn (0.87) and SMOTE-IPF (0.87); in Castellfollit cluster centroids (0.82), ProWSyn (0.71) and CCR (0.70). Later tables show top pipelines after model parameterization and after feature selection; for instance XGB-SMOTE-IPF reaches Acc\_b 0.94 and 0.95 on Degotalls, and about 0.93 to 0.94 on Castellfollit. A feature-importance bar chart for Castellfollit shows a few features dominating (the first bar, apparently the x coordinate, is by far the largest, followed by y, z, number of points and others; the labels are small and read only approximately). A Nemenyi test plot compares the pipelines statistically.

The overall tables show how each step adds value, in terms of Acc\_b: for Degotalls, baseline 0.78, with resampling 0.85, with model parameterization 0.89, and with feature selection 0.91 (the best-case column rises from 0.84 to 0.95); for Castellfollit, baseline 0.56, resampling 0.68, model parameterization 0.79 and feature selection 0.82 (best case from 0.80 to 0.94). The lesson is that handling imbalance, then tuning, then selecting features each improve results, while the baseline's accuracy would have looked deceptively fine without a suitable metric. The last slide shows the resulting detections drawn over the 3D point cloud of the wall.

## 6. Summary and key takeaways

Model evaluation estimates how well a model will perform on new data; it is different from model selection, which chooses between models, although both use the same tools. The metrics derive from the confusion matrix: accuracy is easy but misleading under class skew or unequal costs, so precision, recall, F-measure, sensitivity, specificity, precision at N, and the PR and ROC curves with their AUC give a fuller picture. The golden rule is never to test on training data: use a holdout test set, a three-way split when models must be selected, or cross-validation (with stratified, grouped, blocked or repeated variants as appropriate) when data are scarce, while avoiding leakage, preprocessing outside the folds and repeated peeking. For imbalanced classes, balance the training set by undersampling, oversampling (including SMOTE) or reweighting with w\_c = n / n\_c, but evaluate on an untouched imbalanced test set. Finally, a model can fail by being too simple (underfitting, high bias) or too flexible (overfitting, high variance); the bias-variance trade-off, regularization, more or more diverse data, fewer features and learning curves are the tools for diagnosing and handling it.
