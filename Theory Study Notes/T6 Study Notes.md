# Feature Selection (Theory 6): Study Notes

Nov 2, 2026 · @Arnau

## 1. Introduction to feature selection

This lecture (Theory 6 of *Introduction to Machine Learning*, MSc in Artificial Intelligence, UPC/UB/URV) is about **feature selection (FS)**: deciding which of the input variables a learning system should use. It first motivates the problem, then organizes the field along three perspectives (how to search, how to evaluate subsets, and the principle used to select), then discusses practical aspects (what the output looks like, how to evaluate it, and its drawbacks), and finally reviews the most representative algorithms.

### 1.1 The problem: where to focus attention

The slides start from a universal problem of intelligent (learning) systems: where to focus their attention. Which aspects of the problem at hand are important or necessary to solve it, and which are not? A learner must be able to discriminate between the relevant and the irrelevant parts of its experience. The problem is made concrete by the fact that high-dimensional data exist for classification, clustering and regression alike. The slide's figure shows very different sources (images, text, DNA sequences) all converted into a **data matrix** whose rows are the observations and whose columns are the variables or features, which is then fed to analysis methods that produce models. Text, for instance, becomes a table of word counts, so the number of columns can be very large.

### 1.2 Why reduce dimensionality?

The slides begin with a deliberate paradox. In theory, reducing the number of features should not be useful: more information means an easier task, and a good model can simply ignore irrelevant features (the slide quotes the saying "in theory, practice and theory are the same, but in practice, they are not"). In practice, lots of inputs mean lots of parameters and a large input space, which brings the **curse of dimensionality** and the risk of overfitting.

The curse of dimensionality is illustrated by a sequence of figures with positive and negative examples. In one dimension (feature x1 between 0 and 1) the same few examples cover the axis reasonably well. Adding a second feature spreads them over a square, and adding a third spreads them over a cube; the same number of points now fills a much smaller fraction of the space, so the examples are far apart. The slides draw the consequences. The number of samples required to achieve the same accuracy grows exponentially with the number of variables, and the number of points in a grid increases exponentially with the dimension. In practice the number of training examples is fixed, so the classifier's performance usually degrades for a large number of features. In high dimension there is never enough data and we are never sure to interpolate. The remedy is to reduce dimensionality: in many cases the information lost by discarding variables is made up for by a more accurate mapping or sampling in the lower-dimensional space.

### 1.3 Definition and benefits

The lecture defines feature selection as a process that chooses an **optimal subset of features according to a certain criterion** (Liu and Motoda, 1998). It is typically a search problem: finding an optimal or suboptimal subset of m features out of the original M features. For a large number of features an exhaustive search over the 2^M possible subsets is infeasible, because each feature can be either in or out of the subset, and doubling happens with every added feature.

The benefits are that excluding irrelevant and redundant features reduces system complexity and processing time, and often improves prediction accuracy. The slides list five reasons why FS is needed: to improve performance (in speed, predictive power and simplicity of the model); to visualize the data for model selection; to reduce dimensionality and remove noise; to reduce the cost of the data; and to reduce the complexity of the resulting model description.

### 1.4 Selection versus projection

Feature selection is one way to reduce dimensionality. The slides place it in a table where methods are classified as unsupervised or supervised (using the outputs or not), linear or nonlinear, and as **selection** (keeping a subset of the original variables) or **projection** (building new variables from them).

| Setting | Type | Linear | Nonlinear |
| --- | --- | --- | --- |
| Unsupervised | Selection | Correlation between inputs | Mutual information between inputs |
| Unsupervised | Projection | Principal Component Analysis | Sammon's mapping, Self-Organized Maps |
| Supervised | Selection | Correlation between inputs and outputs | Mutual information between inputs and outputs; greedy algorithms; genetic algorithms |
| Supervised | Projection | Linear Discriminant Analysis, Partial Least Squares | Projection pursuit |

The distinction matters: a selected feature keeps its original meaning (it is still, say, "age" or "blood pressure"), whereas a projected one is a combination of the originals (this comment is supplementary). The rest of the lecture is about the selection rows, and the greedy and genetic algorithms mentioned in the supervised nonlinear cell reappear in section 4.

## 2. Feature selection perspectives

The lecture organizes any feature selection algorithm along three perspectives: (1) **searching** for the best subset of features, (2) the **criteria** for evaluating different subsets, and (3) the **principle for selecting**, adding, removing or changing features during the search (filter, wrapper or embedded). Every concrete method is a particular combination of choices along these three axes, which is how section 4 classifies the representative algorithms.

### 2.1 The search space

FS can be seen as a search problem in which each state of the search space is a concrete subset of features. A subset is naturally represented as a **binary array** with one element per feature: 1 if the feature is currently selected, 0 if not. With M features there are 2^M such arrays, hence 2^M subsets. The slide draws this as a lattice of states, from the complete set of features on the left to the empty set on the right (each column is a different subset size and filled boxes mark the selected features), with arrows showing which subsets can be reached by adding or removing one feature.

An exhaustive search over subsets of size d out of n features examines the binomial coefficient C(n, d) candidates and keeps the one that performs best according to the criterion function. The number of subsets grows combinatorially, so exhaustive search is impractical; in practice heuristics are used to speed up the search, but they cannot guarantee optimality.

### 2.2 Search directions

The direction says where the search starts and how a subset is updated. The slides give pseudocode for four options, and each follows the same pattern: define an initial subset, choose a strategy to update it, and decide when to stop.

- **Sequential Forward Generation (SFG).** It starts with an empty set S. At each step a criterion picks the best feature among the remaining ones, which is moved from the full set F into S. S grows until it reaches the full set or a stopping criterion is met, such as a threshold on the number m of relevant features (or generating all subsets, in brute-force mode).
- **Sequential Backward Generation (SBG).** It starts with the full set and removes features one at a time. Here the criterion must point out the worst or least important feature. Left to run to the end, the subset contains only one feature, regarded as the most informative of the whole set. As before, different stopping criteria can be used.
- **Bidirectional Generation (BG).** Forward and backward generation run concurrently (forward-backward). The search stops in two cases: when one of the searches finds the best subset of m features before reaching the exact middle of the search space, or when both reach the middle. It takes advantage of both SFG and SBG. A common reading, given on a later slide, is that at each step all additions and removals of one variable are considered and the best result is selected.
- **Random Generation (RG).** Subsets are generated at random. The pseudocode keeps the best subset found so far (S\_best with cardinality C\_best): a random subset S is accepted if it has no more features than the best and it satisfies the evaluation measure, and the search continues until a stopping criterion is met, returning the best subset found so far.

### 2.3 Search strategies

The strategy says how much of the space is explored.

| Strategy | How it works | Guarantee and cost |
| --- | --- | --- |
| Exhaustive | Explores all possible subsets (complexity O(2^M)), possibly restricted by a minimum number m of features and by the direction. | Only exhaustive search can guarantee optimality, but it is impractical for datasets with large M. |
| Heuristic | Uses heuristics to follow a path, in the manner of a depth-first search, between the full and the empty set. The path has at most M steps, so O(M) subsets are generated. | Avoids brute force but will surely find a non-optimal subset; the choice of heuristic is crucial to get close to the optimum quickly. |
| Non-deterministic | A complementary combination of the other two, also known as random search. The next subset is obtained at random at each step, and the quality of the selected features can keep improving as time goes by. | There is no need to wait until the search ends, but we do not know when the optimal set has been reached, only which subset is the best so far. |

### 2.4 Selection criteria

The criterion is the function used to evaluate a subset. The lecture lists five families.

**Information measures** quantify the uncertainty of a receiver when it receives a message. The basic one is **Shannon's entropy**, and from it the **information gain** is derived:

```latex
H = -\sum_i P(c_i)\,\log_2 P(c_i), \qquad IG(A) = I(D) - \sum_{j=1}^{p} \frac{|D_j|}{|D|}\, I(D_j^{A})
```

Here I(D) is the entropy of the class distribution in the data D, and the sum is the average entropy that remains after splitting the data by the p values of attribute A (D\_j is the part of D with the j-th value). The gain is therefore the reduction in uncertainty about the class produced by knowing A. The slide notes that the information gain equals the total entropy for an attribute if for each of its values a unique classification can be made for the result attribute, i.e. the attribute alone fully determines the class.

**Distance measures** are measures of separability, discrimination or divergence; the most typical derive from the distance between the class-conditional density functions. The slide lists distances between feature vectors: Euclidean, city-block (Manhattan), Chebyshev, Minkowski of order m, quadratic (with a positive-definite matrix Q), Canberra and angular separation.

**Dependence measures**, also known as measures of association or correlation, quantify how strongly two variables are associated, so that knowing the value of one tells us about the other. The example is the **Pearson correlation coefficient**:

```latex
\rho(X,Y) = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\left[\sum_i (x_i - \bar{x})^2 \sum_i (y_i - \bar{y})^2\right]^{1/2}}
```

It ranges from -1 to 1 and measures linear association (supplementary comment); a feature strongly correlated with the class is a candidate to keep.

**Consistency measures** attempt to find the minimum number of features that separate the classes as well as the full feature set can, that is, to achieve P(C | FullSet) = P(C | SubSet). An **inconsistency** is defined as two examples with the same inputs (same feature values) but different outputs (classes). The slides add that divergences such as Chernoff, Bhattacharyya, Kullback-Leibler, Kolmogorov, Matusita and Patrick-Fisher are commonly derived from this kind of formula; they are only named.

**Accuracy measures** rely on the classifier or learner itself: among the possible subsets, the one that yields the best predictive accuracy is chosen. The table lists accuracy, error rate (1 - accuracy), chi-squared, information gain computed from the confusion counts, odds ratio and probability ratio, all built from true/false positives and negatives (tp, fp, tn, fn) and the true/false positive rates (tpr, fpr). For example accuracy is (tp + tn)/(tp + tn + fp + fn).

### 2.5 Principle for selecting: filter, wrapper, embedded

Algorithms are generally classified by how the criterion function is used during the search.

1. **Filter**: some feature-evaluation function (uncertainty, distance, dependence or consistency) is used rather than optimizing the classifier's performance. Selection is a stage before learning: a feature selector gets the full training set, tests the subset with a measurement, and loops until the result is satisfactory; only then is the best subset passed to the learning algorithm, which is tested on the testing data to get the predictive accuracy.
2. **Wrapper**: the performance of the classifier is used to evaluate the feature subsets. The diagram is the same, except that the "measuring" box is replaced by the learning algorithm itself, which returns its accuracy to the selector in a loop.
3. **Embedded**: variable selection is performed implicitly in the course of model training. It is similar to a wrapper in that features are chosen for a particular learning algorithm, but here the selection happens during the learning process.

The slides give the strengths of each. **Filters** are usually faster, since measuring uncertainty, distance, dependence or consistency is cheaper than measuring the accuracy of a learning process; they do not rely on a particular learning bias, so the selected features can be used to learn different models with different data-mining techniques; and they can handle larger data, thanks to the simplicity and low time complexity of the measures. **Wrappers** can improve the predictive performance of the particular learner, use internal statistical validation to control overfitting (and can be combined with ensembles and with learners such as Bayesian classifiers or decision trees), and, unlike filters, allow a learning algorithm to fully exploit its bias. **Embedded** methods can take advantage of the available data without splitting the training data into a training and a validation set, and can reach a solution faster by avoiding re-training a predictor for every subset explored.

|  | Filters | Wrappers |
| --- | --- | --- |
| Strengths | Fast: build only one model. Intuitive: identify statistical dependency. | Relevance criterion easy to estimate. Model-aware: identify the optimal subset to build the optimal model. |
| Weaknesses | Relevance criterion hard to estimate. Model-ignorant: the most relevant subset might not be optimal for the subsequent model. | Slow: must build lots of models. Not intuitive: the features for the best model might not actually be the most explanatory variables. |

A summary diagram on the slides puts the three perspectives together: directions (forward, backward, bidirectional, random), strategies (exhaustive, heuristic, non-deterministic), criteria (information, distance, dependence, consistency, accuracy) and principle (filter, wrapper, embedded).

## 3. Aspects of feature selection

### 3.1 Output: feature ranking versus minimum subset

FS methods differ in what they return. **Feature ranking techniques** return a ranked list of features ordered by an evaluation measure, i.e. the relevance of each feature. The univariate ranking algorithm computes a value v\_i = Compute(x\_i, U) for every feature with the measure U and inserts it into a list L, returned in decreasing order of relevance. To perform actual selection the simplest way is to take the first m features, which works whenever the appropriate m is known.

Often, however, the number of relevant features is a parameter that the practitioner does not know. A second category, **minimum subset techniques**, focuses on obtaining the smallest possible subset without ordering the features. The pseudocode generates candidate subsets S\_k and replaces the current subset S whenever the candidate is legitimate (it satisfies the measure U) and has fewer features. The consequence is that all features in the returned subset are treated alike: whatever is relevant is inside, and whatever is outside is irrelevant (the slide's wording is that whatever is relevant within the subset is otherwise irrelevant, which I read this way).

### 3.2 Evaluation of feature selection

The slides name three goals. **Inferability**: for predictive tasks, improving the prediction of unseen examples with respect to using the raw training data directly. **Interpretability**: raw data are incomprehensible to humans, so FS helps produce a more understandable structure that explains the behavior of the data. **Data reduction**: it is simpler and more efficient to handle data of lower dimension. From these goals several assessment measures are derived: accuracy, complexity, number of features selected, speed of the FS method and generality of the selected features.

### 3.3 Drawbacks

The slides warn of four limitations. The subsets obtained by many FS models depend strongly on the training set size. It is not true that a high-dimensional input can always be reduced to a small subset, because the target may truly be related to many input features, and removing any of them will seriously affect learning performance. A backward removal strategy is very slow on large-scale datasets, because in the first stages it has to take decisions based on huge quantities of data. And in some cases the FS outcome is still a relatively large number of relevant features, which can even inhibit the use of complex learning methods.

## 4. Most representative feature selection methods

Three components categorize the combinations of the earlier perspectives: the search direction, the search strategy and the evaluation measure. The slides number the combinations C1 to C18 and group them by search strategy, giving a representative algorithm for several of them (the table that maps each number to the exact direction and measure is not reproduced in the readable slide text, so only the assignments stated on the slides are listed).

| Group | Combinations | Idea | Representative methods |
| --- | --- | --- | --- |
| Exhaustive | C1-C6 (six) | Cover the whole search space. | Best First Search (BFS) C1, Focus C2, Beam Search C3, Branch and Bound (BB) C4, Automatic Branch and Bound (ABB) C5 |
| Heuristic | C7-C15 (nine) | Do not expect to find an optimal subset, but obtain a rapid solution. | SetCover C8, Wrapper Sequential Forward Selection C9, MIFS C10, use of a data-mining algorithm for FS C12, heuristic search inside each sub-search space C13-C15 |
| Non-deterministic | C16-C18 (three) | Add or remove features to and from a subset without a sequential order; Simulated Annealing and Genetic Algorithms are the most common techniques. | LVF C17, LVW C18 |
| Feature weighting | (separate) | Assign each feature a weight according to its estimated relevance for inferring the output; the weights can also be used for selection. | Relief (binary), ReliefF (multiple classes) |

Five algorithms are shown in pseudocode.

**Focus (exhaustive, consistency measure).** For i = 1 to M, it examines every subset S of size i and checks the inconsistency rate CalU(S, D). It returns the first subset with CalU = 0, i.e. a **minimum subset that is fully consistent**. Because it enumerates subsets by increasing size, the first one found is the smallest, which makes it exhaustive and guaranteed, but expensive for large M.

**MIFS, Mutual Information Feature Selection (heuristic, information measure).** It computes the mutual information I(C, f\_i) between the class C and every feature, selects the feature with the largest value, and then repeatedly picks the remaining feature f that maximizes

```latex
I(C, f) - \beta \sum_{s \in S} I(f, s)
```

until the desired size k is reached. The first term rewards relevance to the class and the second penalizes redundancy with the features already selected; beta is a regulator parameter that balances the two.

**LVF, Las Vegas Filter (non-deterministic, consistency measure).** For a maximum number of tries it generates a random subset S; if S is smaller than the best size so far and its inconsistency rate is below an allowed rate gamma, it becomes the best and the list L of equally good subsets is reinitialized; if it has the same size and is also consistent, it is appended to L. It returns all equivalently good subsets found.

**LVW, Las Vegas Wrapper (non-deterministic, accuracy measure).** It has the same structure as LVF but evaluates each random subset by the estimated accuracy of a learning algorithm LA on it, keeping the subsets with the highest accuracy (and appending those with equal accuracy). LVF is thus the filter version and LVW the wrapper version of the same random search.

**Relief (feature weighting).** All weights start at 0. Repeat m times: randomly select an instance I, find its nearest hit H (nearest instance of the same class) and its nearest miss J (nearest instance of a different class), and for every feature j update

```latex
w(j) \leftarrow w(j) - \frac{dist(j, I, H)^2}{m} + \frac{dist(j, I, J)^2}{m}
```

A feature gains weight when it differs more between an instance and its nearest miss than between the instance and its nearest hit, since a good feature should keep same-class neighbors close and different-class neighbors far. The output is the features whose weight is greater than a relevance threshold tau. ReliefF extends the method to multiple classes.

## 5. Summary and key takeaways

Feature selection chooses a subset of the original features according to a criterion, in order to fight the curse of dimensionality: with a fixed number of examples, adding variables makes the data sparser, the required sample size grows exponentially and performance usually degrades. Removing irrelevant and redundant features reduces complexity, cost and noise, and often improves accuracy and interpretability. Because there are 2^M possible subsets, exhaustive search is only feasible for small M, so practical methods trade optimality for speed.

The lecture's summary lists the elements of any FS method: the direction of the search (forward, backward, bidirectional or random generation), the strategy (exhaustive, heuristic or non-deterministic search), the criteria for evaluating subsets (information, distance, dependency, consistency or accuracy measures) and the principle for selecting (filter, wrapper or embedded algorithms). Filters are fast and model-independent but may pick subsets that are not optimal for the final model; wrappers are model-aware but slow, because they must train many models; embedded methods select features during training. The output can be a ranking of features (needs a known m) or a minimum subset. Representative methods are Focus, MIFS, LVF, LVW and the weighting method Relief. The recommended reading is Guyon and Elisseeff (2003), *An Introduction to Variable and Feature Selection*, JMLR 3: sections 1, 2, 3 and 4.1 are mandatory and the rest is optional.
