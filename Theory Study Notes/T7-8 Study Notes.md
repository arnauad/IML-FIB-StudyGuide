# Cluster Analysis (Theory 7 and 8): Study Notes

Nov 16, 2026 · @Arnau

## A. Unsupervised learning and cluster analysis (Theory 7)

This part collects the first lecture on the topic (Theory 7, "Introduction to unsupervised learning and Cluster Analysis, Part I"), which sets the ground for the partitional methods of Theory 8 that follow in sections 1 to 6. The lecture's learning objectives are to define a clustering task from unlabeled observations, explain how features and scale affect similarity, distinguish a similarity score from a metric distance, compute hierarchical agglomerative clustering (HAC) merges under different linkages, and interpret a dendrogram and justify a cut.

### A.1 What unsupervised learning is

Supervised learning infers a function from labelled training data; **unsupervised learning** tries to find hidden structure in **unlabeled** data. It has two main goals: **summarization**, obtaining representations that describe an unlabeled dataset, and **understanding**, discovering the key concepts inside the data. Both are hard because the discovery process is biased by context: different answers can be valid depending on the discovery goal or the domain, and there are few criteria to validate the results. The result can be represented as **relational** (hierarchies) or **unstructured** (partitions).

The slides illustrate the breadth of applications with bioinformatics, medicine, market research, social network analysis, natural language processing (document clustering, text mining, concept extraction), image segmentation, educational data mining and climatology. Four are developed:

- **Bioinformatics.** The objective is to extract or recognize patterns that share common characteristics, for instance in sequence analysis (clustering groups homologous sequences into gene families) and genome annotation (gene finding).
- **Medicine.** On PET scans, cluster analysis can differentiate between types of tissue and blood in a three-dimensional image. The actual position does not matter; the voxel intensity is treated as a vector with one dimension for each image taken over time. This allows, for example, accurate measurement of the rate at which a radioactive tracer is delivered to the area of interest without a separate sampling of arterial blood, an intrusive technique that is the most common today.
- **Market research.** The objective is to obtain valuable information about customers and potential customers, which is essential to the success of any business, before starting a new business or when expanding an existing one, to establish whether there is a need for the product or service.
- **Social network analysis.** Clustering may be used to recognize communities within large groups of people.

### A.2 Unsupervised learning approaches

The slides classify the approaches into three families:

| Family | What it does | Techniques listed |
| --- | --- | --- |
| Clustering | Groups objects so that those in the same group (cluster) are more similar, in some sense, to each other than to those in other groups | Connectivity-based (hierarchical clustering), centroid-based (K-Means), distribution-based (mixture models, Expectation Maximization), density models (DBScan, OPTICS), subspace models (biclustering), group models, graph-based models |
| Factor analysis | Describes the variability among observed, correlated variables in terms of a potentially lower number of unobserved variables called factors; blind signal separation using feature extraction for dimensionality reduction | PCA, ICA, non-negative matrix factorization, singular value decomposition |
| Visualization | Study of (interactive) visual representations of abstract data to reinforce human cognition; techniques for exploring similarities and dissimilarities in data | Neural network models (self-organizing maps, adaptive resonance theory) and multi-dimensional scaling (classical, metric, non-metric and generalized) |

The lecture series follows this map: cluster analysis comes first (Theories 7 and 8), then factor analysis and visualization.

### A.3 Cluster analysis: definition and issues

**Cluster analysis** (clustering) is the task of assigning a set of unlabeled objects into groups (clusters) so that objects in the same cluster are very similar, in some sense, to each other and less similar to those of other clusters. It discovers new categories in an unsupervised manner: raw data go through a clustering algorithm and come out as clusters of data. The algorithm attempts to find natural groups of components based on some similarity (the slide's example groups points by their colour). Clustering is the main task of explorative data mining and a common technique of statistical data analysis used in machine learning, pattern recognition, information retrieval, bioinformatics, natural language processing, recommender systems and data mining.

The slides then show that the answer depends on the viewer. A scatter of points is shown and the question is how many clusters there are; the answer is that the same data can reasonably be seen as **two, four or six clusters**, depending on the granularity. A second exercise shows cartoon characters (the Simpsons) that can be grouped by gender (females and males) or by role (the Simpson family, school employees, Homer's friends). The conclusion on the slides is that **clustering is subjective**. This leads to the list of issues for clustering:

- What is a natural grouping among these objects (the definition of "groupness")?
- What makes objects related (the definition of similarity or distance)?
- How are objects represented (vector space, normalization)?
- How many clusters: fixed a priori, or completely data driven?
- Which algorithms: hierarchical or partitional?
- What is the formal foundation and what about convergence?

### A.4 Data preparation

Before clustering, the slides recommend five practices: choose features that express the intended similarity; handle missing values and inspect extreme observations; scale features when their units should have comparable weight; use the same transformations when assigning new observations; and document the choices before interpreting the clusters. The point is that a clustering is only as meaningful as the features and scale that define "similar".

### A.5 Similarity and distance measures

Similarity is hard to define, "but we know it when we see it", and in machine learning it is computed as a **distance**. Similarity scores and distances encode different comparisons, and the representation and the task determine which one is appropriate. The slide on data types matches measures to data: Euclidean or Manhattan distance for numeric magnitudes; cosine similarity for the directions of nonzero vectors; Jaccard comparison for binary sets when shared absence is irrelevant; a suitable comparison for categorical or mixed features. The algorithm must also support the selected dissimilarity.

A proper **distance** is expected to have four properties:

1. **Symmetry**: D(A, B) = D(B, A). Otherwise one could claim that Alex looks like Bob but Bob looks nothing like Alex.
2. **Constancy of self-similarity**: D(A, A) = 0. Otherwise Alex would look more like Bob than Bob does.
3. **Positivity / separation**: D(A, B) = 0 only if A = B. Otherwise there are different objects that you cannot tell apart.
4. **Triangle inequality**: D(A, B) is at most D(A, C) + D(B, C). Otherwise one could claim that Alex is very like Bob, Alex is very like Carl, but Bob is very unlike Carl.

(The slides cite Ontañón, 2020, an overview of distance and similarity functions for structured data, pages 1 to 4.) A measure that satisfies all of them is a **metric**.

The **Minkowski metric** between two objects x and y with p features each is:

```latex
d(x, y) = \left( \sum_{i=1}^{p} |x_i - y_i|^{r} \right)^{1/r}
```

The most common cases are r = 1, the **Manhattan distance** (sum of the absolute differences), r = 2, the **Euclidean distance** (square root of the sum of squared differences) and r tending to infinity, the **"sup" distance** (the largest absolute difference over the features). The slide's example places two points whose coordinates differ by 4 in the horizontal direction and by 3 in the vertical one: the Euclidean distance is 5, the Manhattan distance is 7 and the sup distance is 4.

The **Pearson correlation coefficient** compares two profiles after centering each on its own mean:

```latex
s(x, y) = \frac{\sum_{i=1}^{p} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{p} (x_i - \bar{x})^2 \times \sum_{i=1}^{p} (y_i - \bar{y})^2}}, \qquad |s(x, y)| \le 1
```

The slides summarize the relation between the two similarity scores: **cosine similarity** compares the directions of nonzero vectors, **Pearson correlation** compares centered profiles, the common dissimilarities derived from them are 1 minus cosine and 1 minus correlation, and these are **not generally metric distances** (they can violate the triangle inequality). Zero vectors and constant profiles need explicit handling, since cosine and correlation are not defined for them.

### A.6 Taxonomy of clustering algorithms

**Hierarchical** algorithms organize the examples as a binary tree, with no explicit division into groups, and can be built bottom-up or top-down. **Partitional** algorithms usually start with a random (partial) partitioning and refine it iteratively; K-Means and mixture-model-based clustering are the examples. Hierarchical clustering is developed next, in part B, and partitional clustering in sections 1 to 4.

## B. Hierarchical clustering (Theory 7)

### B.1 Hierarchies and dendrograms

Hierarchical clustering algorithms build a tree-based hierarchical taxonomy, a **dendrogram**, from a set of unlabeled examples. The slide's intuition is a taxonomy of animals: *animal* splits into vertebrate and invertebrate, vertebrates into fish, reptile, amphibian and mammal, invertebrates into worm, insect and crustacean. A hierarchical clustering can also be produced by recursively applying a standard clustering algorithm (which is the idea behind Bisecting K-Means, section 3.1).

A dendrogram decomposes the data objects into several levels of nested partitioning (a tree of clusters) and shows **how clusters are merged**. A clustering of the data objects is obtained by **cutting the dendrogram at the desired level**: each connected component then forms a cluster. The slide on reading dendrograms gives five rules:

- The leaves represent the observations.
- The height of a merge records the linkage value (how dissimilar the merged clusters were).
- A horizontal cut selects a clustering resolution.
- Rotating the branches preserves the same hierarchy (left and right order carries no meaning).
- Large gaps between merge heights suggest candidate cuts, not a unique truth.

### B.2 Agglomerative and divisive approaches

There are two basic approaches. **Agglomerative** (bottom-up) methods start with each example in its own cluster and iteratively combine them into larger and larger clusters. **Divisive** (partitional, top-down) methods start with all examples in a single cluster, consider all possible ways to divide the cluster into two, choose the best division and operate recursively on both sides. The rest of the lecture develops the agglomerative family.

### B.3 The HAC algorithm

The basic **hierarchical agglomerative clustering (HAC)** algorithm is:

1. Compute the similarity matrix between the input data points.
2. Start with all instances in their own cluster.
3. Repeat: among the current clusters, determine the two clusters c\_i and c\_j that are most similar; merge them, replacing c\_i and c\_j with the single cluster c\_i union c\_j; update the similarity matrix.
4. Stop when there is only one cluster.

The key operation is the computation of the similarity **between two clusters**, and different definitions of that similarity lead to different algorithms. Assume a similarity function sim(x, y) between two instances (for example the cosine similarity of document vectors). Four ways to extend it to clusters, each possibly containing several instances, are listed:

| Linkage | Similarity of two clusters is... | Typical behavior |
| --- | --- | --- |
| Single link | that of the two most similar members | Can give "straggly" (long, thin) clusters through the chaining effect; appropriate in some domains, such as clustering islands |
| Complete link | that of the two least similar members | Makes tighter, spherical clusters, which are typically preferable |
| Group average | the average similarity across all pairs in the merged cluster | A compromise between single and complete link |
| Centroid | the cosine similarity of the cluster centroids | Clusters whose centroids are most similar are merged |

In formulas, single link takes the maximum similarity over pairs (x in c\_i, y in c\_j) and complete link takes the minimum:

```latex
\mathrm{sim}(c_i, c_j) = \max_{x \in c_i,\, y \in c_j} \mathrm{sim}(x, y) \ \ \text{(single link)}, \qquad \mathrm{sim}(c_i, c_j) = \min_{x \in c_i,\, y \in c_j} \mathrm{sim}(x, y) \ \ \text{(complete link)}
```

When working with distances instead of similarities the roles of max and min are swapped (single link uses the smallest distance between members, complete link the largest), as in the worked example below. After merging c\_i and c\_j, the similarity of the new cluster to any other cluster c\_k can be updated from the old similarities without looking at the points again:

```latex
\mathrm{sim}((c_i \cup c_j), c_k) = \max(\mathrm{sim}(c_i, c_k), \mathrm{sim}(c_j, c_k)) \ \ \text{(single)}, \qquad \mathrm{sim}((c_i \cup c_j), c_k) = \min(\mathrm{sim}(c_i, c_k), \mathrm{sim}(c_j, c_k)) \ \ \text{(complete)}
```

This update takes constant time, which matters for the complexity.

### B.4 Worked example: single versus complete link

The slides (illustrations by Eric Xing, CMU) use four points a, b, c, d in the plane with the Euclidean distance matrix a-b = 2, a-c = 5, a-d = 6, b-c = 3, b-d = 5 and c-d = 4.

*Single link (distance version: the smallest distance between members).* The closest pair is a and b (distance 2), so they merge at height 2. The distance from {a, b} to c is the smaller of 5 and 3, i.e. 3, and to d the smaller of 6 and 5, i.e. 5; the pair c-d is 4. The smallest is 3, so c joins {a, b} at height 3. The distance from {a, b, c} to d is the smallest of 6, 5 and 4, i.e. 4, so d joins at height 4. Merge heights: 2, 3, 4. The dendrogram is a staircase in which each new point is attached to the growing cluster, which is the chaining effect.

*Complete link (the largest distance between members).* Again a and b merge at height 2. Now the distance from {a, b} to c is the larger of 5 and 3, i.e. 5, and to d the larger of 6 and 5, i.e. 6; the pair c-d is 4, the smallest, so c and d merge at height 4. Finally the distance between {a, b} and {c, d} is the largest of the four cross distances (5, 6, 3 and 5), which is 6. Merge heights: 2, 4, 6. The dendrogram joins two compact pairs, a balanced shape.

The slide "Dendrograms comparison" draws both trees side by side on a height axis from 0 to 6, showing how the same data give different hierarchies depending on the linkage.

### B.5 Group average clustering

**Group average** uses the average similarity across all pairs within the merged cluster to measure the similarity of two clusters, so it lies between single and complete link:

```latex
\mathrm{sim}(c_i, c_j) = \frac{1}{|c_i \cup c_j| \, (|c_i \cup c_j| - 1)} \sum_{x \in (c_i \cup c_j)} \ \sum_{y \in (c_i \cup c_j),\, y \ne x} \mathrm{sim}(x, y)
```

With cosine similarity and vectors normalized to unit length, it can also be computed in constant time by always maintaining the sum of the vectors of each cluster, s(c) = sum of x over x in c:

```latex
\mathrm{sim}(c_i, c_j) = \frac{(s(c_i) + s(c_j)) \cdot (s(c_i) + s(c_j)) - (|c_i| + |c_j|)}{(|c_i| + |c_j|)(|c_i| + |c_j| - 1)}
```

The numerator is the sum of the dot products of all pairs of vectors in the merged cluster, with the |c\_i| + |c\_j| self-products (each equal to 1 for unit vectors) subtracted; the denominator is the number of ordered pairs. This is why group average can be kept efficient.

### B.6 Computational complexity

In the first iteration all HAC methods need the similarity of all pairs of the n instances, which is O(n^2). In each of the following n - 2 merging iterations the similarity between the newly created cluster and all other clusters must be computed. To keep an overall O(n^2) performance, this must be done in constant time per cluster (which the update rules above allow); otherwise the cost is O(n^2 log n) or O(n^3) if done naively. This is the cost that K-Means (section 2.4, linear in the number of points) improves upon.

The reading assignment is Chapter 8 of the course textbook (*Cluster Analysis: basic concepts and algorithms*): pages 487 to 490, Section 8.1 (Overview, 8.1.1 and 8.1.2; 8.1.3 optional) and Section 8.3 (agglomerative hierarchical clustering, all subsections).

## 1. Introduction to partitional clustering

This lecture (Theory 8 of *Introduction to Machine Learning*, MSc in Artificial Intelligence, UPC/UB/URV) is the second part of the cluster-analysis topic. Theory 7 (motivation, similarity measures and hierarchical clustering) is merged into this document as parts A and B, and sections 1 to 6 focus on **partitional clustering**: K-Means, its variant Bisecting K-Means, Fuzzy C-Means and the model-based Expectation Maximization (EM) algorithm. The stated learning objectives are to relate each update rule to its optimization objective, explain initialization and convergence limits, distinguish hard labels, fuzzy grades and posterior probabilities, compute the Fuzzy C-Means and Gaussian-mixture updates, and justify a cluster count using several kinds of evidence.

### 1.1 Recap: two families of clustering algorithms

Hierarchical algorithms organize the examples as a binary tree, with no explicit division into groups, and can be built bottom-up or top-down. **Partitional algorithms** usually start with a random (partial) partitioning and refine it iteratively. The two examples named in the taxonomy are K-Means clustering and mixture-model-based clustering. A cut of a hierarchy also yields a partition, so the difference is not the output but how it is obtained: partitional methods directly optimize one flat partition.

### 1.2 The generic partitional scheme

A partitional method constructs a partition of n objects into a set of k clusters. It is given a set of objects (the training set) and typically the user must provide the number of desired clusters, K. The basic process, shared by the methods of this lecture, is:

1. Randomly choose K instances as seeds, one per cluster.
2. Form initial clusters based on these seeds.
3. Iterate, repeatedly reallocating instances to different clusters to improve the overall clustering.
4. Stop when the clustering converges or after a fixed number of iterations.

The methods differ in what a cluster is (a set of points around a centroid, a fuzzy set, or a probability distribution), what "improve" means (the objective function), and whether an instance belongs to exactly one cluster (**hard** assignment) or to several with different strengths (**soft** assignment).

## 2. The K-Means algorithm

### 2.1 Basis: centroids and distances

K-Means assumes that instances are real-valued vectors. A cluster is represented by its **centroid** (center of gravity, or mean of the points in the cluster c):

```latex
\mu(c) = \frac{1}{|c|} \sum_{x \in c} x
```

The reassignment of instances to clusters is based on the distance to the current cluster centroids. The slides list three options for the distance: the **Euclidean distance (L2 norm)**, the **L1 norm** (sum of absolute differences, the Manhattan distance) and **cosine similarity**, which is turned into a distance by subtracting it from 1. As discussed in the previous lecture, the 1 minus cosine dissimilarity is not generally a metric.

### 2.2 The algorithm

Let d be the distance measure between instances. K-Means proceeds as follows:

1. Decide on a value for k.
2. Select k random instances {s\_1, ..., s\_k} as seeds.
3. **Decide the class membership**: assign each instance x\_i to the cluster c\_j for which d(x\_i, s\_j) is minimal.
4. **Update the seeds** to the centroid of each cluster: s\_j = mu(c\_j).
5. Stop if none of the N instances changed membership (convergence, or another stopping criterion); otherwise go to step 3.

So the algorithm alternates two steps, an **assignment step** (each point goes to its nearest centroid) and an **update step** (each centroid moves to the mean of its points). The slide's example shows a 2-D dataset over four panels: initial centroids are placed, points are colored by the nearest centroid, the centroids move to the middle of their colored points, and the assignment is redone, with some points switching cluster, until nothing changes. (The figure is a sequence of plots; this is a description of its flow.)

### 2.3 Why it works: the objective

The objective of K-Means is to minimize the total sum of squared distances between every point and the centroid of its cluster, written as a goodness measure (SD):

```latex
SD = \sum_{l=1}^{K} \sum_{x_i \in X_l} \lVert x_i - \mu_l \rVert^{2}
```

where X\_l is the set of points assigned to cluster l and mu\_l is its centroid. Each of the two steps cannot increase this quantity: the assignment step gives every point to its closest centroid, and the update step moves each centroid to the point that minimizes the sum of squared distances to its members, which is the mean (this justification is a supplementary reading of the slides' statement that the updates relate to the objective). Since the number of partitions is finite and the objective never increases, the algorithm stops. The slides state two key facts: finding the global optimum is NP-hard, and K-Means is guaranteed to converge to a **local optimum**.

### 2.4 Time complexity

Assume that computing the distance between two instances is O(m), where m is the dimensionality of the vectors. Reassigning clusters needs O(kn) distance computations, i.e. O(knm). Computing the centroids is O(nm), since each instance vector is added once to some centroid. Doing both steps once for I iterations gives O(Iknm). This is linear in all relevant factors (for a fixed number of iterations) and more efficient than the O(n^2) or O(n^3) of hierarchical agglomerative clustering. The strengths slide writes it as O(tkn) with t the number of iterations, noting that normally k and t are much smaller than n.

### 2.5 Strengths and weaknesses

| Strengths | Weaknesses |
| --- | --- |
| Relatively efficient: O(tkn), with k, t much smaller than n. | Applicable only when the mean is defined; what about categorical data? |
| Often terminates at a local optimum; the global optimum may be found with techniques such as simulated annealing or genetic algorithms. | Need to specify k, the number of clusters, in advance. |
|  | Unable to handle noisy data and outliers (an outlier pulls the mean). |
|  | Not suitable to discover clusters with non-convex shapes. |

### 2.6 Seed choice and initialization

The results can vary with the random seed selection, because the algorithm only finds a local optimum. Some seeds give a poor convergence rate or converge to sub-optimal clusterings. The slides recommend three remedies: select good seeds using a heuristic or the results of another method (for example a hierarchical algorithm); try out **multiple starting points**, marked as very important; and initialize with the results of another method.

### 2.7 Variants of K-Means

Several variants of K-Means differ in the selection of the initial k means, in the dissimilarity calculations and in the strategies to calculate cluster means. To handle categorical data the lecture presents **k-modes** (Huang, 1998), which replaces the means of clusters with **modes** (the most frequent value), uses new dissimilarity measures for categorical objects and a frequency-based method to update the modes. The **k-prototype** method handles a mixture of categorical and numerical data.

## 3. Bisecting K-Means and Fuzzy C-Means

### 3.1 Bisecting K-Means

**Bisecting K-Means** is presented as an extension of K-Means towards hierarchical clustering: it builds a hierarchy top-down by repeatedly splitting a cluster into two with the basic K-Means algorithm (k = 2). The procedure starts with a single cluster of all objects and then:

1. Picks a cluster to split.
2. Finds two subclusters using the basic K-Means algorithm (the bisecting step).
3. Repeats step 2 several times (n trials) and takes the split that produces the clustering with the highest overall similarity.
4. Repeats steps 1 to 3 until the desired number of clusters is reached.

The cluster to split can be chosen in different ways: (a) the largest cluster, (b) the most heterogeneous cluster, or (c) the largest cluster that has a predetermined degree of heterogeneity. Repeating the bisecting step and keeping the best split reduces the dependence on a bad random initialization, since each K-Means run is only a local optimum (this last remark is supplementary). The lecture refers to Section 8.2.3 of the course textbook for details.

### 3.2 From crisp to fuzzy clustering

**Hard (crisp) clustering** groups the data into uniquely defined clusters: each data point is assigned to only one cluster. A single label can hide ambiguity near a boundary, and a cut of a hierarchy also produces hard assignments. When clusters are well separated, a crisp classification makes sense. But in many cases clusters are not well separated, and a borderline data point ends up assigned to a cluster in an arbitrary manner.

**Fuzzy set theory** was introduced by Lotfi Zadeh in 1969 to overcome the idea that all things are absolutely true or false: something can be 0.70 true. In fuzzy algebra every element of the universe can belong to any fuzzy set with a **degree of membership** that varies from 0 to 1 and takes real values. In fuzzy clustering each instance belongs to every cluster with some weight, so data points are given partial degrees of membership in multiple nearby clusters. If an element belongs to a fuzzy set with degree mu, it belongs to its complement with degree 1 - mu. The slide's example takes five elements x1 to x5: set A has membership degrees 0.5, 0.8, 0.2, 0.3 and 0.2, and set B has 0.5, 0.2, 0.8, 0.7 and 0.8, which are exactly the complements of A (each pair sums to 1). Linguistic terms such as "much", "more or less" or "less" can be used in fuzzy modelling. The central point is that there is no unique partitioning of the data: a membership value is assigned for each cluster, and sometimes these memberships are then used to decide whether a point belongs to the cluster or not.

Fuzzy C-Means (FCM) assigns a membership grade to each observation-cluster pair, and for each observation the memberships sum to one. The slides warn that the grades depend on the fitted centers and the objective, and that they are **not automatically posterior probabilities**. Choosing the largest grade for each observation produces a hard assignment.

### 3.3 Fuzzy C-Means: inputs and outputs

FCM is useful in fuzzy modelling, for example to identify the fuzzy rules needed to describe a "black box" system from observed vectors of inputs and outputs. Several approximations exist: FCM (Bezdek, 1981), PCM, possibilistic C-means (Krishnapuram and Keller, 1993) and FPCM, fuzzy possibilistic C-means (Pal, Pal and Bezdek, 1997).

The input is an unlabeled dataset X of n points, each a vector of p features. The main output is a **c-partition** of X, a c-by-n matrix U (c is the number of clusters), whose entry in row i and column k is the membership of point k in cluster i; the rows of U are the membership functions of the clusters. An additional output is the set of c vectors V, the **cluster centers**, each in the same p-dimensional space. The slide's illustration uses 188 points with two features and c = 4: the scatter plot shows four colored groups with a center marked in each, and the four rows of U are plotted as membership curves over the 188 points, high for the points of that cluster and low elsewhere.

### 3.4 The objective, the fuzzifier and the updates

FCM minimizes an objective function (performance index) that sums the squared distances of every point to every center, weighted by the membership raised to the power m:

```latex
J_m(U,V) = \sum_{k=1}^{n} \sum_{i=1}^{c} (u_{ik})^{m} \, \lVert x_k - v_i \rVert^{2}, \qquad \sum_{i=1}^{c} u_{ik} = 1 \ \ \forall k
```

The constraint says that the memberships of each point over all clusters sum to one. The exponent m is the **fuzzifier** (degree of fuzzification), and it controls the influence of the membership grades: m = 2 is a common choice but not a universal optimum; a larger m generally gives more diffuse memberships; the limit m tending to 1 favors hard assignments (m = 1 is described as crisp, and the standard update formula requires m > 1); and FCM converges for any m in the open interval from 1 to infinity.

Setting the gradient of the objective to zero gives two update formulas, applied alternately. The center of each cluster is a **weighted center of gravity** of all the points, with weights given by the memberships raised to m:

```latex
v_i = \frac{\sum_{k=1}^{n} (u_{ik})^{m}\, x_k}{\sum_{k=1}^{n} (u_{ik})^{m}}
```

and the membership of point k in cluster i grows as the point is closer to center i than to the other centers:

```latex
u_{ik} = \left( \sum_{j=1}^{c} \left( \frac{\lVert x_k - v_i \rVert}{\lVert x_k - v_j \rVert} \right)^{2/(m-1)} \right)^{-1}
```

(On the slide the two equations are labelled as the result of zeroing the gradient with respect to V and U, which reads swapped: the membership formula comes from optimizing over U with the centers fixed, and the center formula from optimizing over V with the memberships fixed.) Compare with K-Means: with m = 1 and hard 0/1 memberships, the center formula reduces to the ordinary mean.

### 3.5 The FCM algorithm and its settings

Initial choices are: the number of clusters c (with 1 < c < n); a maximum number of iterations T (typically 100); the fuzziness degree m (m = 2 is typical); a termination measure, the change of the centers between iterations, E\_t = the 1-norm of V\_t minus V\_(t-1); and a termination threshold epsilon (typically 0.01). The slide adds that one should choose c and a finite m > 1, set an iteration limit, initialize valid memberships or distinct centers, and state the variable and norm used for the tolerance.

The iterative algorithm uses **alternating optimization**: guess initial cluster centers V\_0; then repeat (t increases by one, compute the membership matrix U\_t, compute the associated cluster centers V\_t) until t reaches T or the change in the centers is at most epsilon; the final U and V are returned. The termination plot shows the change of the centers dropping quickly over the first iterations (from about 0.8 to near 0 within ten iterations; a small bump around iteration 4 is visible), i.e. the error decreases as the iterations advance.

**From fuzzy to crisp.** The slides convert a fuzzy partition to a crisp one by giving each point to the cluster in which its membership is highest. For seven points and c = 3, the membership rows are Cl1 = (0.6, 0.7, 0.3, 0.1, 0.4, 0.2, 0.1), Cl2 = (0.1, 0.1, 0.3, 0.5, 0.1, 0.7, 0.1) and Cl3 = (0.3, 0.2, 0.4, 0.4, 0.5, 0.1, 0.8); each column sums to 1. Taking the largest value in each column gives the crisp clusters Cl1 = {x1, x2}, Cl2 = {x4, x6} and Cl3 = {x3, x5, x7}. Note how x3 (0.3, 0.3, 0.4) and x4 (0.1, 0.5, 0.4) are borderline points that a crisp label would hide.

**Advantages and disadvantages.** FCM is unsupervised and always converges. Its disadvantages are a long computation time, sensitivity to the initial guess (affecting speed and local minima) and sensitivity to noise; one would expect a low or even no membership for outliers, but with memberships summing to one noisy points still get shared membership.

### 3.6 Choosing the number of clusters

To find the optimal number of clusters, the lecture uses a **performance index** P(c) to be minimized over c. It is the difference between two terms: the sum of the within-cluster fluctuations (membership-weighted squared distances of the points to their centers, small for the optimal c) minus the sum of the between-cluster fluctuations (membership-weighted squared distances of the centers to the mean of all feature vectors, big for the optimal c):

```latex
P(c) = \sum_{i=1}^{c} \sum_{k=1}^{n} u_{ik}^{m} \left( \lVert x_k - v_i \rVert^{2} - \lVert v_i - \bar{x} \rVert^{2} \right), \qquad \bar{x} = \frac{1}{n}\sum_{k=1}^{n} x_k
```

In the example, clusterings with c = 2, 3, 4 and 5 are plotted and the performance index, which falls steeply from c = 2 to c = 4 and rises again slightly afterwards, is minimum at c = 4. The learning objective on this topic is to justify a cluster count using several kinds of evidence, so this index is one piece of evidence among others (for example a dendrogram gap in hierarchical clustering). Suggested reading: Cannon, Dave and Bezdek (1986), *Efficient implementation of the fuzzy c-means clustering algorithms*, pages 248 and 249 (Sections I and II).

## 4. Expectation Maximization and mixture models

### 4.1 Soft clustering

Hard clustering assumes that each instance is given a "hard" assignment to exactly one cluster, so it does not allow uncertainty in class membership or for an instance to belong to more than one cluster. **Soft clustering** gives the probability that an instance belongs to each of a set of clusters: each instance is assigned a probability distribution across the discovered categories, and the probabilities of all categories must sum to 1. FCM (section 3) gives membership grades with the same sum-to-one property but without a probabilistic model; the mixture-model approach below makes the probabilities meaningful.

### 4.2 Mixture models

A **mixture** is a weighted sum of component distributions. A Gaussian component has a mean and a covariance, and the **mixing weights** are non-negative and sum to one. Mixture models are a probabilistically grounded way of doing soft clustering: each cluster is a generative model (Gaussian or multinomial) whose parameters, for example the mean and covariance, are unknown. The EM algorithm automatically discovers all the parameters for the K "sources", estimating them from an initialization.

For a **Gaussian mixture model (GMM)**, the density of a point is the weighted sum over the K components:

```latex
p(x) = \sum_{j=1}^{K} \pi_j \, \mathcal{N}(x \mid \mu_j, \Sigma_j), \qquad \pi_j \ge 0, \quad \sum_{j=1}^{K} \pi_j = 1
```

where pi\_j is the mixing weight, mu\_j the mean (location) and Sigma\_j the covariance (spread and orientation) of component j. The slide's schematic shows three bell-shaped components, each scaled by its weight, whose sum is the overall curve. The covariance model determines the geometry of each component, and four options are shown as 2-D density contours: **full** (each component has its own shape and orientation), **diagonal** (axis-aligned ellipses), **tied** (all components share the same shape, size and orientation) and **spherical** (circles with a component-specific radius). The slide adds that a density component need not correspond to a semantic class.

### 4.3 The idea of EM

The EM algorithm was explained and named in a classic 1977 paper by Dempster, Laird and Rubin, who pointed out that the method had been "proposed many times in special circumstances" by earlier authors. EM estimates parameters in incomplete-data or **latent-variable** models; in mixture clustering the component assignments are latent (hidden), while the observed feature values can be fully available. It is typically used to compute **maximum likelihood estimates (MLE)** of the parameters of an underlying distribution from a dataset when the data are incomplete or have missing values. The applications listed are: filling in missing data, discovering the value of latent variables, estimating the parameters of GMMs and of finite mixtures, unsupervised learning of clusters, and semi-supervised classification and clustering.

The **main idea** is to use probabilities instead of distances. The goal is to find the most likely clusters given the data and to determine the probability with which an object belongs to a certain cluster. EM assumes that there are k clusters and, to learn them, determines their parameters (means and standard deviations; for a GMM also covariances and mixing weights). The probability that object x belongs to cluster C is obtained with Bayes' rule:

```latex
Pr(C \mid x) = \frac{Pr(x \mid C)\, Pr(C)}{Pr(x)} = \frac{Pr(x \mid C)\, Pr(C)}{\sum_{C'} Pr(C')\, Pr(x \mid C')}
```

where Pr(C) is the probability that a randomly selected object belongs to cluster C (the prior, i.e. the mixing weight) and Pr(x | C) is the probability of observing x given cluster C. EM is therefore a direct method that assumes k clusters, a probabilistic **soft version of K-Means**: K-Means gives each point wholly to the nearest centroid, while EM gives each point to every component in proportion to Pr(C | x).

### 4.4 The EM algorithm

EM is an iterative method for learning a probabilistic categorization model from unsupervised data. It initially assumes a random assignment of examples to categories and learns an initial probabilistic model by estimating the model parameters from this randomly labelled data. It then iterates two steps until convergence:

- **Expectation (E-step).** Compute Pr(C | x) for each example given the current model, and probabilistically re-label the examples based on these posterior probability estimates (the posterior probabilities are called responsibilities).
- **Maximization (M-step).** Re-estimate the model parameters from the probabilistically re-labelled data, i.e. maximize the expected complete-data log-likelihood.

The procedure repeats using a likelihood tolerance and an iteration limit, and stops when the log-likelihood saturates. The parallel with K-Means is direct: the E-step plays the role of the assignment step (but soft), and the M-step plays the role of the centroid update (re-estimating means, and also covariances and weights).

### 4.5 Worked example: red and blue samples

Suppose we are given two sets of samples, red and blue, drawn from two different normal distributions, and the goal is to find the mean and standard deviation of each group. If the colors were known, one would simply compute them from each group. Now suppose every point is painted purple: we know that each point is really either red or blue, but the actual color is hidden (a latent variable), so we do not know which values to put into the formulas. EM estimates the most likely parameters anyway, by maximum likelihood. The steps are:

1. Start with initial estimates of the mean and standard deviation for the red and blue groups.
2. Check how likely each estimate is to have produced each data point (using the likelihood function).
3. Produce a weighting for each (mean, standard deviation) pair for each data point (Expectation step); these weights "rescale" the data points.
4. Use the formulas to compute new maximum likelihood estimates of each parameter from the rescaled points (Maximization step).
5. Repeat steps 2 to 4 until each parameter estimate has converged or a set number of iterations has been reached.

The plots show the two bell curves evolving over iterations: at first they are broad and poorly placed over the cloud of purple points, and after several iterations they sit on the two groups. The final comparison reported on the slide is:

| Group | True mean | Estimated mean | True std. dev. | Estimated std. dev. |
| --- | --- | --- | --- | --- |
| Red | 2.813 | 2.90 | 0.800 | 0.854 |
| Blue | 6.97 | 6.83 | 2.03 | 2.22 |

The estimates are close to the true values, though not exact, since they come from a finite sample (the slide uses decimal commas). A video on EM is linked in the slides.

## 5. Summary and key takeaways

Clustering looks for groups in unlabelled data, without labels and with no single correct answer, so the result depends on the features, the scale and the similarity measure chosen (Theory 7). Hierarchical clustering builds a dendrogram by merging the two closest clusters step by step, and the linkage (single, complete, group average) decides the shape of the tree: in the four-point example single link merges at heights 2, 3, 4 while complete link merges at 2, 4, 6. Theory 8 then contrasted several partitional families. **K-Means** alternates between assigning each point to its nearest centroid and recomputing each centroid as the mean of its points, minimizing the within-cluster sum of squared errors. It is fast (linear in the number of points, clusters and iterations) but only reaches a local optimum, depends on the seeds, and is therefore run with several restarts; k-modes and k-prototype adapt it to categorical or mixed data, and **Bisecting K-Means** builds a hierarchy by repeatedly splitting one cluster in two. **Fuzzy C-Means** relaxes the hard assignment by giving each point a membership grade in every cluster (grades sum to one), controlled by the fuzzifier m, and the number of clusters can be chosen with a performance index. **EM for Gaussian mixtures** goes one step further by giving the memberships a probabilistic meaning: the E-step computes each component's responsibility for each point, and the M-step re-estimates weights, means and covariances, until the log-likelihood saturates. In short, K-Means is hard and distance-based, FCM is soft and distance-based, and EM is soft and probability-based.
