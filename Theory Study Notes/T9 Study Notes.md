# Factor Analysis, PCA and ICA (Theory 9): Study Notes

Nov 23, 2026 · @Arnau

## 1. Introduction to factor analysis

This lecture (Theory 9 of *Introduction to Machine Learning*, MSc in Artificial Intelligence, UPC/UB/URV) belongs to the unsupervised-learning block, next to cluster analysis. It covers **factor analysis** in general, then its two best-known members: **Principal Component Analysis (PCA)** and **Independent Component Analysis (ICA)**. All three look for a smaller set of underlying variables that explains a large set of observed ones.

### 1.1 What factor analysis is

Factor analysis (FA) is a statistical method used to describe the variability among observed, correlated variables in terms of a potentially lower number of unobserved variables called **factors**. The idea is that variations in, say, three or four observed variables may mainly reflect the variations of fewer hidden variables. FA searches for such joint variations in response to unobserved **latent variables**, and models the observed variables as **linear combinations of the potential factors, plus error terms**.

The slides open with a famous quotation from Norman Streiner: factor analysis is perhaps the most widely used (and misused) multivariate technique, and few statisticians are neutral about it. Proponents see it as the greatest invention since the double bed, detractors as a useless procedure that can support nearly any desired interpretation; used properly it yields useful information, used blindly it is about as informative as Tarot cards. The method has two main uses: to **explore data for patterns** (and to confirm hypotheses) and to **reduce the number of variables** to a more manageable number. The lecture also mentions Karl Pearson (1857-1936), a mathematician and statistician who invented the correlation coefficient, the chi-square test and Principal Components Analysis (1901).

### 1.2 Latent and observable variables

**Observable variables** are directly observed and measured. **Latent variables** are not directly observed but are inferred from other variables. The slide's example is *quality of life*: it cannot be measured directly, but it can be inferred from observable variables such as wealth, employment, environment, health, education, leisure time and social belonging. The goal of FA is to summarize the patterns of correlations among the observed variables, i.e. to investigate whether a number of variables of interest are linearly related to a smaller number of unobservable factors. The patterns found are used either as a **descriptive** tool (the PCA view) or as an **indication of an underlying theory** (the FA view), and the process amounts to providing an operational definition of a latent construct through a regression equation.

Both FA and PCA are therefore methods of **data reduction**: they take many variables and explain them with a few factors or components. Correlated variables are grouped together and separated from variables with low or no correlation, and the resulting factors are relatively independent of one another.

### 1.3 Dimensionality reduction

FA is an approach to high-dimensional data. A data vector with d components is projected, through a linear or non-linear transformation, onto a lower-dimensional subspace, giving a vector with k components where k is much smaller than d. The slides present this simply as "reduce dimensionality" from x = (x1, ..., xd) to z = (z1, ..., zk).

### 1.4 General steps of a factor analysis

The slides give the workflow as five steps plus a validation stage:

1. Select and measure a set of variables in a given domain.
2. Screen the data and prepare the correlation matrix on which PCA or FA will be run.
3. Extract the factors.
4. Rotate the factors to increase interpretability.
5. Interpret the result.

Further steps are validation and checking the reliability of the measures. A **good factor** is one that makes sense, is easy to interpret, has a simple structure and lacks complex loadings (a loading expresses how strongly an observed variable is tied to a factor; a variable loading heavily on many factors makes the structure hard to read). The term "loading" is explained here as a supplementary clarification; the slides only name it.

### 1.5 Problems and criticisms

The slides list three problems. First, unlike many other analyses, there is no statistical criterion against which to compare the linear combinations: in MANOVA the combinations maximally differentiate groups and in canonical correlation one combination is correlated with another, but in FA nothing equivalent exists. Second, after extraction there is an infinite number of possible rotations, so the final solution involves a choice. Third, FA is frequently used to "save" poorly conceived research.

### 1.6 Types of factor analysis

**Exploratory factor analysis (EFA)** identifies complex interrelationships among items and groups the items that belong to unified concepts. It summarizes data by grouping correlated variables, investigates sets of measured variables related to theoretical constructs, and is usually done near the onset of research. This is the kind of FA and PCA treated in the course. **Confirmatory factor analysis (CFA)** is a more complex approach that tests the hypothesis that items are associated with specific factors; it is used when the factor structure is known or at least theorized, and to test whether a factor structure generalizes to new data.

### 1.7 Applications and summary

The lecture lists four applications: (1) **identification of underlying factors**, clustering variables into homogeneous sets and creating new variables (the factors) that give insight into categories; (2) **screening of variables**, identifying groupings so that one variable can stand for many, which is useful in regression because of collinearity; (3) **summary**, describing many variables with a few factors; and (4) **clustering of objects**, putting objects (for instance people) into categories according to their factor scores. In short, FA reduces the complexity of data and exposes the latent variables beneath the observed ones, which can then be used for further analysis.

## 2. Principal Component Analysis (PCA)

### 2.1 FA versus PCA

PCA and FA are similar because both simplify the structure of a set of variables, but they differ in direction and in goal. In **PCA** the components are calculated as linear combinations of the original variables, and the goal is to account for as much of the *total variance* of the variables as possible. In **FA** the original variables are defined as linear combinations of the factors, and the objective is to explain the *covariances or correlations* among the variables. Put differently, FA is used to understand which constructs underlie the data, while PCA is used to reduce the data into a smaller number of components. The slide's diagram shows this with three items I1, I2, I3: in PCA they feed into a component, in FA a hidden factor produces them. PCA can be seen as the most common form of factor analysis.

### 2.2 What PCA does

Imagine many examples of the same pattern whose data appear clouded, unclear and even redundant. The goal of PCA is to find a new representation (a new basis) that filters the noise and reveals the hidden dynamics. The new variables or dimensions are linear combinations of the original ones, are uncorrelated with one another (orthogonal in the original space), capture as much of the original variance as possible, and are called **principal components**.

Formally, PCA is an orthogonal linear transformation that moves the data to a new coordinate system such that the greatest variance by any projection of the data lies on the first coordinate (the first principal component), the second greatest variance on the second coordinate, and so on. The procedure is: find new axes, decide which are significant, form a new coordinate system from the significant axes, and map the data to that space (compressed data). It can be viewed as a **rotation of the existing axes** to new positions in the space defined by the original variables; the new axes are orthogonal and point along the directions of maximum variability. It is a form of unsupervised learning and a linear projection method. The slide's two-variable plot (original variable A on one axis, B on the other) shows PC1 as the long diagonal direction of the point cloud and PC2 as the perpendicular, short direction; projections along PC1 separate the data most along any single axis.

The components are found one after another. The first is the direction of greatest variability in the data; the second is the next orthogonal (uncorrelated) direction of greatest variability, found after removing all the variability along the first; and so on. Geometrically, the n objects form a cloud of points in a space with one axis per variable (p variables). The centroid of the cloud is the mean of each variable, and the variance of variable i is the average squared deviation of its values around its mean, using the divisor n - 1:

```latex
V_i = \frac{1}{n-1} \sum_{m=1}^{n} (X_{im} - \bar{X}_i)^2
```

To find the first component, data points are treated as vectors; the projection of a vector x onto an axis (direction) u is the dot product u . x. The direction of greatest variability is the one where the average squared projection is largest, i.e. the u that maximizes the expectation of (u . x) squared over all x, after subtracting the mean along each dimension so that the axes are centered at the centroid of the data (done for simplicity). That u is the first principal component.

### 2.3 Background: variance, covariance and the covariance matrix

For two attributes A1 and A2 with n training examples, where the x values are the values of A1 and the y values those of A2, the variance and covariance are:

```latex
\mathrm{var}(A_1) = \frac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{n-1}, \qquad \mathrm{cov}(A_1, A_2) = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{n-1}
```

A positive covariance means both dimensions increase together, a negative covariance means that as one increases the other decreases, and a zero covariance means the dimensions are independent of each other (strictly, uncorrelated; this wording follows the slide). For n attributes the **covariance matrix** is the n-by-n matrix whose entry in row i and column j is the covariance of attribute i with attribute j; the diagonal holds the variances. The slide's example uses two attributes called H and M (the slides do not say what they stand for):

```latex
\begin{pmatrix} \mathrm{var}(H) & \mathrm{cov}(H,M) \\ \mathrm{cov}(M,H) & \mathrm{var}(M) \end{pmatrix} = \begin{pmatrix} 47.7 & 104.5 \\ 104.5 & 370 \end{pmatrix}
```

The positive off-diagonal value shows that H and M tend to increase together, and the matrix is symmetric.

### 2.4 Eigenvectors and eigenvalues

PCA relies on eigenvectors of the covariance matrix. An **eigenvector** of a square matrix A is a vector u that obeys A u = lambda u, where lambda is a scalar called the **eigenvalue**. In words, the matrix only scales this special vector, without changing its direction. The slide's example takes A with rows (2, 3) and (2, 1) and u = (3, 2): the product A u equals (12, 8), which is 4 times u, so u is an eigenvector with eigenvalue 4.

The slides collect these facts: matrices can be seen as transformations of vectors (rotations, reflections), and eigenvectors are the special vectors that are only scaled by the matrix; different matrices have different eigenvectors; only square matrices have eigenvectors, and not all of them do; an n-by-n matrix has at most n distinct eigenvectors; and the eigenvectors of an n-by-n matrix with n different eigenvalues are perpendicular (orthogonal). Multiplying an eigenvector by a scalar gives another eigenvector with the same eigenvalue, so one can always choose eigenvectors of length 1 (the squares of their components sum to 1). If the matrix has eigenvectors it has n of them, orthogonal to one another, so they can serve as a new basis for the n-dimensional space. This is exactly what PCA uses: the eigenvectors of the covariance matrix are the principal components and the eigenvalues measure how much variance lies along each. The slide's small plot (eigenvalues lambda 1 and lambda 2 on a scatter of points) illustrates the two directions with their different spreads.

### 2.5 The steps of PCA

The procedure has seven steps, which the slides draw as a flow:

1. Get some data.
2. Subtract the mean from the data.
3. Calculate the covariance matrix.
4. Calculate the eigenvectors and eigenvalues of the covariance matrix.
5. Choose components and construct a new feature vector.
6. Derive the new data set.
7. Reconstruct the old data back.

### 2.6 Worked example

The slides apply these steps to a small two-dimensional data set (10 points, attributes x and y). Step 2: the means are 1.81 and 1.91; after subtracting them the data have mean 0 in both attributes. The mean-adjusted data are, for x: 0.69, -1.31, 0.39, 0.09, 1.29, 0.49, 0.19, -0.81, -0.31, -0.71 and for y: 0.49, -1.21, 0.99, 0.29, 1.09, 0.79, -0.31, -0.81, -0.31, -1.01. Step 3 asks for the 2-by-2 covariance matrix of x and y (its entries appear only in an image on the slide; computing it from the numbers above gives approximately 0.617 and 0.717 on the diagonal and 0.615 off the diagonal, a supplementary calculation). Step 4 gives two unit eigenvectors, ordered by eigenvalue from highest to lowest:

| Component | Eigenvector (x, y) | Eigenvalue |
| --- | --- | --- |
| 1 (first) | (-0.678, -0.735) | 1.284 |
| 2 (second) | (-0.735, 0.678) | 0.049 |

The eigenvector with the largest eigenvalue traces the linear pattern in the data (the slide plots it as a line through the point cloud, with the second eigenvector perpendicular to it). Using the numbers above, the first component carries about 96% of the total variance (1.284 out of 1.333, a supplementary calculation), so almost nothing is lost by dropping the second.

In general you get n components; to reduce the dimensionality to p, ignore the n - p components at the bottom of the list. Step 5 builds the **feature vector** as a matrix whose columns are the chosen eigenvectors. With both eigenvectors we keep two dimensions; with only the first (the reduced feature vector) we keep one. Step 6 derives the new data set:

```latex
\mathrm{TransformedData} = \mathrm{RowFeatureVector} \times \mathrm{RowDataAdjust}
```

where RowFeatureVector is the feature vector transposed (eigenvectors as rows, most significant first) and RowDataAdjust is the mean-adjusted data transposed (one data item per column). This gives the original data expressed in terms of the chosen components, i.e. along those axes. Keeping both eigenvectors, the transformed plot is the same cloud rotated so that the pattern lies along the horizontal axis; keeping a single eigenvector gives a one-dimensional data set (the slides plot both).

Step 7, reconstruction, reverses the transformation. Because the eigenvectors are orthonormal, the inverse of RowFeatureVector is simply its transpose:

```latex
\mathrm{RowDataAdjust} = \mathrm{RowFeatureVector}^{T} \times \mathrm{TransformedData}, \qquad \mathrm{RowDataOriginal} = \mathrm{RowDataAdjust} + \mathrm{OriginalMean}
```

With all components the original data come back exactly; with fewer components the reconstruction is an approximation that keeps the main pattern and loses the variance carried by the dropped components (the slide's final plot compares the reconstruction with the original).

### 2.7 How many components?

For n original dimensions the correlation matrix is n-by-n and has up to n eigenvectors, so there are n principal components. As a rule of thumb it is worth selecting the eigenvalues greater than 1 (this rule applies when working on the correlation matrix, an assumption made here to explain the slide). Dimensionality reduction comes from ignoring the components of lesser significance: you do lose some information, but if the eigenvalues are small you do not lose much. One computes n eigenvectors and eigenvalues, keeps only the first p according to their eigenvalues, and the final data set has only p dimensions. The slide shows a bar chart of the percentage of variance explained by PC1 to PC10, with the bars falling as the component number grows (a scree-type plot; the exact values are not legible), which makes it easy to see where the remaining components add little.

### 2.8 Limitation of PCA

PCA only guarantees pairwise uncorrelated dimensions. If the goal is to find *independent* dimensions rather than merely uncorrelated ones, PCA is not enough, which leads to Independent Component Analysis. The slide contrasts the axes found by ICA and by PCA on the same point cloud: PCA gives orthogonal axes along the directions of largest variance, ICA axes that follow the structure of the sources. Two optional resources are linked: a video (youtu.be/g-Hb26agBFg) and an article on principal component analysis on Medium.

## 3. Independent Component Analysis (ICA)

### 3.1 PCA versus ICA

PCA finds the directions of **maximum variance**, focuses on **uncorrelated and Gaussian** components, uses second-order statistics (variances and covariances) and applies an **orthogonal** transformation. ICA finds the directions of **maximum independence**, focuses on **independent and non-Gaussian** components, uses higher-order statistics and applies a **non-orthogonal** transformation. Uncorrelated is weaker than independent: uncorrelated variables have zero covariance, while independent variables carry no information about each other at all, which is why higher-order statistics are needed to find them. The slides illustrate this with two plots of the same data: PCA draws orthogonal coordinate axes, ICA draws axes that need not be perpendicular.

### 3.2 Motivation: mixtures and the cocktail party problem

Most measured quantities are actually **mixtures** of other quantities: sound signals, EEG signals, magnetic resonance images and so on. The classic illustration is the **cocktail party problem**: in a crowded room with many people talking, how do you understand what any one person is saying? The task is the **separation of independent signals**, similar to **blind source separation**: there is little knowledge of the signals and access only to the mixed signals. Humans manage to separate several voices with only two ears, but ICA needs **as many sensors (microphones, "ears") as there are message signals**; the slides' demo assumes four ears and four speakers, and the recovered messages are shown as four clean waveforms.

The slides quote the definition by Hyvarinen, Karhunen and Oja: ICA is a method for finding underlying factors or components from multivariate (multi-dimensional) statistical data, distinguished from other methods because it looks for components that are both **statistically independent and non-Gaussian**.

### 3.3 The ICA model

Suppose there are four independent sources s1 to s4 and four sensors x1 to x4. Each sensor records a weighted sum of the sources, with weights a\_ij that depend on, for instance, the distance between source j and sensor i. At each time t:

```latex
x_i(t) = a_{i1} s_1(t) + a_{i2} s_2(t) + a_{i3} s_3(t) + a_{i4} s_4(t), \qquad i = 1, \dots, 4
```

In vector-matrix notation, dropping t, this is x = A s, with A the **mixing matrix** (the "multiplexing" matrix on the slides). ICA is therefore a method that decomposes multivariate data into a linear sum of statistically independent components. For a two-dimensional vector x = (x1, x2):

```latex
x = a_1 s_1 + a_2 s_2 = \sum_{i=1}^{n} a_i s_i
```

where a\_1 and a\_2 are the basis vectors (the columns of A) and s\_1 and s\_2 are the basis coefficients, with the constraint that **the coefficients are statistically independent**. In the slides x\_j is a multiplexed (mixed) signal, A the multiplexing matrix and s\_i the i-th independent signal.

The goal is to **unmix**: find a matrix W such that the estimated sources equal the original ones, because W times A is the identity:

```latex
\hat{s} = W x = W (A s) = (W A) s = I s = s
```

In practice W is found with an ICA algorithm, by making the entries of the estimate as independent as possible.

### 3.4 Why maximizing non-Gaussianity separates the sources

The separation technique rests on the **central limit theorem**: when random (non-Gaussian) signals are added, the sum is more Gaussian than the originals. ICA applies this in reverse: since a mixture is more Gaussian than the sources, one searches for the projection that is *as non-Gaussian as possible*, and that recovers a source. So the independent components are non-Gaussian, and to estimate them the output y should have a non-Gaussian distribution, i.e. we **maximize non-Gaussianity**.

**Assumption 1: independence.** Two variables are independent when their joint density is the product of their individual densities, or equivalently when the expectation of a product of functions of each variable is the product of their expectations:

```latex
p(y_1, y_2) = p_1(y_1)\, p_2(y_2), \qquad E\{h_1(y_1)\, h_2(y_2)\} = E\{h_1(y_1)\}\, E\{h_2(y_2)\}
```

In plain terms, if one variable cannot be estimated from the other, they are independent.

**Assumption 2: non-Gaussian sources.** The sum of two independent Gaussian variables is another single Gaussian, so the information about the individual components is lost: Gaussian sources cannot be separated. The slides distinguish distribution shapes relative to the Gaussian: *supergaussian* (more peaked, with heavier tails) and *subgaussian* (flatter), both of low entropy compared with the Gaussian (the slide plots the three shapes).

### 3.5 Measuring non-Gaussianity

The slides list three measures:

- **Kurtosis**, the fourth-order cumulant of a (zero-mean) variable. It is zero for a Gaussian, positive for a supergaussian and negative for a subgaussian variable. Its weakness is sensitivity to outliers.
- **Entropy**: the Gaussian has the largest entropy among distributions with the same variance, so a lower entropy means more non-Gaussian.
- **Negentropy**: the entropy of a Gaussian with the same variance minus the entropy of y. It is zero for a Gaussian and positive otherwise, but it is difficult to estimate, so approximations are used (one based on the third moment and the kurtosis, another based on a non-quadratic function G, with examples G(y) = (1/a) log cosh(a y) and G(u) = -exp(-a u squared / 2), compared against a standard Gaussian variable v).

```latex
\mathrm{kurt}(y) = E\{y^4\} - 3 \left( E\{y^2\} \right)^2, \qquad J(y) = H(y_{gauss}) - H(y), \quad H(y) = -\int f(y) \log f(y)\, dy
```

To maximize the absolute kurtosis of the projection of the data onto a direction w, the slides use gradient ascent, which leads to the **fast fixed-point algorithm** (FastICA): the direction w is updated using the expectation of x times (w^T x) cubed minus three times w, and then normalized to length 1 ("simply change the norm of w"). This is the algorithm used in the Python example below.

### 3.6 Limitations of ICA

1. **Scaling (ambiguity of amplitude).** ICA maximizes independence between signals, and multiplying a source by a constant does not change independence, so the amplitude (and sign) of each recovered signal is arbitrary. The slide shows that scaling factors for signals 1 and 2 simply come out of the expectation.
2. **Signal permutations (ambiguity of order).** The mixing matrix and the components are both unknown, so one can insert a permutation matrix P and its inverse without changing the mixture; the recovered signals are therefore correct only up to a reordering. The slide's derivation shows that the estimate equals a permuted version of the sources.
3. **Number of sensors.** The number of separated signals cannot be larger than the number of inputs; current research tries to relax this constraint.

### 3.7 Applications

The slides list: blind source separation (BSS), image denoising, medical signal processing (fMRI, ECG, EEG), modelling of the hippocampus and visual cortex, feature extraction and face recognition, compression and redundancy reduction, watermarking, clustering, time-series analysis (stock market, microarray data), topic extraction, and econometrics (finding hidden factors in financial data).

### 3.8 ICA in Python

The lecture closes with a scikit-learn example. It generates three sources over 2000 time points (a sinusoidal signal, a square signal and a sawtooth signal), adds noise and standardizes them, mixes them with a 3-by-3 mixing matrix to get the observations, and then applies **FastICA** with three components to reconstruct the sources and estimate the mixing matrix. An assertion checks that undoing the unmixing reproduces the observations, which "proves" that the ICA model applies. For comparison, **PCA** with three components is applied to the same mixtures. Four stacked plots show the observations (mixed signals), the true sources, the ICA-recovered signals and the PCA-recovered signals; the figure is not legible enough to read the details, but the point of the example is that ICA recovers the three original waveforms (up to scale, sign and order) while PCA, being limited to orthogonal variance directions, returns components that still look mixed (this last statement is the expected outcome in line with the lecture's PCA-versus-ICA argument, not read from the slide image). Reading assignments are Naik's *Introduction: Independent Component Analysis* (Section 1; the rest optional) and, optionally, Tharwat (2020), *Independent component analysis: an introduction*, Applied Computing and Informatics, which explains the mathematical foundations more explicitly.

## 4. Summary and key takeaways

Factor analysis explains many correlated observed variables through a smaller number of unobserved latent factors, either to explore patterns or to reduce the number of variables. **PCA** is the most common form: it rotates the axes to the orthogonal directions of greatest variance, which are the eigenvectors of the covariance matrix, ranked by their eigenvalues; keeping only the first few components gives a compressed data set, and the original data can be approximately rebuilt from them. Its limit is that it only guarantees uncorrelated components. **ICA** goes further and looks for statistically independent, non-Gaussian components by maximizing non-Gaussianity (for example with kurtosis or negentropy), which lets it unmix observed mixtures such as the voices of the cocktail party problem; it recovers the sources only up to scale and order, and needs at least as many sensors as sources. The lecture's closing line sums it up: PCA is proper for dimension reduction, ICA is proper for blind source separation or for classification with independent components when the class labels of the training data are not available.
