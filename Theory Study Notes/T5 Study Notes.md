# Support Vector Machines (Theory 5): Study Notes

Oct 20, 2026 · @Arnau

## 1. Introduction: linear classifiers and the idea of the maximal margin

This lecture, Theory 5 of *Introduction to Machine Learning* (MSc in Artificial Intelligence, UPC/UB/URV), presents the **Support Vector Machine (SVM)**. It moves from the intuition of choosing a good separating boundary, to the maths of the linear SVM, and finally to the non-linear SVM built on kernels. In the course map it sits in the supervised-learning block, next to the perceptron and kernel learning.

### 1.1 What an SVM is

SVM is a theoretically well-motivated algorithm that grew out of Statistical Learning Theory (Vapnik and Chervonenkis, from the 1960s). It was introduced at COLT-92 by Boser, Guyon and Vapnik and has been popular since, with good empirical performance in bioinformatics, text, image recognition and pattern analysis. It is a supervised algorithm that can be used for classification or regression (the lecture concentrates on classification), and its objective is to find the best splitting boundary between the data. The slides place SVMs in the category of **linear classifiers**: each data item is a point in n-dimensional space, where n is the number of features and each feature value is a coordinate, and classification is done by finding the **separating hyperplane** that differentiates the two classes well.

A **hyperplane** generalizes a plane: in 2 dimensions the separator is a line, in 3 dimensions a plane, and in higher dimensions a hyperplane. Formally it is an affine subspace of dimension n-1 that divides the space into two half-spaces, which correspond to the inputs of the two classes.

The slides also quote a formal definition (Cristianini and Shawe-Taylor): an SVM is a system for efficiently training linear learning machines in kernel-induced feature spaces, while respecting the insights of generalization theory and exploiting optimization theory. Each part of that sentence corresponds to a part of the lecture: linear machines (sections 2 and 3), kernel-induced feature spaces (section 4), generalization theory (the margin and VC dimension) and optimization theory (the quadratic problem and its dual).

### 1.2 Identifying the right hyperplane

When two classes are linearly separable there are infinitely many separating hyperplanes: the first figures show two clusters of points with several candidate lines (different slopes and positions) that all or nearly all separate them. A series of five scenarios then asks, for each, which hyperplane separates the classes better. The slides only pose the questions and show the figures, so the following reading of them is a supplementary interpretation of the rules the lecture builds towards.

- **Scenario 1.** Three lines A, B and C are drawn; two of them cut through the points of both classes, and only one leaves each class entirely on its own side. The first rule is simply to choose the hyperplane that classifies the training points correctly.
- **Scenario 2.** Three parallel lines A, B and C all separate the classes. Here correctness does not decide, and the figure marks the distances from the nearest points of each class to the line. The rule is to choose the hyperplane that maximizes the distance to the nearest data point of either class; this distance is the **margin**, and the central line is the one that keeps the widest gap on both sides.
- **Scenario 3.** Two lines A and B are shown with a point of one class lying close to the other class. The slide says to use the rules discussed: correct classification first, then margin (a line that leaves a point on the wrong side loses to one that classifies everything correctly, even if its margin is narrower).
- **Scenario 4.** One point of the first class sits inside the cluster of the other class, so no straight line separates the data perfectly. The slide's solution line ignores the outlier. This anticipates the **soft margin** of section 3, which tolerates a few errors on noisy examples.
- **Scenario 5.** Points of one class surround those of the other like a ring, so no line in the (x, y) plane separates them. When a third coordinate z is added, the two classes fall at different heights and a flat plane separates them; seen back in the original plane, that boundary is a closed curve around the inner class. This anticipates the **non-linear SVM** of section 4: map the data to a higher-dimensional space where it becomes linearly separable.

### 1.3 The 2D picture and what SVM optimizes

In two dimensions the decision boundary is the line ax + by - c = 0, and the learning problem is to find a, b and c such that ax + by is at least c for the points of one class (red in the slide) and smaller than c for the other (green). There are many solutions. Some methods, such as the perceptron, find *a* separating hyperplane but not the optimal one according to any criterion of expected goodness. The SVM finds an optimal solution: it **maximizes the distance between the hyperplane and the difficult points close to the decision boundary**. The intuition given is that if there are no points near the decision surface, there are no very uncertain classification decisions.

The aim, in the slides' words, is to devise a computationally efficient way of learning good separating hyperplanes in a high-dimensional feature space. By "good" hyperplanes the lecture means those that optimize generalization bounds. Several exist (the maximal margin, the margin distribution, the number of support vectors), and the most common and established one is to minimize the norm of the weight vector, which will turn out to be equivalent to maximizing the margin. The simplest SVM is the **maximal margin classifier**. It works only for linearly separable data, so it cannot be used for many real problems, but it is the simplest way to understand the building blocks of the SVM. It optimizes the generalization error by separating the data with the maximal-margin hyperplane, and since generalization does not depend on the dimensionality of the space, that separation can be sought in any kernel-induced feature space.

### 1.4 Margin and support vectors

SVMs maximize the margin around the separating hyperplane and are therefore also called **large-margin classifiers**. The decision function is fully specified by a subset of the training samples, the **support vectors**: the points closest to the hyperplane. The distance from an example x to the separator is

```latex
r = \frac{w^{T}x + b}{\lVert w \rVert}
```

and the **margin** rho of the separator is the width of the separation between the classes. Maximizing it is good according to both intuition and theory, and it implies that only the support vectors matter: the other training examples can be ignored (moving or deleting them does not change the boundary). Solving an SVM is a quadratic programming problem, and many see it as the most successful current classification method (the slides' phrasing).

## 2. The linear SVM mathematically

### 2.1 Why a large margin generalizes: statistical learning theory

Two theories support the SVM. **Generalization theory** gives guidance to prevent overfitting: the misclassification error and the complexity of the function together bound the generalization error, and maximizing the margin minimizes complexity, which the slides say "eliminates" overfitting (the quotation marks are theirs). **Optimization theory** provides the mathematical techniques to find the hyperplane, and has a pleasant consequence: the solution depends only on the support vectors and not on the number of attributes.

The link between margin and complexity is shown with two pictures of the same data. A **skinny margin** leaves the separator free to tilt and move, so it is more flexible and therefore more complex; a **fat margin** leaves little room for the separator, so it is less complex.

### 2.2 The VC dimension

The **Vapnik-Chervonenkis (VC) dimension** quantifies model complexity, which determines performance (cost) on both the training and test sets. The slides give a bound relating the true risk (the error on new data) to the empirical risk (the training error):

```latex
P\left( test_{error} \le training_{error} + \sqrt{\frac{h\left(\log\frac{2N}{h} + 1\right) - \log(\eta/4)}{N}} \right) = 1 - \eta
```

Here h is the VC dimension of the model, N is the size of the training data, and eta is the failure probability, so the inequality holds with probability 1 - eta. The expression shows that the test error has an upper bound: the training error plus a confidence term that grows with the complexity h and shrinks as the amount of training data N grows. For **linear classifiers**, with m the number of dimensions (features), the VC dimension is h = m + 1.

The figure on these slides plots risk (error) against the VC dimension (model complexity). The empirical risk falls as complexity increases (the model fits the training data ever better), while the term that measures generalization ability grows with complexity; their combination, the **guaranteed risk**, is U-shaped. Low complexity corresponds to underfitting, high complexity to overfitting, and the minimum marks the optimal structure (the figure labels h\* on the axis). This is the same bias-variance picture seen in the model-evaluation lecture, now stated as a bound. The slides do not spell out how the margin enters the bound; they state only that a larger margin means a less complex model, as in section 2.1.

### 2.3 Hyperplane, functional margin and geometric margin

The notation is: w is the normal vector of the decision hyperplane, x\_i is the i-th data point, and y\_i is its class, which is +1 or -1 (the slide stresses: not 1/0). The classifier is f(x\_i) = sign(w^T x\_i + b), and the hyperplane is the set of points where w^T x + b = 0.

The **functional margin** of x\_i is y\_i (w^T x\_i + b), which is positive exactly when the point is on the correct side. It has a flaw: it can be increased simply by scaling w and b, without changing the hyperplane. The slides add that the functional margin of a dataset is twice the minimum functional margin of any point (they state it that way without further explanation).

For a meaningful, scale-free quantity we use the **geometric margin**, the actual distance from an example to the separator. The slides derive it as follows. Let r be the distance from x to the hyperplane and x' the closest point on the hyperplane. The segment from x' to x is perpendicular to the hyperplane, so it is parallel to w; the unit vector in that direction is w/|w|, so x' = x - y r w/|w|. Since x' lies on the hyperplane, w^T x' + b = 0, that is w^T x - y r |w| + b = 0 (using |w| = sqrt(w^T w)). Solving for r gives

```latex
r = \frac{y\,(w^{T}x + b)}{\lVert w \rVert}
```

The examples closest to the hyperplane are the support vectors, and the margin rho is the width of the separation between the support vectors of the two classes.

To fix the scale ambiguity the slides impose the constraint that the data are at least distance 1 from the hyperplane in functional terms, so that

```latex
w^{T}x_i + b \ge 1 \ \text{if } y_i = +1, \qquad w^{T}x_i + b \le -1 \ \text{if } y_i = -1
```

or equivalently min over i of |w^T x\_i + b| = 1. For the support vectors the inequalities become equalities, so there are two parallel hyperplanes, w^T x\_a + b = 1 and w^T x\_b + b = -1, through the closest points x\_a and x\_b of the two classes. Subtracting gives w^T (x\_a - x\_b) = 2, hence the full margin is

```latex
\rho = \lVert x_a - x_b \rVert_2 = \frac{2}{\lVert w \rVert_2}
```

A note on the slides' notation: the formal definition on slide 36 writes the geometric margin as 1/||w||, which is the distance from the hyperplane to the nearest point on one side (half of the full width 2/||w||). Both conventions are used in the lecture; in either case a larger margin means a smaller ||w||.

### 2.4 The optimization problem (hard margin)

The learning problem is therefore: find w and b such that the margin rho = 2/||w|| is maximized and, for all training pairs (x\_i, y\_i), the constraints w^T x\_i + b >= 1 if y\_i = +1 and w^T x\_i + b <= -1 if y\_i = -1 hold. Maximizing 2/||w|| is the same as minimizing ||w||, so a better (equivalent) formulation is

```latex
\min_{w,b} \ \Phi(w) = \tfrac{1}{2}\, w^{T}w \quad \text{subject to} \quad y_i\,(w^{T}x_i + b) \ge 1, \quad i = 1,\dots,n
```

The factor 1/2 is a convenience for differentiation (supplementary remark) and the squared norm is smooth. This is a **quadratic function subject to linear constraints**, a well-known class of mathematical programming problems for which many algorithms exist, including special ones built for SVMs. A sample is said to be linearly separable when this problem has a solution, and its solution is the maximal-margin hyperplane.

The slides use optimization theory to reformulate it. A problem called the **primal** has a **dual** form when the function to be optimized and the restrictions are (strictly) convex; the function (1/2) \<w, w> satisfies the criterion of convexity, and solving the dual gives the solution of the primal. The steps to transform the problem are: (1) build an unconstrained problem with the **Lagrange function**, and (2) apply the **Karush-Kuhn-Tucker (KKT) conditions**. The details of that derivation are not shown in the slides. The result is the dual problem, in which a Lagrange multiplier alpha\_i is associated with every constraint of the primal:

```latex
\text{Find } \alpha_1 \dots \alpha_n \text{ such that } Q(\alpha) = \sum_i \alpha_i - \tfrac{1}{2}\sum_i \sum_j \alpha_i \alpha_j\, y_i y_j\, x_i^{T}x_j \ \text{is maximized, subject to } \ \sum_i \alpha_i y_i = 0, \ \ \alpha_i \ge 0
```

The solution has the form

```latex
w = \sum_i \alpha_i\, y_i\, x_i, \qquad b = y_k - w^{T}x_k \ \text{ for any } k \text{ with } \alpha_k \ne 0
```

Each non-zero alpha\_i marks a **support vector** x\_i; all other points have alpha\_i = 0 and do not contribute to w. The classifying function therefore takes the form

```latex
f(x) = \sum_i \alpha_i\, y_i\, x_i^{T}x + b
```

Two observations matter for what follows. First, f(x) relies only on the **inner product** between the test point x and the support vectors. Second, solving the optimization problem involved computing the inner products x\_i^T x\_j between all pairs of training points. The training data appear only inside inner products, both in the dual problem and in the solution, which is what makes kernels possible in section 4.

## 3. Soft margin classification

### 3.1 Slack variables

The hard-margin SVM requires the training set to be linearly separable, which real data, with noise and difficult examples, rarely is. The remedy is to add **slack variables** xi\_i that allow misclassification of difficult or noisy examples: some points are allowed to be on the wrong side, "moved to where they belong", at a cost. The classifier still tries to minimize the training errors and, at the same time, to place the hyperplane far from each class (large margin).

The figure on the slack-variable slide shows the hyperplane w^T x + b = 0 with the two margin hyperplanes w^T x + b = 1 and w^T x + b = -1 (margin width 2/||w||), and a few points inside or beyond the margin. Each slack variable xi\_i is at least 0 and measures how far point i violates its margin constraint:

- xi\_i = 0: the point is on or outside its margin boundary (the support vectors lying exactly on the margin have xi = 0).
- 0 < xi\_i <= 1: the point lies between the margin and the correct side of the hyperplane. This is a **margin violation**.
- xi\_i > 1: the point is on the wrong side of the hyperplane, so it is **misclassified**.

### 3.2 The soft-margin problem

The old (hard-margin) formulation was: find w and b such that Phi(w) = (1/2) w^T w is minimized and y\_i (w^T x\_i + b) >= 1 for all i. The new formulation incorporates the slack variables:

```latex
\min_{w,b,\xi} \ \Phi(w) = \tfrac{1}{2}\, w^{T}w + C \sum_i \xi_i \quad \text{subject to} \quad y_i\,(w^{T}x_i + b) \ge 1 - \xi_i, \ \ \xi_i \ge 0 \ \ \forall i
```

The first term still rewards a wide margin; the second penalizes the total slack, that is, the amount of constraint violation. The parameter **C** controls the trade-off and can be viewed as a way to control overfitting, that is, as a **regularization** term (in the same sense as in the previous lecture, a balance between fit to the data and model complexity). The slides summarize its effect:

| Value of C | Effect |
| --- | --- |
| Small C | Constraints are easily ignored, so the margin is large (more tolerance for errors). |
| Large C | Constraints are hard to ignore, so the margin is narrow. |
| C = infinity | All constraints are enforced: the hard margin. |

The problem is still a quadratic optimization problem with a unique minimum, and it has only one parameter, C.

### 3.3 The dual and its solution

The dual for the soft margin is almost identical to the hard-margin dual: maximize Q(alpha) = sum\_i alpha\_i - (1/2) sum\_i sum\_j alpha\_i alpha\_j y\_i y\_j x\_i^T x\_j subject to (1) sum\_i alpha\_i y\_i = 0 and (2) 0 <= alpha\_i <= C for all i. The only change is that each multiplier is now bounded above by C. Notably, neither the slack variables xi\_i nor their Lagrange multipliers appear in the dual problem. As before, the x\_i with non-zero alpha\_i are the support vectors. The solution is

```latex
w = \sum_i \alpha_i\, y_i\, x_i, \qquad b = y_k\,(1 - \xi_k) - w^{T}x_k \ \text{ where } k = \arg\max_k \alpha_k
```

and the slides stress that w and b are not needed explicitly for classification, since the classifier can be written using only the support vectors and inner products. (The slides give the formula for b as shown; the details of how the slack enters it are not explained.)

### 3.4 Classifying a new point

Given a new point x, we compute its score, the projection onto the hyperplane normal plus the offset:

```latex
f(x) = w^{T}x + b = \sum_i \alpha_i\, y_i\, x_i^{T}x + b
```

and decide the class according to whether the score is above or below 0. A confidence threshold t can also be set: a score above t is classified as yes, a score below -t as no, and anything in between as don't know (the slide draws this with the margin values -1, 0 and 1 on the axis).

### 3.5 Linear SVMs: summary

The classifier is a separating hyperplane, and the most important training points, the support vectors, define it. Quadratic optimization algorithms identify which training points have non-zero multipliers alpha\_i. Both in the dual formulation and in the solution the training points appear only inside inner products, a fact that opens the door to the non-linear case. A video and Sections 2 and 3 of Burges, *A Tutorial on Support Vector Machines for Pattern Recognition*, are given as further material.

## 4. The non-linear SVM and the kernel trick

### 4.1 Mapping to a feature space

So far the SVM has a linear decision boundary. To generalize it, the key idea is to transform each input x\_i into a higher-dimensional space "to make life easier". The **input space** is the space where the points x\_i are located, and the **feature space** is the space of phi(x\_i) after the transformation. The slides illustrate it in one dimension: data that are linearly separable with some noise work out well, but a one-dimensional set in which one class lies between two groups of the other cannot be split by a single threshold on x. Mapping each point to (x, x^2) places the points on a parabola, where a straight line separates them. The general statement is that the original feature space can always be mapped to some higher-dimensional space where the training set is separable:

```latex
\Phi : x \rightarrow \varphi(x)
```

A comparison figure shows a linear boundary failing on data that a Gaussian (curved) boundary separates, and Scenario 5 of section 1.2 is the same idea in two dimensions. The cost is that computation in the feature space can be expensive because it is high-dimensional; the slides add that the feature space is typically infinite-dimensional. The **kernel trick** comes to the rescue.

### 4.2 The kernel trick

Recall the dual problem: the data points appear in it only as inner products x\_i^T x\_j (and the classifier needs only x\_i^T x). If we can calculate the inner product in the feature space, we do not need the mapping explicitly; many common geometric operations (angles, distances) can be expressed through inner products. The **kernel function** K is defined by

```latex
K(x_i, x_j) = \varphi(x_i)^{T}\varphi(x_j)
```

The slides give an example. Suppose phi maps a 2-D point to six features:

```latex
\varphi\left(\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}\right) = \left(1,\ \sqrt{2}x_1,\ \sqrt{2}x_2,\ x_1^{2},\ x_2^{2},\ \sqrt{2}x_1x_2\right)
```

Then the inner product in the feature space is

```latex
\left\langle \varphi\left(\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}\right), \varphi\left(\begin{bmatrix} y_1 \\ y_2 \end{bmatrix}\right) \right\rangle = (1 + x_1y_1 + x_2y_2)^{2}
```

so if we define the kernel as K(x, y) = (1 + x\_1 y\_1 + x\_2 y\_2)^2, there is no need to carry out phi explicitly: we compute a simple expression in the original 2-D space and obtain the inner product of 6-D vectors. This use of a kernel function to avoid carrying out phi explicitly is the **kernel trick**. (Expanding the square confirms the identity: 1 + 2x\_1y\_1 + 2x\_2y\_2 + x\_1^2y\_1^2 + x\_2^2y\_2^2 + 2x\_1y\_1x\_2y\_2 equals the sum of the products of corresponding features.)

Not every similarity measure can be a kernel. The kernel must satisfy **Mercer's condition**: every positive definite symmetric function is a kernel. This implies that the n by n **kernel matrix**, whose (i, j) entry is K(x\_i, x\_j), is always positive definite, which also means that the optimization problem can be solved in polynomial time.

### 4.3 Common kernels

The slides motivate kernels by two purposes: they make a non-separable problem separable, and they map the data into a better representational space. The common kernels are listed below; gamma, tau and p are called the parameters of the kernel.

| Kernel | Formula |
| --- | --- |
| Linear | K(x\_i, x\_j) = \<x\_i, x\_j> |
| Polynomial of power p | K(x\_i, x\_j) = (tau + gamma x\_i . x\_j)^p |
| Gaussian (radial basis function) | K(x\_i, x\_j) = exp(-gamma |
| Sigmoidal | K(x\_i, x\_j) = tanh(gamma \<x\_i, x\_j> + tau) |

### 4.4 The non-linear SVM in practice

The dual problem simply replaces the inner product by the kernel: maximize Q(alpha) = sum\_i alpha\_i - (1/2) sum\_i sum\_j alpha\_i alpha\_j y\_i y\_j K(x\_i, x\_j) subject to sum\_i alpha\_i y\_i = 0 and 0 <= alpha\_i <= C. The solution is

```latex
f(x) = \sum_i \alpha_i\, y_i\, K(x_i, x) + b
```

and the optimization techniques for finding the alpha\_i remain the same. Choosing the kernel and its parameters, together with C, is therefore the practical design decision (the slides do not discuss how to choose them).

### 4.5 A worked example

The slides take five one-dimensional points x\_1 = 1, x\_2 = 2, x\_3 = 4, x\_4 = 5, x\_5 = 6, where points 1, 2 and 5 belong to class 1 and points 3 and 4 to class 2, so y = (+1, +1, -1, -1, +1). No single threshold separates them: class 2 sits in the middle. The kernel is the polynomial kernel of degree 2, K(x, y) = (xy + 1)^2, and C = 100. A quadratic-programming solver on the dual problem gives alpha = (0, 2.5, 0, 7.333, 4.833). These satisfy the constraints: they lie between 0 and C, and sum\_i alpha\_i y\_i = 2.5 - 7.333 + 4.833 = 0. The non-zero alphas identify the support vectors x\_2 = 2, x\_4 = 5 and x\_5 = 6.

The discriminant function is then

```latex
f(z) = 2.5\,(1)(2z+1)^2 + 7.333\,(-1)(5z+1)^2 + 4.833\,(1)(6z+1)^2 + b = 0.6667\,z^{2} - 5.333\,z + b
```

The threshold b is recovered by solving f(2) = 1, f(5) = -1 or f(6) = 1, because x\_2 and x\_5 lie on the +1 margin line and x\_4 on the -1 line; all three give b = 9, so f(z) = 0.6667 z^2 - 5.333 z + 9. The plot of f shows a parabola: it is positive for z below about 2.4 and above about 5.6 (class 1) and negative in between (class 2), so the decision boundary in the original line is two points, although in the feature space it is a hyperplane. (The two crossing points, 4 plus or minus the square root of 2.5, are my calculation from the slide's formula, not stated in it.)

## 5. Summary and key takeaways

The SVM is a supervised classifier (and regressor) that chooses, among all separating hyperplanes, the one with the maximal margin. This is justified by statistical learning theory: a larger margin means a less complex model (lower VC dimension), which gives a tighter bound on the test error. With the scaling min |w^T x\_i + b| = 1 the margin is 2/||w||, so the problem becomes minimizing (1/2) w^T w subject to y\_i (w^T x\_i + b) >= 1, a convex quadratic program. Its dual involves one multiplier alpha\_i per example; only the support vectors, the examples with alpha\_i > 0, define w, and the data appear only through inner products.

When the data are not separable, slack variables xi\_i and the penalty parameter C give the soft margin: small C means a wide margin with more tolerated errors, large C a narrow margin, and C = infinity the hard margin. When a linear boundary is not enough, a kernel K(x\_i, x\_j) = phi(x\_i)^T phi(x\_j) replaces the inner product so that the SVM works implicitly in a high-dimensional feature space without computing phi. Valid kernels must satisfy Mercer's condition; the linear, polynomial, Gaussian and sigmoidal kernels are the standard choices. Section 4 of Burges' tutorial and a closing reading, Brian Christian's *The Alignment Problem*, are suggested at the end of the lecture.
