# Lazy Learning (Theory 3): Study Notes

Oct 19, 2026 · @Arnau

## 1. Introduction to lazy learning

Lazy learning is a family of machine learning methods that postpone almost all of their work until a prediction is requested. This lecture (Theory 3 of *Introduction to Machine Learning*, MSc in Artificial Intelligence, taught by Dr. Maria Salamó Llorente, University of Barcelona) sits at the start of the supervised-learning block, under non-linear decision methods, and covers four connected topics: the nearest neighbor rule, instance-based learning (IBL), the k-nearest neighbor algorithm (k-NN), and case-based reasoning (CBR).

### 1.1 Training time versus consultation time

The computation done by any learning system can be split into two moments. **Training time** is the period before the system is used, during which it draws inferences from the training data to prepare itself. **Consultation time** is the interval between the moment an object is presented to the system for an inference and the moment that inference is complete. (Elsewhere in these notes this is also called prediction time or query time.)

The slides define **lazy learning** as any machine learning process that defers the majority of its computation to consultation time. It contrasts with **eager learning**, where most of the computation happens at training time. Put differently, a lazy learner delays *generalization*, the step of going from specific training examples to a rule that covers unseen cases, until a query arrives. The slides also remind us of the related notion of **generalization performance**: how well the models produced by an algorithm perform on out-of-sample data, meaning data that were not used to learn the model.

### 1.2 How a lazy learner works

The lecture summarizes the process in four steps. First the learner **stores** the labelled training instances. When a **query** arrives, a new instance x, it **compares** x to the stored instances by computing a similarity or a distance. Finally it **predicts** using the neighbors it found, or a single retrieved case. Notice that nothing resembling a compact model is built in the first step: the data themselves are the model. The cost has therefore shifted from training time to prediction time, which is why a lazy learner can adapt quickly to new data but may be expensive to query and to store.

An eager learner does the opposite. During training it builds a compact model (the slides give radial basis function networks, artificial neural networks and ID3 decision trees as examples), and at prediction time it simply applies that model. The slide on lazy learning "at a glance" stresses an important clarification: both approaches face the **same learning task**, and the distinction is about *when* generalization happens, not about *whether* the system learns.

|  | Eager learning | Lazy learning |
| --- | --- | --- |
| Training | Build a compact model | Store and organise examples |
| Prediction | Apply the learned model | Search, compare and infer |
| Examples in the slides | Radial basis function networks, ANN, ID3 | k-nearest neighbor, case-based reasoning |

### 1.3 Why the difference matters

The slides argue that the choice is more than a question of when the work gets done. An eager learner must commit to a single **global approximation** of the target function before it has seen any query. A lazy learner can instead build many **local approximations**, one tailored to each query, and so it can represent more complex functions. This is the main reason lazy methods cope well with irregular decision boundaries.

### 1.4 Advantages and disadvantages

The advantages listed are that the target function is approximated locally; that the same stored data can solve multiple problems at once; that the approach deals successfully with changes in the problem domain (new examples can simply be added); and that it suits complex and incomplete problem domains. The disadvantages are practical: it needs a large amount of space to store the entire training set, and it may be slow at answering queries even though training itself is fast.

The slides also note that the lazy approaches in this lecture go by several names built on the same pattern, "*X*-based learning/reasoning", where X is *case*, *exemplar*, *instance* or *memory*. All of them reason directly from stored experiences.

## 2. The nearest neighbor rule

### 2.1 Definition

Given a data collection M and a query object q, the **nearest neighbor** of q is the object M\_i in M that minimizes dist(q, M\_i), where dist is a **distance measure** defined for the kind of objects involved. Two points deserve attention. First, everything depends on the distance measure: change it and the nearest neighbor may change. Second, the relation is **not symmetric**: the fact that M\_i is the nearest neighbor of q does not imply that q is the nearest neighbor of M\_i, because M\_i may have some other object that is even closer to it.

The intuition behind using it for prediction is the one the lecture illustrates with a medical example. Suppose we have a set of cases with known outputs, for instance infectious-disease diagnoses made by experts. When a new patient arrives, we find the known case that is most similar: "your symptoms most resemble Mr. X; Mr. X had flu; therefore you have flu." The new case simply inherits the output of the most similar known case.

### 2.2 The learning task, stated formally

The slides first fix the general supervised learning setting that all the methods of the lecture share. There is a set of possible examples X = {x\_i}. Each example is a tuple of attribute values, x = ⟨a\_1, …, a\_k⟩. There is an unknown **target function** f that maps X onto a set Y of outputs, f: X → Y. What we actually observe is a data set D of pairs of an example and its target value:

```latex
D = \{ \langle x_1, f(x_1) \rangle, \dots, \langle x_m, f(x_m) \rangle \}
```

The goal is to find a **hypothesis** h that approximates f everywhere, not only on the observed examples:

```latex
\forall x,\; h(x) \approx f(x)
```

(The slide writes the quantifier over all x, which should be read as "for every example we might be asked about".)

### 2.3 The nearest neighbor algorithm

Given the training data D and a query point x\_q, the task is to predict f(x\_q). The algorithm has two steps. First, find the member of D that is closest to the query, using a distance function d:

```latex
x_{nn} = \arg\min_{x \in D} d(x, x_q)
```

The arg min returns the training example (not the distance) that makes the distance smallest. Second, assign the output of that neighbor to the query. This assignment is the hypothesis:

```latex
h(x_q) = f(x_{nn})
```

This is lazy learning in its purest form: there is no training step beyond keeping D, and h only exists, one query at a time, when a query is made.

### 2.4 Voronoi diagrams: the geometry of the nearest neighbor rule

The nearest neighbor problem is to find, among a set of points or feature vectors, the one closest to a test point according to some distance measure. A **Voronoi diagram** is the geometric object that answers this question for every possible test point at once. In mathematics it is a way of dividing space into regions called **Voronoi cells**; in computational geometry it represents a partition of a space into regions whose bounds are determined by distances to a specified family of objects. For a plane containing n points, the partition consists of **convex polygons** such that each polygon contains **exactly one** generating point, and every point inside a polygon is closer to its generating point than to any other.

The link with the nearest neighbor rule is direct. If the generating points are the training examples, then a query that falls in a given cell has the cell's generating point as its nearest neighbor, so the 1-NN classifier assigns it that example's output. The left panel of the figure on slide 19 shows this: the thick polygon around e1 is the region in which e1 is the nearest example, and the dashed red lines connect e1 to the neighboring examples whose perpendicular bisectors form the cell's edges. The caption reads "the concept represented by e1": each training example defines the region of space it is responsible for. The right panel of the same slide shows the extension to several neighbors: with 5 nearest neighbors, a circle around the query q1 encloses its five closest labelled points, and because most of them are negative, q1 is classified as negative.

The slides also show a Voronoi diagram of about twenty random points in the unit square (slide 20; they point to a video for an animated explanation), where one can see that cells are small where points are dense and large where points are sparse, and that cells on the border of the data extend outward.

Finally, the last Voronoi slide makes the point that **different metrics give different Voronoi diagrams**. Computed for the same 20 points, the Euclidean distance produces cells bounded by straight lines at arbitrary angles, while the Manhattan distance produces cells with edges that are horizontal, vertical or diagonal at 45 degrees. Because the cells are the decision regions of 1-NN, choosing the metric means choosing the shape of the classifier's decision boundary.

## 3. Instance-based learning (IBL)

### 3.1 From nearest neighbor to a family of algorithms

Instance-based learning is a lazy learning approach derived from the nearest neighbor pattern classifier. It is one way of approximating **discrete or real-valued** target functions, and it does so by producing **local approximations** of the target function rather than a single global one. IBL algorithms rest on one assumption: **similar instances have similar classifications**. If that assumption holds in the data, then looking at the labels of the instances that resemble a query is a sound way to label it.

The lecture stresses three differences between IBL and the plain nearest neighbor algorithm. IBL **normalizes all attributes** to the range \[0, 1\], so that no attribute dominates the distance merely because of its units; it **handles missing attribute values** with a simple policy; and it is **incremental**, meaning it processes instances one at a time instead of in a single batch. IBL algorithms also use only *selected* instances to make predictions, and their stated goals are to maximize classification accuracy on instances presented later, to select good cases for classification, to reduce storage requirements, to tolerate noise, and to learn attribute relevance. The slides describe instance-based learning as a carefully focused case-based learning approach that contributes evaluated algorithms for exactly these problems.

### 3.2 The ingredients of an instance-based learner

The slides break any instance-based learner into four design decisions, and show how the plain nearest neighbor method answers each one. This framework is useful because k-NN (next section) differs from nearest neighbor only in some of these answers.

| Ingredient | Question | Nearest neighbor's answer |
| --- | --- | --- |
| Distance measure | How do we compare two instances? | Typically Euclidean |
| Number of neighbors | How many stored instances do we consult? | One |
| Weighting function (optional) | Do closer neighbors count more? | Unused (equal weights) |
| How to fit with neighbors | How do we turn neighbors into a prediction? | Same output as the nearest neighbor |

### 3.3 The IB1, IB2 and IB3 algorithms

The lecture presents three members of the IBL family, each building on the previous one.

**IB1** is identical to the nearest neighbor algorithm except that it normalizes its attributes' ranges, processes instances incrementally and has a simple policy for tolerating missing values. The algorithm shown on the slide (from Aha, Kibler and Albert, 1991) maintains a concept description CD, the set of instances stored so far, initially empty. For each instance x of the training set it does the following:

1. For each y already in CD, compute the similarity Sim\[y\] between x and y.
2. Let y\_max be an instance in CD with maximal similarity to x.
3. If the class of x equals the class of y\_max, record the classification as correct; otherwise record it as incorrect.
4. Add x to the concept description: CD ← CD ∪ {x}.

So IB1 first *tests* each new instance against what it has stored (which gives a running estimate of accuracy), and only then *stores* it. Every instance ends up in CD, so IB1 keeps the whole training set.

**IB2** is identical to IB1 except that it **saves only misclassified instances**. If the stored instances already classify x correctly, x adds nothing and is discarded. This reduces storage, because instances far from any class boundary tend to be classified correctly by their neighbors and are not kept. (The reduction in storage is the purpose stated in the goals above; the slide itself states only the rule.)

**IB3** is an extension of IB2 that employs a **"wait and see"** evidence-gathering method to decide which of the saved instances are expected to perform well during classification. In other words, instead of trusting every misclassified instance (which could simply be noise), IB3 keeps track of how useful each saved instance proves to be and relies only on those expected to perform well. This is how the family addresses noise tolerance.

The lecture closes this part by assigning a reading: *Instance-based learning algorithms* by D. W. Aha, D. Kibler and M. K. Albert, Machine Learning 6, 37–66 (1991). Sections 1 and 2 (pages 37 to 48) are required; the remaining sections are optional.

## 4. k-nearest neighbor (k-NN)

### 4.1 The algorithm

k-NN generalizes the nearest neighbor rule by consulting not one but **k** stored examples. Using the four ingredients of section 3.2, the lecture specifies it as follows: the distance measure is typically Euclidean; the number of neighbors is k, a predefined positive integer that is typically small and odd; the weighting function is optional and by default unused (all neighbors count equally); and the neighbors are combined by a **vote** (or an average, for regression).

The **training method** is simply to save the training examples. At **prediction time**, the algorithm finds the k training examples closest to the test example x, and then:

- for **classification** (the output is a class), it predicts the most frequent class among the labels y\_i of those k neighbors;
- for **regression** (the output is a numeric value), it predicts the average of the y\_i values of the k neighbors.

The slides name three directions in which the basic method can be improved: weighting the examples in the neighborhood, measuring "closeness" better, and finding close examples quickly in a large training set (the last matters because naive search compares the query with every stored example).

### 4.2 Choosing k

The value of k controls how local the approximation is, and the lecture describes the trade-off from both sides. A **small k** gives a flexible decision boundary that captures the fine structure of the problem: it has low bias and high variance, and it is sensitive to noise. A **large k** gives a smoother boundary that is less sensitive to noise (in particular class noise, meaning mislabelled examples), but it has higher bias and lower variance and can ignore local structure. In a binary classification problem it helps to choose an odd k, since that avoids tied votes.

There is no universally best k: the useful value depends on the sample size, the amount of noise, the metric and the class balance. The slides therefore insist that k should be **selected by validation, not from the test set**: compare candidate values using cross-validation (a hyper-parameter optimization technique) and keep the one that performs best on the validation folds.

### 4.3 When to consider nearest neighbor methods

Nearest neighbor algorithms fit problems in which instances map to points in ℝ^n, with not many more than about 20 attributes per instance, and where there is plenty of training data. Their advantages are that training is very fast, that they can learn complex target functions, and that they do not lose information, since every training example is kept. Their disadvantages, which the lecture first leaves as a question and then develops, are slow queries, large storage needs, and vulnerability to irrelevant attributes (section 4.6).

### 4.4 Normalizing the data

Because k-NN is built on distances, attributes measured on large scales can swamp the others, which is why the slides present two ways of keeping the data in **normalized form**. In both, the attribute is rescaled one attribute (column) at a time.

The first is **standardization** (the z-score): subtract the attribute's mean and divide by its standard deviation, so that each attribute ends up with mean 0 and standard deviation 1.

```latex
x_t' = \frac{x_t - \bar{x}_t}{\sigma_t}
```

Here x\_t is the value of the t-th attribute, \\bar{x}\_t is the mean of that attribute over the data, and σ\_t is its standard deviation. The second is **min-max rescaling**, which maps the range of the attribute onto \[0, 1\] (or \[−1, 1\]):

```latex
x_t' = \frac{x_t - \min}{\max - \min}
```

where min and max are the smallest and largest values of the t-th attribute. Standardization is not bounded to a fixed interval but is less affected by a single extreme value fixing the range; min-max gives a fixed range (this contrast is a supplementary comment, not on the slides). The key practical point is that the same transformation, with the statistics computed from the training data, must be applied to the query before distances are computed.

### 4.5 Worked example: is this painting a Mondrian?

The lecture works through a small classification problem. The task is to decide whether a painting is a Mondrian (a painting in the style of Piet Mondrian: a grid of black lines enclosing rectangles of flat colour). Seven paintings have known labels, and each is described by four numeric attributes: the number of lines, the number of line types, the number of rectangles and the number of colours. The eighth painting is the query (the slide marks it "Eight ?").

| Painting | Lines | Line types | Rectangles | Colours | Mondrian? |
| --- | --- | --- | --- | --- | --- |
| 1 | 6 | 1 | 10 | 4 | No |
| 2 | 4 | 2 | 8 | 5 | No |
| 3 | 5 | 2 | 7 | 4 | Yes |
| 4 | 5 | 1 | 8 | 4 | Yes |
| 5 | 5 | 1 | 10 | 5 | No |
| 6 | 6 | 1 | 8 | 6 | Yes |
| 7 | 7 | 1 | 14 | 5 | No |
| 8 (query) | 7 | 2 | 9 | 4 | ? |

The attributes have very different ranges (the number of rectangles varies much more than the number of line types), so the data are first standardized. The slide's values (for example 0.632 for the number of lines of painting 1) are reproduced when the standard deviation is computed with the population formula (dividing by n), so that is the convention used. Standardization gives, for the query, the vector (1.739, 1.581, −0.131, −1.021).

The Euclidean distance between the normalized query and each normalized training painting, and the resulting ranking, is:

| Painting | Distance to the query | Class | Rank |
| --- | --- | --- | --- |
| 3 | 2.395 | Yes | 1 |
| 1 | 2.517 | No | 2 |
| 4 | 3.164 | Yes | 3 |
| 5 | 3.472 | No | 4 |
| 7 | 3.490 | No | 5 |
| 2 | 3.644 | No | 6 |
| 6 | 3.808 | Yes | 7 |

Now the prediction depends on k. With **1-NN** the closest painting is number 3, so the answer is *Yes*. With **3-NN** the three closest are 3 (Yes), 1 (No) and 4 (Yes), so the majority is *Yes*. With **5-NN** we add paintings 5 and 7, both *No*, giving three No against two Yes, so the answer flips to *No*. With **7-NN** every training example votes, giving four No against three Yes, so the answer is *No*. The example makes the earlier discussion of k concrete: the same query receives different answers as k grows, and no value of k can be declared correct without validation. It also shows that with k equal to the training set size the method degenerates into predicting the overall majority class.

### 4.6 Distance-weighted k-NN

In plain k-NN, the k-th neighbor, which may be far away, has as much say as the nearest one. It is natural to weight nearer neighbors more heavily. The slides propose a typical weight equal to the inverse of the squared distance, and the prediction becomes a weighted average of the neighbors' outputs:

```latex
f(x_q) := \frac{\sum_{i=1}^{k} w_i\, f(x_i)}{\sum_{i=1}^{k} w_i}, \qquad w_i = \frac{1}{d(x_q, x_i)^2}
```

The numerator adds up the neighbors' outputs f(x\_i), each multiplied by its weight w\_i; the denominator adds up the weights so that the result is a proper average. A neighbor very close to the query has a large w\_i and dominates; a distant one contributes little. The weighted algorithm can be used for classification or regression (for classification, the weights are added up per class, which is the weighted version of the vote; this reading is supplementary).

A useful consequence is that, with weights, one can extend the method from the k nearest neighbors to **all** data items, since far-away points get tiny weights anyway. The slides call the version that keeps only k elements a **local weighted method**, and the version that uses all data items a **global weighted method**.

### 4.7 Problems and limitations

The lecture gathers several issues that must be considered when using k-NN.

- **Choice of k.** Discussed in 4.2: small k captures fine structure, large k tolerates noise.
- **Skewed class distributions.** Majority voting can be problematic when the classes are unbalanced: instances of the more frequent class tend to dominate the prediction for new examples, simply because they are more likely to be among any query's neighbors.
- **Irrelevant features.** In a large feature set, irrelevant features tend to degrade performance, because they contribute to the distance without carrying information, so neighbors that are similar in the relevant attributes can look far apart. The slides recommend statistical methods such as PCA or cross-validation to remove irrelevant attributes.
- **A single metric for everything.** The simple model, where all instances are treated equally under one distance metric, may be inadequate.
- **Cost.** Query time is slow and storage requirements are large, as in all lazy learners.

### 4.8 The curse of dimensionality

Nearest neighbor methods are easily misled when the space X has many dimensions, and intuitions formed in two or three dimensions do not carry over. The slides call this the **curse of dimensionality**: as the number of dimensions grows, the volume of the space grows so fast that the available data become sparse; equivalently, the number of features is too large relative to the number of training samples. The consequence is a poor generalization ability of the classifier, because the "nearest" examples are no longer really near.

The figure on slide 44 illustrates this with random points in the unit hypercube. In each dimension the red region covers the lower half of the range (0 to 0.5) along every axis. In one dimension that region captures 42% of the data, in two dimensions 14%, in three dimensions 7% and in four dimensions only 3%. The region looks "half of the space" along each axis, but its volume shrinks by half with each added dimension, so it contains an ever smaller fraction of a fixed-size sample. (The exact percentages come from one random sample; the underlying trend is that the fraction falls roughly as 0.5 to the power d, an interpretation added here.) To find neighbors that are close in all dimensions, a neighborhood must therefore be enlarged until it is no longer local.

### 4.9 A feature policy for distance-based learners

The lecture concludes the k-NN part with a checklist, summarized by the sentence "before fitting a nearest-neighbour model, decide what distance should mean". The four steps are to **scale** numeric features (standardize or rescale, so units do not dominate), to **encode** categorical variables with a distance that matches their meaning, to **select** features by removing irrelevant or redundant attributes that add noise, and to **validate**, choosing the preprocessing and k inside cross-validation using the training fold only. The key idea is that preprocessing is part of the model, because it defines the neighborhood.

## 5. Case-based reasoning (CBR)

The lecture's last topic is case-based reasoning. It stresses that the course focuses on the basic principle rather than on specific applications or tools. In brief, CBR is an advanced form of instance-based learning applied to more complex instance objects: the objects may include complex structural descriptions of cases and even adaptation rules, and its power comes from the organization and content of the cases themselves.

### 5.1 Motivation: how people solve problems

The slides motivate CBR with everyday reasoning. Suppose a car stops. A driver may think: last time this happened, there was no petrol. Is there petrol now? Yes. Then, remembering that another time the tyre was punctured, the driver checks the tyre. This is the normal thought process of a human faced with a problem similar to one faced before.

There are other ways to solve problems, and the lecture contrasts them. One is to know the steps to apply, for example going from symptoms to a plausible diagnosis. But this does not always rely on causal knowledge, and indeed the causal direction runs the other way: diseases cause symptoms, whereas symptoms do not cause diseases. An expert uses the same "book learning" as a novice but quickly selects the right knowledge to apply, and relies on **heuristic knowledge**, rules of thumb of the kind "I don't know why this works but it does, so I'll use it again". Such knowledge is difficult to elicit from experts. A different route is to remember how we solved a similar problem in the past. That is **case-based reasoning**: memory-based problem solving, or re-use of past experiences. The slides observe that experts often find it easier to relate stories about past cases than to formulate rules.

Many professions work this way. In medicine, a doctor remembers previous patients, especially for rare combinations of symptoms. In law, English and US law depends on precedent, so case histories are consulted. In management, decisions are often based on past rulings, and in finance, performance is predicted from past results.

### 5.2 Definitions, history and assumptions

The slides quote several definitions. Leake (1996) describes CBR as *reasoning by remembering*. Riesbeck and Schank (1989) say that a case-based reasoner solves new problems by adapting solutions that were used to solve old problems. Kolodner (1993) stresses that CBR covers both the ways people use cases to solve problems and the ways we can make machines use them, and Aamodt and Plaza (1994) call it a recent approach to problem solving and learning. Put together, CBR is a methodology to model human reasoning and thinking and also a methodology for building intelligent computer systems.

"CBR in a nutshell" is: store previous experience (cases) in memory; to solve a new problem, **retrieve** similar experience about similar situations from memory, **reuse** it in the context of the new situation (completely, partially, or adapted to the differences), and **store** the new experience in memory, which is the *learning* step.

On history, the slides place the roots of CBR in Roger Schank's work on dynamic memory in 1983, with other trails coming from analogical reasoning (1990) and from problem solving and experimental learning in philosophy and psychology. The first CBR system, CYRUS, was developed by Janet Kolodner at Yale University in 1983.

CBR relies on assumptions. The **main assumption** is that *similar problems have similar solutions*; the slides' example is that an aspirin can be taken for any mild pain. Their figure shows this as two spaces, a space of problems (P) and a space of solutions (S), with dashed lines mapping each problem to its solution; a new problem (the red question mark) lies near several known problems, and the solutions of those neighbors lie near each other, so the solution of the new problem is expected to lie in that same region. Two more assumptions are that **the world is a regular place** (what is true today will probably hold tomorrow, as when you take aspirin for a headache because it has always helped) and that **situations repeat** (if they did not, there would be no point in remembering them; for instance, it helps to remember how you found a parking space near a given restaurant).

Finally, the lecture separates two big families of tasks. **Classification tasks** are good for CBR: diagnosis (what type of fault is this?) and prediction or estimation (what happened when we saw this pattern before?). **Synthesis tasks** are harder for CBR: engineering design, planning and scheduling.

### 5.3 What is a case?

A **case** describes one particular situation and records several features and their specific values occurring in it. The slides stress that **a case is not a rule**: it is a concrete episode, not a generalization. Their running example, taken from R. Bergmann (University of Kaiserslautern), is the technical diagnosis of car faults. A case has a problem part (the symptoms) and a solution part. Case 1 describes a VW Golf II 1.6 L from 1993 whose front light does not work, with a battery voltage of 13.6 V, lights and light switch both in a good state; its solution is a diagnosis (front light fuse defect) and a repair (replace the front light fuse). Case 2 describes an Audi A6 from 1995 with the same symptom but a battery voltage of 12.9 V and damaged light surface; its diagnosis is a defective bulb and its repair is to replace the front light. Together they form a small **case base**: each case describes a particular situation and all cases are independent of one another.

How cases are represented depends on the task. A **flat feature-value list**, as above, is easy to store and retrieve and is sometimes sufficient. An **object-oriented representation** treats a case as a collection of objects (instances of classes) and is required for complex and structured objects. For special tasks there are graph representations (a case is a set of nodes and arcs), plans (a case is a partially ordered set of actions) and predicate logic (a case is a set of atomic formulas). The choice depends on the domain and task requirements and on the structure of the case data already available.

A new problem is represented in the same way, as **a case without a solution part**. We make several observations about the current situation and these define the problem; not all feature values need to be known. On the slides, the new problem is a brake light that does not work in an Audi 80 from 1989, with a battery voltage of 12.6 V and the state of the lights OK.

### 5.4 The CBR cycle

The CBR process is a cyclic procedure with **four phases**, as described by Aamodt and Plaza (1994): **Retrieve**, **Reuse**, **Revise** and **Retain**. A new problem is introduced and, during retrieval, it is matched against the problems of the previous cases by computing a similarity function; the most similar problem and its stored solution are found. If the proposed solution does not meet the requirements of the new situation, adaptation occurs in the reuse phase and a new solution is created. The proposed solution is then revised. Finally, the confirmed solution and the new problem together form a new case that is incorporated in the case base during the learning step (the retain phase). In this way a CBR system becomes a better reasoner over time, since its capability improves as the stored experience is extended.

&#91;embedded content: CBR cycle · 4 phases around the case base\]

The cycle runs Retrieve, Reuse, Revise, Retain. Each phase works through the case base, and the dashed line shows a retained case becoming available for later problems.

In the slides' diagram of the cycle, the case base sits in the centre and every phase reads from or writes to it. The case base is not merely a list of cases: it is drawn as four overlapping kinds of knowledge, namely **case knowledge** (the stored cases), **similarity knowledge** (how to compare cases), **adaptation knowledge** (how to modify solutions) and **vocabulary knowledge** (the terms and features used to describe cases). In terms of system components, the lecture lists the case base (the database of previous cases, i.e. experience), the retrieval of relevant cases (an index for the cases in the library, matching the most similar case or cases, and retrieving their solutions) and the adaptation of solutions (altering the retrieved solutions to reflect the differences between the new case and the retrieved ones).

### 5.5 Retrieve: finding similar cases

Retrieval compares the new problem with each case and selects the most similar. **Similarity is the most important concept in CBR**, and it raises two questions: when are two cases similar, and how are cases ranked according to similarity? The purpose of the similarity measure is practical: to select cases that can be adapted easily to the current problem, or that have (nearly) the same solution as the current problem. This rests on the basic assumption that similar problems have similar solutions, so the **degree of similarity stands for the utility, or reusability, of a solution**. The goal of similarity modelling is therefore to provide a good approximation of real reusability that is also easy to compute.

The usual retrieval strategy is nearest neighbor. The slides illustrate k-NN retrieval with an analogy to scoring in bowls or curling: concentric rings are drawn around the query (the black dot) and the cases are ranked by the ring they fall in; with 1-NN only the innermost case is used and with 5-NN the five nearest are used.

Similarity is modelled differently depending on the case representation. The slides define a **similarity measure** as a function that compares two cases, sim: Case × Case → \[0, 1\]. A **local similarity** measure works at the feature level, and its value depends on the feature values. A **global similarity** measure works at the case (object) level; it combines the local similarities and takes care of the different importance of the attributes by giving them weights. (Other approaches are sub-graph isomorphism for graph representations and logical inference.)

The car example shows how a weighted average works. In the slides, important features get weight 6 (the problem description, the battery voltage and the state of the lights) and less important ones weight 1 (the car model and the year), for a total weight of 20. In symbols:

```latex
sim(q, c) = \frac{\sum_{i} w_i \; sim_i(q_i, c_i)}{\sum_{i} w_i}
```

where q is the new problem, c a stored case, sim\_i the local similarity on feature i and w\_i that feature's weight. For case 1 the local similarities are 0.8 (the symptom: brake light against front light), 0.4 (car), 0.6 (year), 0.9 (battery voltage) and 1.0 (state of lights), so the global similarity is (6×0.8 + 1×0.4 + 1×0.6 + 6×0.9 + 6×1.0) / 20 = 17.2 / 20 = **0.86**. For case 2 the local similarities are 0.8, 0.8, 0.4, 0.95 and 0 (the state of the lights is OK in the new problem but surface-damaged in case 2), giving (6×0.8 + 1×0.8 + 1×0.4 + 6×0.95 + 6×0) / 20 = 11.7 / 20 = **0.585**. Case 1 is therefore retrieved. Note how weighting matters: case 2 matches the car model better, but it mismatches on a heavily weighted feature, so it loses. (The slides write "break light" for the new problem's symptom; the context makes clear it means the brake light.)

Retrieval must also be efficient, which is essential for large case bases. The organization of the case base depends on the case representation and its size: linear lists are acceptable only for small case bases, while large ones need index structures such as kd-trees, retrieval nets or discrimination nets. Cases can be stored in databases (for large case bases, or if they are shared with other applications) or in main memory (for small, unshared case bases).

### 5.6 Reuse: using and adapting the retrieved solution

If a single solution has been retrieved, it can simply be re-used. If several have been retrieved, the system can take a vote or an average of the retrieved solutions, weighted by their ranking or their similarity. In **iterative retrieval**, the components of the solution are solved one at a time.

Often the retrieved solution must be changed, which is **adaptation**. There are three levels. **Null adaptation** just copies the retrieved solution and is used by CBR-Lite systems. In **manual or interactive adaptation** the user adapts the solution (the slides ask whether adapting is easier than solving from scratch). In **automated adaptation** the CBR system adapts the solution itself, which requires adaptation knowledge. The automated methods are:

- **Substitution:** change some parts of the retrieved solution; this is the simplest and most common form.
- **Transformation:** alter the structure of the solution.
- **Generative adaptation:** replay the method that derived the retrieved solution on the new problem; this is the most complex form.

Three examples illustrate this. CHEF (Hammond, 1990) is a CBR system that plans Szechuan recipes. With *substitution*, if the retrieved recipe contains beef and broccoli but the new menu requires chicken and snow peas, the ingredients are replaced (chicken for beef, snow peas for broccoli). With *transformation*, steps are added, changed or removed: a skinning step is added for chicken, which was not done for beef. In the car diagnosis example, the new problem is a Ford Fiesta (1997, battery 9.2 V, headlights undamaged, headlight switch unknown) whose brake light does not work. The retrieved case says "headlight fuse blown, replace headlight fuse"; since the symptoms, faults and repairs for brake lights are analogous to those for headlights, substitution turns this into "brake light fuse blown, replace brake light fuse". In a planning example, train journeys and flights are analogous, but flights need a check-in step added, which is a transformation.

### 5.7 Revise: verifying and correcting the solution

The revise phase checks the proposed solution. There may be no revise phase at all, or the solution may be verified by computer simulation, or evaluated in the real world. The criteria for revision are the correctness of the solution, its quality, and other factors such as user preferences. If the solution fails, it is corrected, and the corrected solution is what gets stored.

### 5.8 Retain: learning from problem solving

In the retain phase, the following can be learned: the new experience, retained as a new case; improved similarity assessment and feature importance; a better organization or indexing of the case base, to improve efficiency; and knowledge for solution adaptation. A CBR system can also learn to **forget** cases, either for efficiency or because they are out of date. The slides warn that deleting an old case needs care: old is not necessarily bad, and removing a case may leave a gap in the coverage of problems.

The lecture finally shows an extended version of the cycle called the **ACBR cycle**. It adds a **Review** step, split into *forget* and *update goodness*, which acts on the case memory after the four phases and keeps track of how good each stored case is. Update goodness revises a goodness value (the G in the diagram) attached to the cases involved in a problem: a case that keeps contributing to confirmed solutions gains value, and one that leads to poor solutions loses it. This value then informs the forget step, since low-goodness cases are the natural candidates for removal. The slides do not give a formula for goodness, so this reading is a supplementary interpretation of the diagram. The diagram uses symbols (for example C^P for the problem part and C^S for the solution part of a case, and G for goodness) that are not defined in the slides' text, so this description is limited to what the diagram visibly shows.

### 5.9 Strengths and weaknesses of CBR

The advantages of CBR are that solutions are proposed quickly (derivation from scratch is avoided); that domains do not need to be completely understood; that cases are useful for open-ended and ill-defined concepts; and that cases highlight the important features. Its disadvantages are that old cases may be poor, the case library may be biased, the most appropriate cases may not be retrieved, and retrieval and adaptation knowledge are still needed.

Compared with other techniques, the slides list that CBR reduces the knowledge acquisition effort, requires less maintenance effort, improves problem-solving performance through reuse, makes use of existing data (for example in databases), improves over time and adapts to changes in the environment, and enjoys high user acceptance. They conclude that CBR has several advantages over traditional knowledge-based systems and applies to classification, diagnosis, decision support, planning, configuration, design and more. The assigned reading is Aamodt and Plaza (1994), *Case-Based Reasoning: Foundational Issues, Methodological Variations, and System Approaches*, AI Communications 7(1), pp. 35-59, with sections 1 to 3 (pages 1 to 9 of the reading) required and the rest optional.

## 6. Summary

Lazy learning stores training examples and postpones generalization until a query arrives, in contrast with eager learning, which builds a model up front; both solve the same task and differ in *when* generalization happens. The nearest neighbor rule assigns to a query the output of its closest stored example, and the Voronoi diagram is the geometry of that rule: each example owns the region of space closer to it than to any other, and the metric determines the shape of the regions. Instance-based learning (IB1, IB2, IB3) turns this into incremental algorithms that normalize attributes, handle missing values and save only useful instances. k-NN consults k neighbors, voting for classification and averaging for regression, optionally weighting by inverse squared distance; k must be chosen by validation, features must be scaled and selected, and high dimensionality is a threat. Case-based reasoning extends the idea to complex, structured cases and a four-phase cycle of retrieve, reuse, revise and retain, in which similarity, adaptation and retention of new experience become explicit design problems. All of these methods share one assumption: that similar problems have similar solutions.
