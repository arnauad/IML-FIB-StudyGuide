# Visualization (Theory 10): Study Notes

Nov 29, 2026 · @Arnau

## 1. Introduction to visualization

This lecture (Theory 10 of *Introduction to Machine Learning*, MSc in Artificial Intelligence, UPC/UB/URV) closes the unsupervised-learning block. Its objective is the **visualization of low-dimensional views of high-dimensional data**, and it is mainly devoted to two techniques: **Self-Organizing Maps (SOM)** and **Multi-Dimensional Scaling (MDS)**.

### 1.1 From data to wisdom

The lecture starts with four keywords: *data*, *information*, *knowledge* and *wisdom*. The slides ask the student to order them as logically as possible (the answer is given in the online session, so it is not on the slides), and the usual reading is the chain from raw data, to information, to knowledge, to wisdom (this ordering is a supplementary note, based on the standard data-information-knowledge-wisdom pyramid that the source book uses). One way of arriving at wisdom from data is the **synthesis** process. A related message is "information versus meaning": more bits of information (more entropy) does not mean more meaning; the slides quote "less (info) is more (meaning)" and show examples ordered by descending meaning (the images are not legible in the text, so only the message is reported here). Good visualization therefore reduces the amount of information so that what remains carries meaning.

### 1.2 What visualization is

**Visualization** is the study of the visual representation of data. Its main goal is to communicate information clearly and effectively through graphical means. The slides distinguish **data visualization** from **model visualization**: the data can be displayed with a tool (the slide's example is an OLAP tool), or one can visualize a model, for instance showing in 3D three factors of interest of a factor analysis solution (examples from Alfredo Vellido's UPC course).

### 1.3 How to visualize data of high dimensionality

When the data have many (even very many) variables, three strategies are proposed:

1. **Eliminate dimensions**: remove variables that are redundant or uninformative, which alleviates part of the problem.
2. **Divide and conquer**: the classic approach of producing multiple visualizations of low dimensionality. The slide's example shows several 2-D plots of the Iris data, each for a pair of variables.
3. **Latent and projection models**, which are the focus of this lecture.

Under this third heading the slides group the methods: **projection** (dimensionality compression, e.g. MDS, plus coding of similarity information), **clustering** (finding grouping structure in the data, also coding similarity information; the slide lists PCA as an example, which is how the slide is written), and **SOM and Generative Topographic Mapping (GTM)**, which combine a latent representation with clustering.

### 1.4 Projection and distortion

A projection represents the data in fewer than four dimensions so that the distance and neighborhood relations between the multi-dimensional points are faithfully preserved. It is impossible to preserve the information integrally, and some scale normalization is required. Projections can be linear or non-linear. Many projection methods are based on **inter-point distances**: with d\_x the distance in the original space, d\_y the distance in the projection space and h a neighborhood function, each method minimizes an inherent projection distortion E, whose form changes from method to method:

| Method | Distortion E (summed over pairs of points) |
| --- | --- |
| MDS, PCA | (d\_x - d\_y)^2 |
| Sammon's projection | (d\_x - d\_y)^2 / d\_x |
| CCA | (d\_x - d\_y)^2 e^(-d\_y) |
| SOM | d\_x^2 h(d\_y) |

The differences are easy to read. MDS and PCA penalize all errors in distances equally. Sammon's projection divides by the original distance, so errors between close points weigh more and local structure is favored. CCA multiplies by a factor that decays with the projected distance, which again emphasizes small distances in the projection. SOM weights the original distances by the neighborhood function of the projected distance. The slide compares the projections of the same data set by PCA, Sammon's projection and CCA as three scatter plots (the shapes are not described in the text).

## 2. Self-Organizing Maps (SOM)

### 2.1 Idea and biological inspiration

SOMs were proposed by T. Kohonen in 1982 as simplified models of the **cortical maps** of the brain. In the cortex, things that are near in the outside world are linked to areas that are near in the cortex, and these areas form two-dimensional maps in which neighboring areas represent neighboring areas of the sensory input space. Kohonen describes the SOM as a "visualization and analysis tool for high-dimensional data". It is an **unsupervised artificial neural network** that belongs to the family of **competitive learning** networks. Its applications are clustering, dimensionality reduction, classification, feature extraction (the Self-Organized Feature Map) and visualization.

The purpose of a SOM is to map a multi-dimensional input space onto a **topology-preserving map of neurons**: neighboring neurons should respond to similar input patterns. The topological structure of the output layer is often two- or three-dimensional. The network has an input layer (one unit per input variable) fully connected to the output layer (the map).

### 2.2 Output layer, topology and neighborhood

The slides show two usual output-layer structures: a **one-dimensional** chain of neurons (where all units are connected to determine the winner) and a **two-dimensional** grid, where the connections are omitted and only the neighborhood relations are shown. The activation of a neuron spreads over its direct neighborhood, so that the neighbors become sensitive to the same input patterns. Distance on the grid is measured with the block distance, which defines the first neighborhood (direct neighbors), the second neighborhood, and so on. The size of the neighborhood is initially large and **shrinks over time**, which makes the network specialize.

### 2.3 Neurons, winner and adaptation

Each neuron is assigned a **weight vector** with the same dimensionality as the input space. Each input pattern is compared with every weight vector, using a distance such as the Euclidean distance, and the closest neuron is selected as the **winning neuron** (the best matching unit). During training the winner and its neighborhood adapt: their weight vectors are moved closer to the input pattern that caused the activation. The size of the adaptation is controlled by a **learning parameter that decays over time**. The words in the summary slide capture the two ingredients: *competitive* learning (the winner takes most, if not all) and *cooperative* learning (through the neighborhood function, neighbors learn too).

### 2.4 Evaluating a SOM: two errors

The **quantization error** measures how well the neurons represent the input patterns. There is always some difference between an input pattern and the neuron it is mapped to; the error is computed by summing the distances between each input pattern and the neuron to which it is mapped (smaller is better). The **topological error** evaluates the complexity of the output space: it counts the number of times the second closest neuron in the input space is *not* mapped into the neighborhood of the winning neuron in the output space. A high topological error may indicate that the classification problem is complex, or that the training was not adequate and the network is "folded" (the map twists over itself). The slide illustrates this with a small grid diagram.

### 2.5 Training phases

Before training, the neurons may be initialized randomly. Training has two parts. In the **unfolding phase** the neurons are spread out and pulled towards the general area of the input space where they will stay. In the **fine-tuning phase** the SOM matches the neurons as far as possible to the input patterns, which decreases the quantization error. The slides show two illustrations: a one-dimensional chain of neurons learning a triangular two-dimensional input space, snapshots at 0, 20, 100, 1000, 10000 and 25000 steps, and a two-dimensional grid learning a square input space. In both, the map starts as a tangle near the center and gradually unfolds to cover the input space (a description of the pictures, whose details are not legible in text).

### 2.6 The SOM algorithm

For an n-dimensional input space and m output neurons:

1. Choose a random weight vector w\_i for each neuron i = 1, ..., m.
2. For each input, choose a random input x and do steps 3 to 5.
3. Calculate the distance between the pattern and all neurons (usually Euclidean).
4. Determine the winner neuron k, the one with the smallest distance between its weight vector and x.
5. Update the weight vectors of all neurons i in the neighborhood of k, shifting them towards x.
6. If the convergence criterion is met, stop; otherwise narrow the neighborhood function and the learning parameter and return to step 2.

The update rule of step 5 is:

```latex
w_i := w_i + \alpha \cdot \varphi(i,k) \cdot (x - w_i)
```

where alpha is the learning parameter, which decreases over time, and phi(i, k) is the **neighborhood function**, which indicates how closely neurons i and k are connected in the output layer. It is usually a Gaussian function of the distance between the two neurons' positions in the layer: equal to 1 for the winner itself and decreasing with distance. When phi is 1 for the winner and 0 for the rest, only the winner moves, which is the K-Means-like case; this is why the summary says that K-Means is a special case of SOM. Each pass through the whole data set is an **epoch**.

### 2.7 Worked example (Fausett, 1994)

The example uses n = 4 input variables, m = 2 output neurons and four training samples: i1 = (1, 1, 0, 0), i2 = (0, 0, 0, 1), i3 = (1, 0, 0, 0) and i4 = (0, 0, 1, 1). The slide first gives the pairwise Minkowski distances (r = 1, i.e. Manhattan) between the samples and asks what to expect from the SOM:

|  | i1 | i2 | i3 | i4 |
| --- | --- | --- | --- | --- |
| i1 | 0 | 3 | 1 | 4 |
| i2 | 3 | 0 | 2 | 1 |
| i3 | 1 | 2 | 0 | 3 |
| i4 | 4 | 1 | 3 | 0 |

The distances suggest two natural groups: i1 and i3 are close to each other (distance 1), and so are i2 and i4 (distance 1). The setup is: neighborhood function 0 (only the winner is updated), learning rate 0.6 at first, and initial weights N1 = (0.2, 0.6, 0.5, 0.9) and N2 = (0.8, 0.4, 0.7, 0.3). The update is w(t+1) = w(t) + 0.6 (x - w) = 0.4 w + 0.6 x.

*First update, sample i1.* The Euclidean distance from i1 to N1 is about 1.36 and to N2 about 0.99 (the slide leaves these blank; computed here), so N2 wins and moves to (0.92, 0.76, 0.28, 0.12); N1 is unchanged.

*Second update, sample i2.* The distances are about 0.81 to N1 and 1.51 to N2, so N1 wins and moves to (0.08, 0.24, 0.20, 0.96).

The slides leave i3 and i4 as an exercise. Following the same rule, i3 is closest to N2 (about 0.82 against 1.37) and i4 is closest to N1 (about 0.84 against 1.65), so N2 and N1 are updated again (supplementary calculation). After the first epoch the learning rate is updated to 0.3 and the second epoch starts; the process ends when the number of iterations is reached. After many iterations the weights are N1 = (0, 0, 0.5, 1) and N2 = (1, 0.5, 0, 0). Samples i1 and i3 therefore cluster with neuron 2, and samples i2 and i4 with neuron 1, which is the grouping the distances suggested. Each weight vector has become a kind of prototype: N1 looks like the average of i2 and i4, and N2 like the average of i1 and i3.

### 2.8 Summary of SOM and reading

SOMs (Kohonen maps) are unsupervised neural networks that combine cooperative learning (neighborhood function) and competitive learning (winner takes most). Discretization (in the form of network grids) and projection are done simultaneously, giving a topology-preserving mapping from the high-dimensional space to the map units. A SOM can generalize, and K-Means is a special case of SOM. Two videos are linked in the slides, and the reading is *An introduction to Self-Organizing Maps* (pages 299 to 315); the formulas need not be memorized, but the concepts and what the algorithm does must be understood.

## 3. Multi-Dimensional Scaling (MDS)

### 3.1 Idea

The slides quote the motivation of MDS: if you are interested in how certain objects relate to each other and would like to present these relationships as a map, MDS is the technique you need. The goal of an MDS analysis is to find a **spatial configuration of objects when all that is known is some measure of their (dis)similarity**. MDS is generally regarded as exploratory data analysis: it reduces large amounts of data into easy-to-visualize structures and attempts to find structure (a visual representation) in a set of distance measures between objects or instances, showing how they are related perceptually. It does so by assigning each instance a location in space such that the distances between points match the dissimilarities as closely as possible: similar objects end up as close points and dissimilar objects as far-apart points.

The classic illustration is a table of distances between nine US cities (Boston, New York, Washington DC, Miami, Chicago, Seattle, San Francisco, Los Angeles, Denver; the matrix is symmetric, with zeros on the diagonal). MDS turns this table into a two-dimensional map in which New York and Boston form a visible cluster, Seattle and San Francisco lie together on one side and Miami lies far away on its own. The two recovered dimensions can be read as north/south and east/west, even though MDS was never told about geography. This shows the main use of the technique: the map is rebuilt from distances alone.

### 3.2 The data of MDS

The input is a set of similarities, dissimilarities, distances or **proximities** between pairs of objects. Whether the data are similarities or dissimilarities depends on the scale used. On a **dissimilarity scale** a low number means high similarity and a high number means high dissimilarity; a **similarity scale** is the opposite. The slide's example: asked on a scale from 1 to 9 (1 being the same and 9 completely different) how similar chocolate bars A and B are, the answer is on a dissimilarity scale.

### 3.3 Taxonomy of MDS

MDS models are classified by two criteria:

1. **Type of proximities.** *Metric* (quantitative) MDS uses quantitative, interval-type information about the proximities, such as the distances between cities. *Non-metric* (qualitative) MDS uses qualitative, nominal or ordinal information, such as a rank order.
2. **Number of proximity matrices** (the proximity matrix is the input of MDS). **Classical MDS** uses one proximity matrix (metric or non-metric); **replicated MDS** uses several matrices; **weighted MDS** (individual difference scaling) aggregates the proximities and the individual differences in a common MDS space.

The course concentrates on **classical MDS**; the reading is *An introduction to MDS* (pages 4 to 12). The summary slide adds a further taxonomy: **metric MDS** assumes the input is an item-item distance matrix and, analogously to PCA, solves an eigenvector problem to find the locations that minimize the distortion of the distance matrix, seeking Euclidean distances that approximate the given distances; **generalized MDS (GMDS)** is a superset of metric MDS that allows non-Euclidean target distances; and **non-metric MDS** finds a non-parametric monotonic relationship between the dissimilarities in the item-item matrix and the Euclidean distances between items, together with the location of each item in the low-dimensional space.

### 3.4 The MDS model

Classical MDS uses Euclidean principles to model proximities in geometrical space. The distance between points i and j is

```latex
d_{ij} = \sqrt{\sum_{a} (x_{ia} - x_{ja})^2}
```

where x\_ia and x\_ja are the coordinates of points i and j on dimension a. The modeled Euclidean distances are related to the observed proximities delta\_ij by a transformation f, so that most MDS models assume the data have the form delta\_ij = f(d\_ij). All MDS algorithms are a variation of this idea: find the coordinates whose distances best reproduce the proximities.

### 3.5 The classical MDS algorithm

The slides give four steps (they say "we assume known a coordinate matrix X", which reads as the target to be obtained; the algorithm in fact only needs the proximities):

1. Set up the matrix of **squared proximities**, P2, whose entries are the squared proximities.
2. Apply **double centering**: B = -1/2 J P2 J, where J = I - (1/n) 1 1' is the centering matrix and n is the number of objects. J subtracts the mean of each row and each column, which moves the origin to the center of the configuration and turns squared distances into inner products.
3. Extract the **m largest positive eigenvalues** of B and the corresponding m eigenvectors.
4. The m-dimensional configuration of the n objects is the coordinate matrix X = E\_m times the square root of Lambda\_m, where E\_m holds the m eigenvectors and Lambda\_m is the diagonal matrix of the m eigenvalues.

```latex
B = -\tfrac{1}{2} J P^{(2)} J, \qquad J = I - \tfrac{1}{n} \mathbf{1}\mathbf{1}', \qquad X = E_m \Lambda_m^{1/2}
```

The link with PCA is that both solve an eigenproblem and keep the largest eigenvalues; the difference is the input (a distance matrix instead of a data matrix).

### 3.6 Worked example: four cities

The slides use the distances (the slide gives no unit) between four cities, labelled cph, aar, ode and aal (the labels suggest Copenhagen, Aarhus, Odense and Aalborg; the slides do not spell this out):

|  | cph | aar | ode | aal |
| --- | --- | --- | --- | --- |
| cph | 0 | 93 | 82 | 133 |
| aar | 93 | 0 | 52 | 60 |
| ode | 82 | 52 | 0 | 111 |
| aal | 133 | 60 | 111 | 0 |

**Step 1.** Squaring each entry gives P2 with rows (0, 8649, 6724, 17689), (8649, 0, 2704, 3600), (6724, 2704, 0, 12321) and (17689, 3600, 12321, 0); for instance 93 squared is 8649.

**Step 2.** With n = 4, J has 0.75 on the diagonal and -0.25 elsewhere. Double centering gives the matrix B with first row (5035.06, -1553.06, 258.94, -3740.94), second row (-1553.06, 507.81, 5.31, 1039.94), third row (258.94, 5.31, 2206.81, -2471.06) and fourth row (-3740.94, 1039.94, -2471.06, 5172.06).

**Step 3.** The two largest eigenvalues are 9724.168 and 3160.986, with eigenvectors (-0.637, 0.187, -0.253, 0.704) and (-0.586, 0.214, 0.706, -0.334).

**Step 4.** Each eigenvector is multiplied by the square root of its eigenvalue, giving the coordinates (dimension 1, dimension 2): cph (-62.83, -32.97), aar (18.40, 12.03), ode (-24.96, 39.71) and aal (69.39, -18.76). As a check, the distance between cph and aar in this map is about 93, as in the original table (supplementary calculation). The slide then plots these points as an MDS map with dimensions 1 and 2 as axes; in that plot the points appear mirrored compared to the numbers above (for instance cph on the right), which illustrates that the orientation of the axes is arbitrary.

### 3.7 Reading the output

The output of MDS is an MDS map (also called a perceptual map or spatial representation). It is read in terms of **clusters**, groupings in the map that may represent a domain or subdomain, and **dimensions**, hidden structures in the data (ordered groupings that explain the similarity between items). The axes are meaningless and the orientation is arbitrary. In theory the number of dimensions is unlimited, but in reality the number of dimensions that can be perceived and interpreted is limited.

### 3.8 Advantages and disadvantages

| Advantages | Disadvantages |
| --- | --- |
| Does not require assumptions of linearity, metricity or multivariate normality | Provides a global measure of dis/similarity but little insight into subtleties |
| Can model non-linear relationships | With more dimensions it is hard to represent and understand; the model becomes as complicated as the data |
| A dimensional solution can be obtained from individuals, showing how they differ from the aggregate data | The meaning of the dimensions is determined subjectively |
| Reveals dimensions without the need for defined attributes |  |
| The emerging dimensions can be used in regression analysis to relate them to other variables |  |

## 4. Summary and key takeaways

Visualization aims to show low-dimensional views of high-dimensional data so that information is communicated clearly, and the lecture's two main tools both build a map that keeps the neighborhood relations of the data. A **SOM** is a Kohonen unsupervised neural network: each neuron holds a weight vector, the neuron closest to an input wins, and it and its shrinking neighborhood are pulled towards the input with a decaying learning rate; the result is a topology-preserving grid that clusters and projects at the same time, judged by its quantization and topological errors, and K-Means is a special case of it. **MDS** starts only from a matrix of proximities between objects and finds coordinates whose distances reproduce them; the classical version squares the distances, double-centers them, and takes the largest eigenvalues and eigenvectors of the result, in the same spirit as PCA. In both methods the distortion cannot be zero (information cannot be preserved integrally), the map axes have no intrinsic meaning in MDS, and interpreting what the clusters and dimensions mean is up to the analyst.
