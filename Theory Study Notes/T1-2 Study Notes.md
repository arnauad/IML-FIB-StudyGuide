# Introduction to Machine Learning (Theory 1 and 2): Study Notes

Dec 3, 2026 · @Arnau

## Part I. Introduction to Machine Learning (Theory 1)

These notes cover the first two lectures of *Introduction to Machine Learning* (MSc in Artificial Intelligence, UPC/UB/URV, Dr. Maria Salamó). Theory 1 gives the big picture: why machine learning is studied, what learning means, how a learning system is designed, where it is applied and how the field developed. Theory 2 (Part II) starts the technical work with supervised learning.

### 1.1 Why study machine learning?

The slides give three reasons. First, some systems are too difficult or too expensive to build by hand because they require detailed skills or knowledge tuned to one task; this is the **knowledge engineering bottleneck**, and learning from examples avoids it. Second, systems can **adapt and customize themselves to individual users** (personalization), for instance a personalized news or mail filter or a personalized tutoring system. Third, learning can **discover new knowledge in large databases** (data mining). The slide's examples are market basket analysis (the well-known diapers-and-beer association) and medical text mining (a chain linking migraines to calcium channel blockers to magnesium).

The slides also argue that "the time is ripe": many effective and efficient algorithms are available, there are large amounts of online data (a slide shows how much happens on the internet in one minute; the figure is an image and its numbers are not reproduced here), and large amounts of computational resources are available.

### 1.2 What learning is, and what machine learning is

Arthur Samuel (1959) defined machine learning as the field of study that gives the computer the ability to learn **without being explicitly programmed**. The slides start from the dictionary sense of learning (Webster): to gain knowledge, understanding or skill by study, instruction or experience. This covers learning a set of new facts, learning *how* to do something, and improving an ability already learned. Herbert Simon gave the working definition: learning is any process by which a system **improves performance from experience**.

The most used formal definition is by Tom Mitchell (1998): machine learning is the study of algorithms that, at some **task T**, improve their **performance P** based on **experience E**. A **well-defined learning task** is therefore a triple \<T, P, E>. The slides give two examples:

|  | Task T | Performance P | Experience E |
| --- | --- | --- | --- |
| Checkers | Playing checkers | Percentage of games won against an arbitrary opponent | Playing practice games against itself |
| Handwriting | Recognizing handwritten words | Percentage of words correctly classified | A database of human-labeled images of handwritten words |

An exercise then asks the student to identify T, P and E for an email program that watches which emails you mark as spam and learns to filter better. The three candidate statements are: watching you label emails as spam or not spam, the number (or fraction) of emails correctly classified, and classifying emails as spam or not spam. Matching them to the definition (the slides leave the answer to the student, so this is a supplementary solution): the experience E is watching you label emails, the performance P is the fraction correctly classified, and the task T is classifying emails as spam or not spam.

### 1.3 Designing a learning system

Building a learning system involves four choices: (1) the **training experience**; (2) exactly **what is to be learned**, the target function; (3) **how to represent** the target function; and (4) a **learning algorithm** that infers the target function from the experience. The slide's diagram shows the learner: the environment or experience provides training data to a machine learning algorithm, which outputs a hypothesis h; the hypothesis is tested on test data, and its performance is fed back as feedback to the learner.

Three questions frame a concrete problem. *What is the task?* The slides name classification, regression, and problem solving / planning / control. *How is performance evaluated?* Through classification accuracy (or error), solution correctness, solution quality (length, efficiency) or speed of performance. *How is experience represented?* For example as a neuron, a case, a tree, etc.

In **classification tasks** an object or event is assigned to one of a given finite set of categories. The slide's examples are medical diagnosis, credit card applications or transactions, fraud detection in e-commerce, worm detection in network packets, spam filtering, recommending books, movies, music or jokes, financial investments, DNA sequences, spoken words, handwritten letters and astronomical images. In **problem solving, planning and control** tasks the system performs actions in an environment to achieve a goal: solving calculus problems, playing checkers, chess or backgammon, balancing a pole, driving a car or a jeep, flying a plane, helicopter or rocket, controlling an elevator, a video-game character or a mobile robot.

### 1.4 The machine learning process

A typical project goes through data collection and preparation, feature selection, algorithm choice, parameter and model selection, training and evaluation, using the same training data / learning algorithm / test data / performance loop as in the design diagram. The slides link a long video on this process.

### 1.5 Influences and related disciplines

Machine learning draws on many fields. As **models of intelligence**: cognitive psychology (the process of human learning) and neurobiology (the brain and the neuron). On **knowledge and concepts**: cognitive psychology (what a concept is and how it is represented), mathematical logic (how concepts are combined and manipulated), statistics (which mathematical model represents them) and information theory (how they can be coded). The related disciplines listed are artificial intelligence, data mining, probability and statistics, information theory, numerical optimization, computational complexity theory, adaptive control theory, psychology (developmental and cognitive), neurobiology, linguistics and philosophy.

### 1.6 Paradigms of machine learning

The slides name three main paradigms: **supervised learning**, **unsupervised learning** and **semi-supervised learning**, plus others such as reinforcement learning, active learning and recommender systems. They are defined more precisely in Theory 2 (Part II). The summary map of the course places these under its main blocks: supervised learning (lazy learning, model selection, feature selection, kernel learning, perceptron, SVM, decision theory), unsupervised learning (cluster analysis, factor analysis, visualization with SOM and MDS), and machine learning in practice (applications of ML, recommender systems, bias and fairness).

### 1.7 Applications

Two application areas are developed. **Natural language processing** includes machine translation, automatic summarization, sentiment analysis and question answering. **Recommender systems** are personalized information systems that provide recommendations, i.e. suggestions for items likely to be of use to a user (Burke, 2007). Recommendation can be seen as a **prediction problem** (Celma and Lamere, 2007): predict the items a user might be interested in by computing similarity between objects, either **user-user** or **item-item**, and forming predictions from those similarities. A slide shows where recommender systems are used (an image of examples).

### 1.8 A brief history

The slides summarize the history of ML as a timeline by decades (the suggested reading is a brief history of machine learning on dataversity.net):

| Decade | Theme | Highlights listed |
| --- | --- | --- |
| 1950s | Early ideas that machines can learn | Samuel's checker player, Selfridge's Pandemonium |
| 1960s | Neural networks and theoretical foundations | Perceptron (Rosenblatt), pattern recognition, learning in the limit theory, Minsky and Papert show limitations of the perceptron |
| 1970s | Symbolic AI and expert systems | Symbolic concept induction, Winston's arch learner, expert systems and the knowledge acquisition bottleneck, Quinlan's ID3, Michalski's AQ (soybean), BACON, AM |
| 1980s | Machine learning emerges as a field | Revival of neural networks (backpropagation), statistical learning (e.g. Bayesian methods), decision trees and rule learning |
| 1990s | Statistical models and kernel methods | Probabilistic graphical models, SVM, ensemble methods (boosting, random forests), EM algorithm and mixture models |
| 2000s | Learning at scale with more data | Large-scale datasets, online and distributed learning, advanced ensembles, foundations of deep learning (e.g. unsupervised pretraining) |
| 2010s | Deep learning breakthroughs | Deep neural networks (CNNs, RNNs), breakthroughs in image, speech and NLP, GPUs and large-scale training, transfer learning, AlphaGo (2016) |
| 2020s | Foundation models and a new era of AI | Transformers and LLMs (e.g. BERT, GPT), multimodal learning, generative AI, more general-purpose models, research on alignment, fairness and responsible AI |

## Part II. A gentle introduction to supervised learning (Theory 2)

Theory 2 (inspired by courses of Jaakkola, Collins, Kaelbling and Poggio at MIT, Andrew Ng at Stanford, Abu-Mostafa at CalTech, Eric Xing at CMU and Domingos) introduces supervised learning through one running example, linear regression, and shows how its parameters are found with gradient descent. It ends with how a learned model is evaluated and with a whirlwind tour of machine learning terms.

### 2.1 What is supervised learning?

**Supervised learning** is inferring a function from **labelled** training data. It is contrasted with unsupervised learning, which tries to find hidden structure in **unlabelled** data. Both are ways of improving the performance of a software system based on previous experience, and the slides group the tasks into three kinds: **prediction** (phone and credit card fraud, medical diagnosis, document retrieval), **understanding** (market baskets, discovering astronomical features) and **control** (flying helicopters, playing backgammon). Machine learning is used when (1) there is a pattern, (2) we cannot pin it down mathematically and (3) we have data on it. The slide asks which of the three is the most important and then notes that this is why it is also called *learning from data*, which points to the data (this reading is mine, the answer is not stated).

The three flavours of learning are formulated like this:

| Kind | Given | Find | Examples |
| --- | --- | --- | --- |
| Supervised learning (prediction) | Pairs (x, y) | A mapping from a new x to a new y | Regression, classification |
| Unsupervised learning (understanding) | A set of x only | Something interesting or useful about their structure | Density estimation, clustering, dimensionality reduction |
| Reinforcement learning (control) | An external system on which you can exert control actions a and receive percepts p and a reward r | A mapping from percepts P to actions A that maximizes some long-term measure of the reward | Flying a helicopter, playing backgammon |

**Generalization.** What we want is a model that performs best on *future* examples. We do not know the future data, we only have past data, and we hope that the future data will resemble the past data in a way that lets us use the past to build a model that works in the future. Before any learning, humans do a lot of work to **frame the problem**: what do you want to predict, what kind of data can you get, what are the relative costs of the different types of errors, and how does the available data relate to future data?

Two typical problem types differ in the kind of output. In **regression** the output is continuous (the slide's example: predict a person's age from a picture). In **classification** the output is discrete (example: predict whether a patient's tumor is malignant or benign).

### 2.2 An introductory example and the jargon

Suppose you want to know which grade you will obtain at the end of this course. If you have information (student records, the data x) about people who passed the course and their performance (the label y), then, given your own record, the system can predict your grade from previous experience. The slide's data table has two columns: the average math grade (for instance 5.0, 6.2, 7.4) and the grade in ML (4.2, 5.9, 8.1). This is **supervised learning**, because the "right" answer is given for each example in the data, and more precisely a **regression problem**, because the output is a real value. The notation is:

- Input (features): x in R^d (the student's record).
- Output (label): y in R (the actual grade in ML).
- Data: the set of N input-output pairs (x\_1, y\_1), ..., (x\_N, y\_N).

The **dataset jargon** is column-wise: rows are features, attributes or dimensions; columns are instances, examples or samples; the feature to be predicted is called the target, outcome, response, label or dependent variable; and the other features are the independent variables, covariates, predictors or regressors. According to the type of data one can talk about iid (independent identically distributed) vectors, time series (dependent vectors), images (matrices), variable-size non-vector data (strings, trees, graphs, text) and objects (e.g. within a relational schema).

The question put to the system is: given my own record (say an average math grade of 6.4), what grade can I expect in ML? One possible solution is to model the data with a **linear model**, which means we need to solve the problem of **selecting a model from a hypothesis space**. The slide plots the ten or so data points (math grade on the horizontal axis, ML grade on the vertical axis) with a straight line passing through the cloud.

### 2.3 The elements of a supervised problem

The slides break the problem into formal elements, drawn as a diagram. There is an **unknown target function** g from the input space X to the output space Y. We only see **training examples**, the pairs (x\_1, y\_1), ..., (x\_N, y\_N). A **learning algorithm** A, working within a **hypothesis set** H of candidate functions, picks a **final hypothesis** f that should approximate g (f is close to g).

- **Data**: the training set of pairs (x\_i, y\_i), where x is the feature data and y is the target output or label.
- **Model**: the **hypothesis set** H is the set of possible or candidate models; the **learning algorithm** is the method for selecting the most appropriate model candidate f with respect to some quality function (for example model accuracy).
- **Output**: the selected model f, an element of H.

For the grade example, the hypothesis f maps the input to a real-valued output, for instance f(x) = 0.9 x + 0.5, and the hypothesis set is the set of linear models H(w0, w1) = w1 x + w0, where (w0, w1) are called the **parameters**.

### 2.4 The first model: linear regression

The learning idea is to find the model defined by the parameters (w0, w1) such that the prediction f(x\_i; w0, w1) on sample x\_i is as close as possible to y\_i, that is, the "distance" between prediction and label is minimal over all training examples. The last ingredient is the **cost function** (loss function, error measure). Putting the elements together:

```latex
f(x, w) = w_1 x + w_0, \qquad w = (w_0, w_1)^T, \qquad \mathcal{J}(w_0, w_1) = \frac{1}{N} \sum_{i=1}^{N} \left( f(x_i; w_0, w_1) - y_i \right)^2, \qquad \min_{w_0, w_1} \mathcal{J}(w_0, w_1)
```

The cost is the **mean squared error**: the average of the squared differences between prediction and true label. Minimizing it gives the line that is closest to the data in the least-squares sense.

### 2.5 Traveling across the parameter space

The cost J depends on the two parameters, so it can be drawn as a surface over the (w0, w1) plane or, more conveniently, as **contour (level-set) lines**. The slides show both: a bowl-shaped surface and, below it, nested elongated ellipses that are tilted diagonally; the minimum is at the center of the innermost ellipse. Next to the contour plot, the data plot shows the line corresponding to one point of the parameter space: for example w0 = -0.3 and w1 = 1 gives the line f(x) = x - 0.3, marked as a point on the contour plot. Each point of the contour plot is one line in the data plot, and moving the point towards the center of the innermost ellipse moves the line towards the best fit. A more complicated cost surface can have several valleys (a slide shows a surface with two minima), so the minimum found may depend on where you start.

The question is: **how do we find the minimum in an automated way?** The basic technique is:

1. Start with some starting point (a guess) (w0, w1).
2. Change the parameters so that the cost function is reduced.
3. Repeat step 2 until the cost function is not reduced anymore.

### 2.6 Descent methods

The **general descent method** takes a starting point x in the domain of f and repeats, until a stopping criterion is satisfied: (a) determine a descent direction delta-x; (b) do a **line search** to choose a step size t > 0; (c) update x := x + t delta-x. To see which directions are descent directions, the slides recall two concepts:

- A function f is **convex** if its domain is a convex set and, for all x, y in the domain and all theta between 0 and 1, f(theta x + (1 - theta) y) is at most theta f(x) + (1 - theta) f(y). Geometrically, the chord between two points of the graph lies above the graph (the slide draws a U-shaped curve with the chord between (x, f(x)) and (y, f(y))).
- A **differentiable** function f is convex if and only if its domain is convex and f(y) is at least f(x) + gradient of f at x, transposed, times (y - x), for all x, y in the domain: the function lies above its tangent (first-order condition).

The gradient of a function is the multi-variate extension of the derivative of a single-variable function. The slide's picture shows the level sets of f and the half-space where the gradient transposed times (y - x) is at least zero. Reading the picture (slide's explanation): the optimum lies in the *other* half-space; not all directions are descent directions; one can find a direction with a higher value pointing to any point between two level sets; and the direction of **steepest descent** is precisely delta-x = minus the gradient of f at x. A descent direction must satisfy (necessary but not sufficient) that the gradient transposed times delta-x is negative.

### 2.7 Gradient (steepest) descent

**Gradient descent** is the general method with the steepest-descent direction: while the stopping criterion is not satisfied, set delta-x = minus the gradient of f at x, choose a step size t > 0 and update x := x + t delta-x. It is an algorithm to minimize any function (it can be used in linear regression but is actually used in many ML algorithms). The step size t is the **learning rate**:

- If t is too small, gradient descent is slow.
- If t is too large, it can overshoot the minimum and may fail to converge or even diverge.
- There is no need to decrease t over time: gradient descent can converge even if t is fixed.

### 2.8 Steepest descent for linear regression

For the hypothesis f(x, w) = w0 + w1 x, the slide uses the cost function with a factor 1/(2N) in front of the sum (the extra 1/2 is only there to cancel the 2 that appears when differentiating the square, so the minimum is the same as for the 1/N version of section 2.4):

```latex
\mathcal{J}(w_0, w_1) = \frac{1}{2N} \sum_{i=1}^{N} (w_0 + w_1 x_i - y_i)^2, \qquad \frac{\partial \mathcal{J}}{\partial w_0} = \frac{1}{N} \sum_{i=1}^{N} (w_0 + w_1 x_i - y_i), \qquad \frac{\partial \mathcal{J}}{\partial w_1} = \frac{1}{N} \sum_{i=1}^{N} (w_0 + w_1 x_i - y_i)\, x_i
```

The gradient is the vector of these two partial derivatives. The algorithm then starts from an initial point, for instance w = (-10, -10), with a step size t = 0.001 and tau = 1000 iterations, and for k = 1, ..., tau updates both parameters simultaneously by subtracting t times the corresponding partial derivative evaluated at the current values. In **matrix notation**, with the data matrix X-tilde (a column of ones added for w0) and the label vector y:

```latex
f(x; w) = \tilde{x}^T w, \qquad J(w) = \frac{1}{2N} (\tilde{X}^T w - y)^T (\tilde{X}^T w - y), \qquad \nabla J(w) = \frac{1}{N} \tilde{X} (\tilde{X}^T w - y)
```

The suggested reading is *A Gentle Introduction to Supervised Machine Learning* (Sections 2, 3 and 4; the rest optional).

### 2.9 Applying and evaluating the learned model

The model has two phases: **training**, where a dataset D is used to learn the model parameters (for instance those of the linear regressor), and **exploitation**, where the learned model is applied to new data and we **hope** it predicts correctly. Since we want to know approximately how well it will perform during exploitation, the slides build the evaluation strategy in three steps:

1. **Simulate exploitation data.** Divide the dataset into two sets, D = D\_train union D\_test. Use D\_train to learn the model and D\_test to compute the performance of the method; then apply the model to new data.
2. **Choosing between two models.** If we have two different models and no exploitation data to decide between them, divide the data as D = D\_train union D\_validation: train both models on D\_train and use D\_validation to decide which of the two adapts better to the problem. Apply the selected model to new data and hope it predicts correctly.
3. **Expected performance of the best model.** Choosing on the validation set makes its score optimistic, so to know the expected performance of the *best* method the data are divided into three sets, D = D\_train union D\_validation union D\_test. D\_train and D\_validation are used for training and model selection (train both models, pick the better on the validation set), and D\_test, which played no part in that choice, is used to compute the performance of the selected method.

This train / validation / test split is the basis of the model evaluation topic covered later in the course.

### 2.10 A whirlwind tour of machine learning terms

The last part of the lecture is a set of dense overview posters (slides 50 to 66), which the lecturer uses to place the rest of the course in a map. They are images and are summarized here at headline level; their details are not meant to be memorized.

| Poster | Main message |
| --- | --- |
| Learning densities | How to learn a simple Gaussian (estimate its mean and variance by maximum likelihood), a mixture of Gaussians (EM algorithm, choosing the number of components, link to k-means and HMMs) and any density (non-parametric estimation such as kernel density estimation). |
| Predicting | Predicting a continuous variable is regression (linear regression, ridge and LASSO regularization, local regression, conditional density estimation); predicting a discrete variable is classification (Bayes and Naive Bayes classifiers, generative versus discriminative models, perceptron and linear SVM, nearest neighbor). Examples: house prices, demand, weather, spam, disease diagnosis, image recognition. |
| General theory | Which loss function to use (maximum likelihood, least squares, Bayesian estimation, minimax, Bayesian versus frequentist) and which model to use (AIC and BIC, Vapnik-Chervonenkis theory, cross-validation, bootstrapping, PAC theory, Hoeffding bounds). |
| More powerful models | Combined models (ensembles: boosting, bagging, stacking), non-linear models (generalized linear models, logistic regression, kernel methods, Gaussian processes, Kolmogorov-type theorems) and compositional models (recursive models, decision trees, hierarchical clustering, neural networks, graphical models). |
| Further problems | Reducing or relating features (feature selection, dimensionality reduction, causality versus correlation), creating new features (PCA, ICA, MDS, manifold learning, supervised dimensionality reduction, metric learning), relating the data (clustering, bi-clustering, association rules, ranking, link analysis, relational data), time series, and non-ideal data (covariate shift, class imbalance, missing values, irregular sampling, measurement errors, anomalies, robustness). |
| Computational frameworks | Optimizing parameters (unconstrained and constrained optimization, first- and second-order methods, natural gradient, EM), linear algebra (closed-form regression, matrix inversion, SVD), constraints (Lagrange multipliers, KKT conditions, interior point methods, SMO for SVMs), large sums and expectations (exact and approximate inference, variational methods, Monte Carlo, MCMC) and larger problems (parallel and distributed computation, stochastic gradient methods, online learning). |

The final poster, *Applying machine learning in the real world*, shows an iterative workflow in seven steps: (1) understand the problem (goal and constraints), (2) use prior knowledge and assumptions, (3) explore and visualize the data (EDA), (4) choose and train the appropriate method (regression, classification, clustering, time series), (5) evaluate the model with statistical metrics (confusion matrix, ROC curve, cross-validation, confidence intervals), (6) interpret the results (feature importance, model interpretation) and (7) deploy and monitor the model (detect drift, retrain and update). It also lists research challenges: scalability, robustness, causality, fairness, privacy, interpretability, generalization and autonomous learning.

## Summary and key takeaways

Theory 1 defines machine learning as improving performance P at a task T from experience E (Mitchell), as opposed to explicitly programming the computer (Samuel), and describes how a learning system is designed: choose the training experience, the target function, its representation and a learning algorithm, then evaluate the resulting hypothesis on test data. The main task families are classification, regression and problem solving or control, and the main paradigms are supervised, unsupervised and semi-supervised learning, together with reinforcement learning, active learning and recommender systems. The history runs from Samuel's checkers player in the 1950s through perceptrons, symbolic AI, statistical and kernel methods and deep learning to today's foundation models.

Theory 2 makes supervised learning concrete. From labelled pairs (x, y) the learner chooses a hypothesis f from a hypothesis set H, using a cost function that measures how far predictions are from labels. For linear regression the hypothesis is a line, the cost is the mean squared error, and the parameters are found automatically by **gradient descent**: start with a guess and repeatedly move the parameters in the direction of the negative gradient with a step size (learning rate) that is neither too small (slow) nor too large (divergence). Finally, because we care about performance on future data, the data are split into training, validation and test sets: train on the first, choose between models on the second, and estimate the expected performance of the chosen model on the third.
