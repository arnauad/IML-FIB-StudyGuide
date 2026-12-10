# Bias and Fairness in Machine Learning (Theory 12): Study Notes

Dec 10, 2026 · @Arnau

## 1. Bias and fairness in AI and machine learning

The lecture has four learning goals: to understand what bias and fairness mean, to become aware of bias in data and in algorithms, to see how bias can be mitigated along the whole recommendation pipeline and how that affects the different stakeholders, and (in the hands-on part, outside these notes) to explore bias in recommender systems. These notes cover slides 1 to 61 only; everything after that, including the details of the worked examples and the hands-on session, is outside the exam scope.

### 1.1 Basic definitions

There is no single agreed definition of **artificial intelligence**. The slides stress two ingredients that are usually considered essential: performing tasks without constant supervision, and learning in order to improve. **Machine learning** is the part of AI made of algorithms that learn either to make decisions or to structure data. Supervised and unsupervised learning are data-based, while reinforcement learning proceeds by trial and error to learn sequences of decisions.

**Bias** is defined as an inclination or prejudice for or against one person or group, especially in a way considered to be unfair. **Fairness** is impartial and just treatment or behaviour without favouritism or discrimination. In machine learning, an algorithm is fair if its predictions do not favour or discriminate against certain individuals or groups on the basis of sensitive characteristics. Note that the definition of bias itself contains the word "unfair", which is why the two concepts are so often confused: bias is a property of data, models or processes that leads to systematically skewed outcomes, whereas fairness is the desired property of the outcomes.

### 1.2 Why it matters: evidence of biased systems

The slides open with news headlines about hiring algorithms, predictive policing, algorithms used in banks and in sentencing, a beauty contest judged by an AI that discriminated against dark skin, ProPublica's "Machine Bias" investigation, and articles asking whether an algorithm is any less racist than a human or how data is driving inequality. A 2015 New York Times piece (Claire Cain Miller, "When algorithms discriminate") makes the central point: the common belief that algorithms are objective is wrong. Algorithms are written and maintained by people and adapt to people's behaviour, so they can reinforce human prejudices. This concern gave rise to a research community on Fairness, Accountability and Transparency in ML (FAT/ML).

**Computer vision.** The Gender Shades study (2018) evaluated commercial gender classifiers and found them to perform worst on darker-skinned females. The slide's bar chart compares several vendors (Microsoft, Face++, IBM, Amazon, Kairos) across four groups (the combinations of gender and skin tone), and shows a large accuracy gap between the best and worst group for every vendor. A second slide evaluating four gender classifiers reports gaps for females versus males and for darker versus lighter skin. The exact figures are only legible in the chart image, so they are not reproduced here beyond the general conclusion: error rates are far higher for darker-skinned women than for lighter-skinned men.

**Natural language processing.** Word embeddings capture analogies such as man is to woman as king is to queen, but they also capture stereotypes: the same relation gives man is to woman as computer programmer is to homemaker (Bolukbasi et al.). The slide lists the occupations most strongly associated with "she" (homemaker, nurse, receptionist, librarian, socialite, hairdresser, nanny, bookkeeper, stylist, housekeeper, interior designer, guidance counselor) and with "he" (maestro, skipper, protege, philosopher, captain, architect, financier, warrior, broadcaster, magician, fighter pilot, boss). The embeddings simply reproduce the associations present in the text they were trained on.

**Health care (Obermeyer et al.).** A US health-care algorithm used past health costs as a proxy for health needs. Because less money is spent on Black patients with the same level of illness, patients with the same risk score were in fact not equally sick: Black patients were sicker. As a result, the number of Black patients identified for extra care was reduced by more than half. Removing the cost proxy removes the bias. The lesson is that a poorly chosen proxy variable can encode historical inequality.

**Hiring (Amazon, 2015).** Amazon trained a resume-screening model on ten years of resumes, which were dominated by men in engineering. The model learned to reward male-associated words and penalize female-associated ones. The slide notes that the model was overfitted and not complex enough to capture the minority group, and the project was scrapped.

**Where the problem comes from (BMJ figure, slide 19).** A diagram titled "Is training data discriminatory in the development process?" splits the pipeline into four stages. In the world-to-data stage, real-world patterns of (health) inequality exist. In the data stage, sampling biases and patterns of discrimination get baked into the data. In the design-to-use stage, biased AI design and deployment practices enter. Finally, in application, injustices appear such as disregarding digital divides, exacerbating global inequality and hazardous repurposing. Bias is therefore not one defect but something that can enter at every step.

**Criminal justice (COMPAS).** COMPAS is a US decision-support tool that predicts the risk of recidivism (re-offending). ProPublica found that Black defendants who did not reoffend were nearly twice as likely to be misclassified as high risk (45% versus 23% for white defendants), while white defendants who did reoffend were mislabelled low risk almost twice as often (48% versus 28%). The errors thus fall in different directions for different groups.

### 1.3 Ethics, equality and equity

Ethics is the study of what is good and bad, right and wrong, and of concepts such as justice, well-being and equality (the slides point to a Crash Course Philosophy video). The slides also separate two ideas that are easily mixed up. **Equality** gives the same opportunity or treatment to everyone, which can come at the expense of fairness when people start from different positions. **Equity** levels the playing field so that all groups actually have opportunities to succeed. Many fairness interventions are about equity rather than strict equality.

### 1.4 The bias cycle and types of bias

Mehrabi et al. (2022) describe a feedback loop with three nodes: data, algorithm and user. Bias moves from **data to algorithm** (examples: aggregation bias, longitudinal data fallacy), from **algorithm to user** (ranking bias, emergent bias), and from **user back to data** (behavioural bias, content production bias). Because users' reactions to biased outputs become the new training data, the loop can amplify itself.

The survey classifies the specific biases as follows.

| Direction | Types of bias |
| --- | --- |
| Data to algorithm | measurement, omitted variable, representation, aggregation, sampling, longitudinal data fallacy, linking |
| Algorithm to user | algorithm, user interaction, presentation, ranking, popularity, emergent, evaluation |
| User to data | historical, population, self-selection, social, behavioural, temporal, content production |

The slides only name these; they are not defined one by one in the lecture. A few are easy to interpret from their names: sampling and representation bias arise when the data does not reflect the population, measurement bias when features or labels are recorded imperfectly or through a poor proxy (as in the cost example above), and historical bias when the world itself already contains inequality that the data faithfully records.

### 1.5 Discrimination

The slides distinguish bias from **discrimination**. Discrimination is a source of unfairness due to human prejudice and stereotyping based on sensitive attributes, whether intentional or not. Bias, by contrast, is a source of unfairness due to data collection, sampling and measurement. Discrimination is further split into **explainable** discrimination (whose sources can be systemic or statistical) and **unexplainable** discrimination (direct or indirect).

AI may become unfair in several situations: when data is inaccurate or insufficient; when variables influence outcomes differently for different groups, typically because some groups were under-represented in development; when variables that are not fully causally related to the outcome are nevertheless correlated with a protected class (race, ethnicity, religion, sex, disability, familial status, national origin, age); and when less discriminatory models are available but not used. The types of discrimination listed are overt discrimination, disparate treatment, and adverse or disparate impact, the last of which is tied to demographic parity (the demand that outcomes be distributed similarly across groups).

### 1.6 What does "fair" mean? Definitions of fairness

Imperfect statistical models are inherently inequitable (they make errors), but that does not make them systematically unfair: the question is how the errors are distributed. Oxford defines fairness as the quality of treating people equally or in a way that is reasonable. In the ML literature there are numerous mathematical definitions, some of them mutually contradictory (the slides mention "21 definitions of fairness"), so one must choose which notion fits the context. Corbett-Davies and Goel ("The Measure and Mismeasure of Fairness") group them into three classes:

- **Anti-classification:** protected characteristics (and their direct proxies) are not used by the decision process.
- **Classification parity:** predictive performance measures (such as error rates) are equal across groups defined by protected attributes.
- **Calibration:** outcomes are independent of protected attributes once the estimated risk is controlled for, so that a given score means the same thing for every group.

These can conflict: the COMPAS case is the standard illustration, since a score can be calibrated across groups while its error rates still differ between them.

### 1.7 Methods for fair machine learning

Mehrabi et al. organize mitigation into three families according to where in the ML process they act. **Pre-processing** modifies the data (the input) before training. **In-processing** modifies the learning algorithm or objective (the model) during training. **Post-processing** adjusts the predictions (the output) after training. The slide shows this as three consecutive stages: input and data, model, output.

## 2. Ethical guidelines and regulatory efforts

### 2.1 Why regulate

Because AI systems have ethical, social and economic implications, voluntary good practice is not considered enough. The slides list what regulation typically aims at: ethical guidelines, mandated fairness assessments together with transparency and accountability requirements, disclosure of the algorithms used, accuracy checks (for example against disinformation), and data protection and consent.

### 2.2 European guidelines: from principles to law

The European Union first published **Ethical Principles for Trustworthy AI** (2019) and later a **Regulatory Framework** proposal (2024 in the slides). The guidelines are organized around **seven key requirements for trustworthy AI**, which are to be continuously evaluated and addressed throughout the system's life cycle:

1. KR1: Human agency and oversight.
2. KR2: Technical robustness and safety.
3. KR3: Privacy and data governance.
4. KR4: Transparency.
5. KR5: Diversity, non-discrimination and fairness.
6. KR6: Societal and environmental well-being.
7. KR7: Accountability.

The slides single out KR5 with the statement that non-discrimination and fairness are key requirements for trustworthy AI; this is the requirement that connects directly to the topic of this lecture.

### 2.3 The EU AI Act

The AI Act (Regulation (EU) 2024/1689) translates those ethical requirements into legal ones. Its scope is AI systems seen as software products, and it follows a **risk-based approach** that is drawn as a pyramid with four levels:

| Level | Treatment |
| --- | --- |
| Unacceptable risk | Prohibited practices |
| High risk | Permitted subject to compliance with AI requirements and an ex-ante conformity assessment |
| "Transparency" risk | Permitted subject to information and transparency obligations (the slide marks this level as not mutually exclusive with the others) |
| Minimal or no risk | Permitted with no restrictions |

High-risk areas named in the slides include education, employment, essential services, law enforcement and migration. For such systems the legal requirements are: robustness, accuracy and cybersecurity; human oversight built into the system and/or implementable by users; an appropriate degree of transparency, with information to users on the system's use, capabilities and limitations (traceability and auditability); technical documentation and logging; high-quality and representative training, validation and testing data; and risk management. Record-keeping, documentation, human oversight, accuracy and cybersecurity therefore all appear as concrete obligations, and data quality and representativeness is the one most closely tied to bias.

Obligations fall on both providers (who develop the system) and deployers (who use it). Compliance is checked by a conformity assessment, which may involve a notified body. After the system is on the market there are post-market monitoring, incident reporting and market surveillance duties, and governance is shared between the EU level (the European AI Office) and national authorities.

A further slide (dated 2025) compares the EU with China: the EU has a single, cross-sector, risk-based framework that protects fundamental rights, prohibits certain uses and sets specific obligations for high-risk systems, whereas China builds its framework from service- and technology-specific rules (algorithmic recommendation, deep synthesis, public-facing generative AI) with emphasis on national security, public order and content governance. The slide lists shared objectives: mitigate harm, protect people, promote transparency and address bias.

### 2.4 Fundamental rights behind non-discrimination

The EU Charter of Fundamental Rights supplies the legal basis. **Article 21** prohibits discrimination on any ground such as sex, race, colour, ethnic or social origin, genetic features, language, religion, political or other opinion, membership of a national minority, property, birth, disability, age or sexual orientation, and also on grounds of nationality. **Article 23** guarantees equality between women and men and allows specific advantages in favour of the under-represented sex, which is another instance of the equity idea from Section 1.3.

## 3. Bias and fairness in recommender systems

### 3.1 Recommender systems and their components

A recommender system is an information-filtering system that presents the items a user is likely to be interested in by comparing the user's profile with reference characteristics (Burke, 2007, describes them as personalized information systems; Celma and Lamere, 2007, frame recommendation as a prediction problem solved with user-user and item-item similarity). A **single-user recommender** serves one user and one product, whereas a **group recommender** serves several users with one product.

Following Cantador (2008), a recommender consists of a **choice set** (the catalogue: products, web pages, movies, TV shows and so on), a **preference capture** step by which the system learns about the target user's preferences, a **preference profile** (what the system "knows" about the user), the **recommender algorithm** that generates personalized recommendations, and the resulting recommendations for the target user. A second version of this slide circles the choice set, the algorithm and the recommendations as "inside" the system, and the target user and preference capture as "outside". The point is that the user, who interacts with the system and shapes the data it learns from, is part of the loop but not under the system's control.

### 3.2 Where bias enters

Di Noia et al. (2022, CACM) identify four places where bias arises in recommenders. In the **data**, when it is unbalanced across user groups (demographic or community bias). In the **algorithms**, which may reinforce stereotypes or amplify popularity (the "rich get richer" effect, where already popular items are recommended more and therefore become even more popular). In the **presentation** of results, through position, colour or size. And in **user cognition**, for instance the serial position effect (items at the start and end of a list are remembered or chosen more) and confirmation bias (favouring what confirms existing beliefs).

The **recommendation pipeline** (slide 48, from a UMAP 2020 tutorial by Mirko Marras) is a loop: a user interacts with the platform; data is acquired and stored; the data is prepared into pre-processed data; the model is set up and trained; the model is evaluated; the model predicts; and the recommendations are delivered back to the user, whose reaction produces new data. Bias can enter at each arrow, which is why mitigation is discussed "along the pipeline".

### 3.3 Stakeholders, perspectives and objectives

The core stakeholders are **consumers** (those who receive recommendations), **providers** (those who supply the items) and the **system** (the platform). The slides illustrate this multi-sided scenario with an online course platform: students are the consumers, teachers are the providers, and the platform (Coursera, Udemy, edX style) is the system.

Bias affects several **perspectives**, as shown in a diagram of overlapping circles:

- *Economic:* bias can introduce disparate impacts among providers, influencing their future success and revenue.
- *Legal:* bias can affect users' rights that are regulated by law, such as fairness and non-discrimination.
- *Social:* bias can reinforce discrimination against certain groups of users, including ageism, sexism and homophobia.
- *Security:* bias can make certain groups of users, or the whole system, more vulnerable to attacks (for example bribery).
- *Technological:* bias can influence how technologies progress and can be amplified as algorithms evolve.

It also touches several **ethical aspects**: content (inappropriate recommendations), privacy (unauthorised data collection, leaks and inferences), autonomy and identity (behavioural traps and encroachment on one's sense of autonomy), opacity (black-box algorithms, uninformative explanations, feedback effects), fairness (observation bias, population imbalance) and social aspects (lack of exposure to contrasting viewpoints, feedback effects).

Finally, bias influences the **objectives** a recommender is meant to achieve, which are defined on the slides as follows: utility (how useful and interesting the items are to the user), coverage (how much of the catalogue gets recommended), diversity (how broad an area of the information space the list covers), novelty (items unknown to the user or different from what they have seen), serendipity (valuable items the user did not look for, producing surprise) and visibility and exposure (the attention received by items or providers, or by groups of them).

### 3.4 Types of bias in recommender data and models

The slides group the biases by where they occur.

| Group | Biases listed |
| --- | --- |
| Data biases | selection bias (ratings are missing not at random, MNAR: users rate what they choose to rate), conformity bias, exposure bias, position bias |
| Model biases | inductive bias, popularity bias, unfairness |
| User-associated biases | population, behavioural, content, linking, temporal |

Only the names are given on the slides. As a reading aid (supplementary): exposure bias means users can only interact with items they were shown, and position bias means items near the top of a list receive more attention regardless of quality. These feed back into the training data, closing the loop described in Section 1.4.

### 3.5 Treating bias

A **bias-aware process pipeline** (slide 57) is drawn as a cycle of questions. Identify the product goals (what are you trying to achieve, for which population, with which metrics). Identify the stakeholders (who has a stake, who might be harmed, how). Define a bias notion (what type of bias, at what point, with which distributions). Develop and analyse the system (how well it matches the goals, to what degree bias is still present, how decisions affect each stakeholder). Mitigate issues (does the data include enough minority samples, do the proxies measure what we think, does the bias notion capture customers' needs), and then iterate.

The **techniques for bias treatment** repeat the three families of Section 1.7 in recommender terms. Pre-processing acts before model training and is used when the algorithm may be run only on modified training data. In-processing modifies the learning algorithm during training, and is used when the learning procedure can be changed. Post-processing acts after training, typically by re-ranking the lists produced, and is used when the trained model must be treated as a black box.

### 3.6 Fairness depends on the stakeholder

Fairness is not one thing in a multi-sided system. **Consumer fairness** concerns unfairness for consumers, which arises when their experience differs, for instance in service effectiveness (relevance of results, user satisfaction), in outcomes (such as exposure to lower-paying job offers) or in participation costs (such as differential privacy risks). **Provider fairness** concerns providers, who suffer unfairness when the platform gives them different opportunities for their items to be consumed, different visibility or exposure in the ranking, or different participation costs. **Consumer-provider fairness** is needed when the platform must guarantee fairness to both sides at once, as in people matching, property or business recommendation, or matching users' skills with jobs.

The **granularity of discrimination** can also differ. *Individual* discrimination is when a system gives unfairly different predictions to individuals considered similar for the task. *Group* discrimination is when a system systematically treats individuals from different groups unfairly. *Sub-group* discrimination is when the system systematically discriminates against individuals across a large collection of subgroups (for instance, combinations of attributes). The slides refer to the Ekstrand et al. tutorial "Fairness & Discrimination in Retrieval and Recommendation" (SIGIR 2019) for more depth.

### 3.7 Example 1: calibrated recommendations (scope note)

Slide 61 only introduces Example 1, "Bias in calibrated recommendations" (Rojas, Contreras and Salamó, Workshop on Advances in Bias and Fairness in Information Retrieval, 2022). Its content starts after the cut-off for the exam, so it is not covered here. Examples 2 and 3 (provider fairness across continents and price-aware provider fairness) and the hands-on part are likewise outside scope.

## 4. Summary and key takeaways

Bias is a systematic, unfair skew in data, models or processes, and fairness is the absence of favouritism or discrimination toward individuals or groups defined by sensitive characteristics. Algorithms are not automatically objective: they inherit and can amplify human prejudice through data, design choices (such as poor proxies) and feedback loops between data, algorithm and user. Documented cases (Gender Shades, word embeddings, the health-care cost proxy, Amazon's hiring model, COMPAS) show harm in vision, language, health, hiring and justice.

There are many, sometimes conflicting, formal definitions of fairness, grouped as anti-classification, classification parity and calibration, and mitigation can happen before (pre-processing), during (in-processing) or after (post-processing) training. Regulation, above all the EU's seven requirements for trustworthy AI and the risk-based AI Act, turns these concerns into legal duties, with non-discrimination grounded in Articles 21 and 23 of the Charter of Fundamental Rights.

In recommender systems, bias arises in data, models, presentation and user behaviour, affects consumers, providers and the platform differently, and influences objectives such as utility, coverage, diversity, novelty, serendipity and exposure. Fairness must therefore be defined per stakeholder and at the right granularity (individual, group or sub-group), and bias treatment should be built into the whole pipeline.

*Scope and caveats:* only slides 1 to 61 are covered. Several slides are images or diagrams (the Gender Shades charts, the bias-cycle figure and the pipeline and stakeholder diagrams); they were interpreted in general terms and exact chart values are not given. Slide 16 is a text excerpt about semantic maps whose relevance to the lecture was unclear, so it is omitted.
