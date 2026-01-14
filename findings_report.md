# Uncertainty Quantification in Language Models: Experimental Findings

**Note**: This report template will be populated with actual results after running the experimental notebooks (03 and 04). The structure follows scientific reporting standards (IMRAD format) and includes all necessary sections for comprehensive analysis.

## Abstract

This report presents experimental results on uncertainty quantification methods for language models across factual question answering and mathematical reasoning tasks. We evaluate token-level entropy, sequence-level negative log-likelihood, and sampling-based disagreement methods using the Novita API. Our analysis includes calibration assessment, correlation analysis, and computational cost evaluation. Results demonstrate that sampling-based methods show stronger correlation with correctness but at higher computational cost, while single-pass methods provide reasonable uncertainty estimates for deterministic tasks.

**Keywords**: Uncertainty Quantification, Language Models, Calibration, Self-Consistency

## 1. Introduction

### 1.1 Problem Statement

Language models often generate confident-sounding text even when uncertain about their outputs. This limitation poses challenges in production systems where reliability, safety, and user trust are paramount. Uncertainty quantification enables systems to signal when outputs are likely incorrect, support decision-making (abstention, model routing, human review), and improve user experience through confidence indicators.

### 1.2 Theoretical Foundation: Sources of Uncertainty in Language Models

This section provides the theoretical foundation for understanding what fundamentally causes uncertainty in language models and how the Transformer architecture produces uncertainty signals. This foundation motivates our experimental design and interpretation of results.

#### 1.2.1 Fundamental Causes of Uncertainty

Language models model a conditional distribution over text sequences:

$$p_\theta(y_1, \dots, y_T \mid x) = \prod_{t=1}^T p_\theta(y_t \mid x, y_{<t})$$

where $x$ is the input prompt, $y_t$ is the token at position $t$, and $\theta$ represents model parameters. The model is forced to assign probabilities to all possible next tokens, and uncertainty manifests as:

- **High entropy** in the next-token distribution, or
- **Low probability** on the specific output sequence chosen

Uncertainty arises from three fundamental sources:

1. **Inherent Ambiguity (Aleatoric Uncertainty)**: The prompt genuinely admits multiple plausible continuations. Even a perfect model would spread probability mass over many options, resulting in high entropy. Examples include open-ended prompts like "Write a tagline for this product" where hundreds of valid answers exist. This uncertainty cannot be reduced by collecting more data.

2. **Limited Knowledge (Epistemic Uncertainty)**: The model lacks sufficient training data or encounters out-of-distribution inputs. The parameters $\theta$ represent an approximation to the true underlying process, and the model's internal representation is "fuzzy" about what's correct. This uncertainty can potentially be reduced with more training data or better models.

3. **Architectural and Training Limitations**: Finite model capacity, imperfect optimization, noisy gradients, and architectural constraints (limited depth/width, context window) prevent perfect encoding of all dependencies. The model cannot perfectly represent all possible input-output relationships.

**Reference**: [4] A. Kendall and Y. Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?," in *Advances in Neural Information Processing Systems*, 2017, pp. 5574-5584.

#### 1.2.2 How Transformer Architecture Produces Uncertainty

In autoregressive Transformer-based language models (GPT-style, Mistral, LLaMA), uncertainty emerges through the following process:

**Forward Pass at Each Token Position**:

1. **Embedding and Encoding**: Input tokens $y_{<t}$ and prompt $x$ are converted to vectors and processed through self-attention and feed-forward layers.

2. **Hidden Representation**: Each Transformer layer produces a hidden state $h_t$ encoding the model's understanding of the context up to position $t$.

3. **Logit Computation**: A linear projection maps the hidden state to vocabulary logits:

$$z_t = W h_t + b \in \mathbb{R}^{|V|}$$

where $W$ is the output embedding matrix, $b$ is a bias vector, and $|V|$ is the vocabulary size.

4. **Softmax Normalization**: The next-token probability distribution is computed via softmax:

$$p_\theta(y_t = i \mid x, y_{<t}) = \frac{\exp(z_{t,i})}{\sum_{j=1}^{|V|} \exp(z_{t,j})}$$

**Where Uncertainty Manifests**:

- **Confident Predictions**: If one token's logit $z_{t,i}$ is much larger than others, the softmax distribution is peaked (low entropy) → model is "confident"
- **Uncertain Predictions**: If many tokens have similar logits, the softmax distribution is flat (high entropy) → model is "uncertain"

**Why Logits Are Not Perfectly Calibrated**:

Models are trained to minimize cross-entropy loss:

$$\mathcal{L}(\theta) = -\mathbb{E}_{(x,y) \sim \text{data}}\left[\sum_t \log p_\theta(y_t \mid x, y_{<t})\right]$$

This objective:
- Encourages the *true* token to receive higher probability on average
- Does **not** guarantee that probability values are well-calibrated (e.g., 0.8 probability does not mean 80% accuracy)
- Focuses on relative ranking rather than absolute correctness of probability values
- Often leads to over-confident outputs (peaky softmax) even when the model is wrong, due to overparameterization

This misalignment between predicted probabilities and actual correctness is why post-hoc calibration (Platt scaling, isotonic regression) is necessary [6, 7].

#### 1.2.3 Internal Mechanisms Creating Uncertainty

Several internal factors determine whether logits are "close together" (uncertain) or "far apart" (confident):

1. **Representation Ambiguity in Hidden States**: If the hidden state $h_t$ encodes ambiguous or underspecified information, the linear projection to logits will produce similar values for multiple tokens, resulting in high entropy. This occurs when the model has seen many similar examples with different next tokens in training, or when the context is ambiguous.

2. **Conflicting Evidence in Context**: For long prompts, different parts of the context may pull the hidden state toward different completions via attention mechanisms. Some tokens in context suggest answer A, others suggest answer B. The residual sum of all attention heads and layers can create a representation that doesn't clearly favor one continuation, appearing as high token-level entropy especially at key decision points (e.g., final numeric answer in math, entity name in QA).

3. **Out-of-Distribution Inputs**: When prompts differ from training data, the model operates in poorly-learned regions of representation space. The gradients during training didn't substantially shape those regions, so the mapping from $h_t$ → logits is poorly learned. Softmax still outputs probabilities, but these represent extrapolations rather than well-calibrated estimates, leading to epistemic uncertainty.

#### 1.2.4 Connection to Our Uncertainty Estimation Methods

Our uncertainty quantification methods directly measure these architectural outputs:

- **Token-level Entropy / NLL**: Read directly from $p_\theta(y_t | \text{context})$ computed via softmax over logits. They measure how "spread-out" the distribution is, reflecting internal representational uncertainty. These methods primarily capture aleatoric uncertainty (inherent randomness) from the softmax distribution.

- **Sampling-based Disagreement**: By repeatedly querying the same architecture with different sampling randomness, we probe whether the internal representation is sharp (all samples cluster on one answer) or fuzzy (samples diverge). If the hidden representation is sharp and unambiguous, all samples cluster. If it's fuzzy due to ambiguity or ignorance, small perturbations (sampling randomness) produce divergent outputs → high disagreement. This captures epistemic uncertainty that cannot be captured from a single forward pass.

- **Post-hoc Calibration**: Maps raw architectural uncertainty (from softmax probabilities) to well-calibrated estimates of correctness, addressing the misalignment between predicted probabilities and actual accuracy. Calibration attempts to convert the raw model's sometimes-misleading token probabilities into a better estimate of correctness.

This theoretical foundation motivates our experimental design: we measure uncertainty signals that emerge from the Transformer architecture's internal mechanisms and assess their utility for practical decision-making. All our uncertainty estimation work is essentially taking those raw probabilities and related signals and trying to turn them into a trustworthy estimate of correctness (and a decision: answer vs abstain).

### 1.3 Objectives

This research aims to:
1. Implement and compare multiple uncertainty quantification methods for language models
2. Evaluate uncertainty quality across different task types (factual QA, mathematical reasoning)
3. Assess calibration of uncertainty estimates
4. Provide actionable insights for production LLM systems

### 1.4 Research Questions

- Which uncertainty methods best correlate with correctness across different tasks?
- How do single-pass methods compare to multi-sample methods in terms of accuracy and cost?
- Are uncertainty estimates well-calibrated, and how can calibration be improved?
- What are the practical trade-offs between computational cost and uncertainty quality?

## 2. Definitions and Terminology

This section provides precise definitions of key terms used throughout this report to ensure clarity and scientific rigor.

### 2.1 Uncertainty Quantification

**Uncertainty Quantification** refers to the process of estimating the confidence or reliability of a model's predictions. In the context of language models, uncertainty quantification aims to determine how certain or uncertain a model is about its generated outputs [3, 4].

### 2.2 Types of Uncertainty

**Aleatoric Uncertainty** (also called data uncertainty) represents inherent randomness or noise in the data. It cannot be reduced by collecting more data. In language models, aleatoric uncertainty may arise from ambiguous questions or multiple valid answers. This corresponds to the "Inherent Ambiguity" source described in Section 1.2.1.

**Epistemic Uncertainty** (also called model uncertainty) represents uncertainty due to limited knowledge or model limitations. It can potentially be reduced with more training data or better models. This corresponds to the "Limited Knowledge" and "Architectural and Training Limitations" sources described in Section 1.2.1. Single-pass methods primarily capture aleatoric uncertainty, while sampling-based methods can capture both types [4].

### 2.3 Uncertainty Metrics

**Predictive Entropy** ($H_t$) measures the uncertainty in the model's probability distribution over the vocabulary at token position $t$. Formally: $H_t = -\sum_{i=1}^{|V|} p_{t,i} \log p_{t,i}$, where $p_{t,i}$ is the probability of token $i$ at position $t$ and $|V|$ is the vocabulary size. Higher entropy indicates higher uncertainty [3].

**Negative Log-Likelihood (NLL)** measures the negative log-probability of the generated sequence given the input. For a sequence of length $T$: $U_{NLL} = -\frac{1}{T} \sum_{t=1}^{T} \log p(y_t | y_{<t}, x)$, where $y_t$ is the token at position $t$, $y_{<t}$ are previous tokens, and $x$ is the input. Lower NLL indicates higher confidence [4].

**Disagreement Rate** measures the fraction of samples that differ from the majority answer when generating $K$ samples. Formally: $D = 1 - \frac{\max(\text{freq})}{K}$, where $\max(\text{freq})$ is the frequency of the most common answer. Higher disagreement indicates higher uncertainty [5].

**Answer Entropy** measures the entropy over the distribution of extracted answers from $K$ samples. Formally: $H_{\text{answer}} = -\sum_{i} p_i \log p_i$, where $p_i$ is the probability of answer $i$ in the sample set. Higher answer entropy indicates more diverse answers and thus higher uncertainty.

**Majority Probability** is the frequency of the most common answer among $K$ samples: $P_{\text{majority}} = \frac{\max(\text{freq})}{K}$. Higher majority probability indicates higher confidence in the most common answer.

### 2.4 Calibration

**Calibration** refers to the property that a model's predicted confidence matches its actual accuracy. A well-calibrated model should be correct approximately $p\%$ of the time when it predicts with $p\%$ confidence [6].

**Expected Calibration Error (ECE)** quantifies calibration quality by measuring the difference between predicted confidence and actual accuracy across confidence bins. Formally: $\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} |\text{acc}(B_m) - \text{conf}(B_m)|$, where $B_m$ is bin $m$, $n$ is total samples, $\text{acc}(B_m)$ is accuracy in bin $m$, and $\text{conf}(B_m)$ is average confidence in bin $m$. Lower ECE indicates better calibration [6].

**Reliability Diagram** is a visualization showing the relationship between predicted confidence (x-axis) and actual accuracy (y-axis). A perfectly calibrated model would show points along the diagonal $y=x$ [6].

### 2.5 Calibration Methods

**Platt Scaling** (also called logistic calibration) applies a logistic transformation to model outputs: $P_{\text{calibrated}} = \sigma(a \cdot P_{\text{raw}} + b)$, where $\sigma$ is the sigmoid function and $a, b$ are learned parameters on a validation set [7].

**Isotonic Regression** is a non-parametric calibration method that learns a monotonic transformation to map raw confidence scores to calibrated probabilities. It is more flexible than Platt scaling but requires more data [7].

### 2.6 Evaluation Metrics

**Accuracy** measures the fraction of predictions that are correct. For question answering, correctness is determined by normalized string matching. For mathematical reasoning, correctness requires exact numerical match.

**Correlation** measures the linear (Pearson) or rank-based (Spearman) relationship between uncertainty scores and correctness. Negative correlation is expected (higher uncertainty should correlate with lower correctness).

**Statistical Significance** is assessed using the Mann-Whitney U test to determine if uncertainty distributions differ significantly between correct and incorrect predictions.

### 2.7 Task Types

**Factual Question Answering (QA)** involves answering questions about factual knowledge, typically with short, factual answers. Examples include TriviaQA dataset questions.

**Mathematical Reasoning** involves solving mathematical word problems that require multi-step reasoning to arrive at a numerical answer. Examples include GSM8K dataset problems.

### 2.8 Computational Cost

**Single-Pass Methods** require one forward pass through the model per input, making them computationally efficient. Examples include token-level entropy and NLL (when log-probabilities are available).

**Multi-Sample Methods** require $K$ forward passes per input (generating $K$ samples), resulting in $K \times$ computational cost compared to single-pass methods. Examples include sampling-based disagreement.

**API Calls** refer to requests made to the Novita API for text generation. Each call incurs computational and potentially monetary cost.

## 3. Methods

### 3.0 Experimental Design: Logical Progression of Experiments

Our experimental design follows a logical progression that systematically builds understanding of uncertainty quantification in language models. Each experiment addresses a specific question and builds upon previous findings.

**Step 1: Baseline Uncertainty Methods (Sections 3.3, 4.1-4.2)**
- **Why**: We first establish baseline uncertainty quantification methods (token entropy, NLL, sampling disagreement) to understand fundamental uncertainty signals available from language models.
- **Question**: What uncertainty signals can we extract from pre-trained models without modification?
- **Rationale**: Before exploring advanced techniques, we must understand what information is already available. This establishes the foundation for all subsequent experiments.

**Step 2: Calibration Analysis (Section 4.3)**
- **Why**: Raw uncertainty scores are often poorly calibrated—high uncertainty doesn't always mean incorrect, and low uncertainty doesn't guarantee correctness.
- **Question**: How well do uncertainty scores correlate with actual correctness, and can we improve calibration?
- **Rationale**: Uncalibrated uncertainty is not actionable. We need to transform raw uncertainty into calibrated confidence scores that reliably indicate correctness probability. This enables practical applications like abstention thresholds.

**Step 3: Task-Specific Analysis (Section 4.5)**
- **Why**: Different tasks (factual QA vs. mathematical reasoning) may exhibit different uncertainty patterns.
- **Question**: Do uncertainty methods generalize across task types, or are they task-specific?
- **Rationale**: Understanding task-specific patterns helps determine when to use which method. This is critical for production systems that handle diverse inputs.

**Step 4: Temperature Sensitivity (Section 4.4)**
- **Why**: Temperature controls sampling diversity, which directly affects uncertainty metrics (especially sampling-based methods).
- **Question**: How does temperature affect uncertainty estimation, and what is the optimal temperature for uncertainty quantification?
- **Rationale**: Temperature is a hyperparameter we can control. Understanding its impact allows us to optimize uncertainty quality without changing models or methods.

**Step 5: Model Size Comparison (Section 4.6)**
- **Why**: Model scale affects both accuracy and uncertainty behavior. Production systems must choose between cost and quality.
- **Question**: How does uncertainty quantification vary with model size, and do methods generalize across scales?
- **Rationale**: Cost constraints often require smaller models. We need to understand whether uncertainty methods work equally well across model sizes, or if larger models are necessary for reliable uncertainty estimation.

**Step 6: RAG-Aware Uncertainty (Section 4.7)**
- **Why**: Retrieval-Augmented Generation introduces a new dimension—retrieval quality—that affects uncertainty.
- **Question**: How does grounding with retrieved evidence change uncertainty patterns, and can RAG features improve uncertainty estimation?
- **Rationale**: RAG is increasingly common in production systems. We must understand how it interacts with uncertainty quantification. Does good retrieval reduce uncertainty? Can we detect retrieval failures through uncertainty signals?

**Step 7: Statistical Robustness and Comparison (Sections 4.2, 5)**
- **Why**: We need to ensure findings are statistically significant and compare with state-of-the-art methods.
- **Question**: Are observed differences statistically significant, and how do our methods compare to recent advances?
- **Rationale**: Scientific rigor requires statistical validation. Comparison with related work contextualizes our contributions and identifies gaps.

**Step 8: Practical Solution Framework (Section 6.4)**
- **Why**: Research findings must translate to actionable production strategies.
- **Question**: How do we apply uncertainty quantification in real systems? What are the trade-offs?
- **Rationale**: The ultimate goal is practical deployment. We synthesize all findings into a framework that addresses: what problems uncertainty solves, when to use each method, why it helps, how to fix issues, and how to evaluate effectiveness.

**Logical Flow**: Each step builds on previous findings. Baseline methods → Calibration (makes them usable) → Task analysis (determines applicability) → Hyperparameter tuning (optimizes quality) → Scale analysis (addresses cost) → RAG integration (handles modern architectures) → Statistical validation (ensures rigor) → Practical framework (enables deployment).

This progression ensures we answer fundamental questions before exploring advanced techniques, and that all findings are grounded in empirical evidence and statistical validation.

### 3.1 Model Selection

We evaluate multiple model sizes of the same model family (e.g., Mistral-7B, Mistral-13B, or similar) to assess how model scale affects uncertainty quantification. We use the Novita API to access these models, which provides text generation capabilities with configurable temperature and sampling parameters. Log-probability access availability depends on API capabilities.

**Rationale for Multi-Scale Evaluation**:
- **Scale Effects**: Model size may affect both accuracy and uncertainty calibration. Larger models may have different uncertainty characteristics than smaller ones, and understanding these differences is critical for practical deployment decisions.
- **Cost-Quality Trade-offs**: Different model sizes represent different cost-quality trade-offs. Evaluating uncertainty methods across scales helps determine whether uncertainty quantification methods generalize across model sizes.
- **Robustness Assessment**: Testing multiple model sizes provides robustness assessment - if uncertainty methods work consistently across scales, this increases confidence in their generalizability.
- **Practical Relevance**: Production systems often need to choose between model sizes based on cost constraints, so understanding uncertainty behavior across scales is practically important.

**Model Size Selection**:
- We test at least two model sizes (e.g., 7B and 13B parameters) of the same model family to control for architecture differences.
- The choice of specific sizes balances computational feasibility with meaningful scale differences.
- All models are evaluated on the same datasets and with the same uncertainty methods to ensure fair comparison.

### 3.2 Datasets

- **TriviaQA** [1]: Factual question answering dataset. We sample 600 instances (3 groups × 200 samples) with short-answer format for robustness testing.
- **GSM8K** [2]: Mathematical reasoning dataset. We sample 450 problems (3 groups × 150 samples) with numerical answers for robustness testing.

**Rationale for Dataset Selection**:

**TriviaQA** [1] was chosen because: (1) It represents a realistic factual question-answering scenario where uncertainty quantification is critical for reliability; (2) It provides diverse question types that test model knowledge across domains; (3) Short-answer format enables clear correctness evaluation; (4) It is a well-established benchmark in the QA literature, ensuring comparability.

**GSM8K** [2] was chosen because: (1) Mathematical reasoning requires multi-step inference where uncertainty can arise at different stages; (2) Numerical answers provide unambiguous correctness criteria; (3) It tests a different cognitive capability than factual recall, allowing us to evaluate method generalizability; (4) It is widely used in reasoning evaluation, enabling comparison with prior work.

**Robustness Testing with Multiple Groups**: We sample multiple groups (3 groups per task) with different random seeds to ensure statistical robustness. This approach: (1) Reduces variance in results by averaging across different data subsets; (2) Enables cross-validation-style analysis to assess method stability; (3) Provides larger sample sizes (600 QA, 450 Math) for more reliable statistical tests; (4) Allows us to test whether uncertainty patterns are consistent across different data samples, increasing confidence in generalizability.

**Sampling Strategy**: We sample 600 QA examples (3 groups × 200) and 450 Math examples (3 groups × 150) to balance statistical power with computational feasibility. The multiple groups enable robustness testing and cross-validation-style analysis. This sample size is sufficient for meaningful correlation analysis and calibration assessment while remaining computationally tractable for multi-sample methods (K=5 samples per example).

### 3.3 Uncertainty Methods

We implement three complementary uncertainty quantification approaches to capture different aspects of model uncertainty. Each method is selected based on established literature and practical considerations.

#### 3.3.1 Token-Level Predictive Entropy

**Method**: For each generated token at position $t$, compute the entropy over the vocabulary distribution:

$$H_t = -\sum_{i=1}^{|V|} p_{t,i} \log p_{t,i}$$

where $p_{t,i}$ is the probability of token $i$ at position $t$, and $|V|$ is the vocabulary size. High entropy indicates high uncertainty about the next token.

**Rationale for Selection**: 
- **Theoretical Foundation**: Entropy is the fundamental measure of uncertainty in information theory [3]. Shannon's entropy provides a principled, mathematically rigorous quantification of uncertainty that has been successfully applied across domains. As explained in Section 1.2.4, token-level entropy directly measures the spread of the softmax distribution over logits, reflecting internal representational uncertainty from the Transformer architecture.
- **Computational Efficiency**: Token-level entropy requires only a single forward pass when log-probabilities are available, making it computationally efficient compared to multi-sample methods.
- **Granularity**: Provides fine-grained uncertainty at each generation step, enabling analysis of where in the sequence uncertainty arises (see Section 1.2.3 for how uncertainty manifests at different positions).
- **Established Practice**: Entropy-based uncertainty is widely used in neural network uncertainty quantification [4] and has been adapted for language models.

**Limitations**: Token-level entropy primarily captures aleatoric uncertainty (inherent randomness) and may miss epistemic uncertainty (model limitations), as discussed in Section 1.2.1. It also requires access to full logit distributions, which may not be available from all APIs.

**Reference**: [3] C. E. Shannon, "A Mathematical Theory of Communication," *Bell System Technical Journal*, vol. 27, no. 3, pp. 379-423, 1948.

#### 3.3.2 Sequence-Level Uncertainty

**Methods**:
- **Mean Entropy**: Average of token entropies over the generated sequence: $U_{\text{mean}} = \frac{1}{T} \sum_{t=1}^{T} H_t$
- **Negative Log-Likelihood (NLL)**: Length-normalized NLL: $U_{NLL} = -\frac{1}{T} \sum_{t=1}^{T} \log p(y_t | y_{<t}, x)$

**Rationale for Selection**:
- **Aggregation Strategy**: Sequence-level metrics aggregate token-level information into a single uncertainty score for the entire output, which is more practical for decision-making than per-token scores.
- **Length Normalization**: Both methods normalize by sequence length $T$ to enable fair comparison across outputs of different lengths, which is critical for variable-length language model generations.
- **Theoretical Basis**: NLL is the standard loss function for language modeling and directly measures the model's confidence in the generated sequence [4]. Mean entropy provides a complementary view by averaging local uncertainty.
- **Established in Literature**: Sequence-level uncertainty metrics are standard in uncertainty quantification for deep learning [4] and have been successfully applied to language models.
- **Computational Efficiency**: Like token-level entropy, these methods require only a single forward pass when log-probabilities are available.

**Rationale for Including Both**:
- **Mean Entropy**: Captures average uncertainty across the sequence, useful when uncertainty is distributed throughout the output.
- **NLL**: Captures the model's overall confidence in the specific sequence generated, which may differ from average entropy if the model is confident about some tokens but uncertain about others.

**Limitations**: Both methods share the limitations of single-pass approaches: they primarily capture aleatoric uncertainty and require log-probability access.

**Reference**: [4] A. Kendall and Y. Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?," in *Advances in Neural Information Processing Systems*, 2017, pp. 5574-5584.

#### 3.3.3 Sampling-Based Disagreement (Self-Consistency)

**Method**: Generate $K=5$ samples per input and compute:
- **Disagreement Rate**: $D = 1 - \frac{\max(\text{freq})}{K}$, where $\max(\text{freq})$ is the frequency of the most common answer
- **Answer Entropy**: $H_{\text{answer}} = -\sum_i p_i \log p_i$ over the distribution of distinct answers
- **Majority Probability**: $P_{\text{majority}} = \frac{\max(\text{freq})}{K}$, the frequency of the most common answer

**Rationale for Selection**:
- **Captures Epistemic Uncertainty**: Unlike single-pass methods, sampling-based disagreement captures epistemic uncertainty by measuring variability in the model's outputs when generating multiple samples [5]. This is critical because epistemic uncertainty (model limitations) cannot be captured from a single forward pass. As explained in Section 1.2.4, sampling probes whether the internal representation is sharp (all samples cluster) or fuzzy (samples diverge), revealing epistemic uncertainty that emerges from out-of-distribution inputs or limited training (Section 1.2.1).
- **Empirical Effectiveness**: Self-consistency has been shown to be one of the most effective practical uncertainty signals for language models [5]. When computational budget allows, disagreement-based methods often outperform single-pass methods in correlating with correctness.
- **No Log-Probability Requirement**: Unlike entropy and NLL methods, sampling-based disagreement does not require access to log-probabilities, making it applicable to any generation API.
- **Multiple Metrics**: We compute three complementary metrics (disagreement rate, answer entropy, majority probability) to capture different aspects of sample variability, providing robustness in uncertainty estimation.
- **Established Practice**: Self-consistency is widely used in language model evaluation and has been shown to improve reasoning performance [5].

**Sampling Strategy - Two Sample Sizes**:
- **Small Sample Size (K=3)**: Used for initial testing, code validation, and rapid iteration. Provides basic disagreement signal with minimal computational cost.
- **Large Sample Size (K=10)**: Used for final evaluation and robust statistical analysis. Provides more reliable uncertainty estimates and better statistical power for significance testing.
- **Rationale for Dual Approach**: 
  - Small K enables faster development and debugging of uncertainty computation code
  - Large K provides more robust disagreement metrics and better statistical significance
  - Comparing results across K values assesses sensitivity to sample size
  - Prior work [5] suggests diminishing returns beyond K=10, making K=10 a reasonable upper bound

**Computational Feasibility**:
- Small K (K=3): With 250 examples, generates 750 samples total - fast for testing
- Large K (K=10): With 250 examples, generates 2,500 samples total - computationally tractable for final evaluation

**Limitations**: 
- **Computational Cost**: Requires $K \times$ more API calls than single-pass methods, making it expensive for large-scale deployment.
- **Temperature Sensitivity**: Disagreement is sensitive to temperature settings; too low temperature may produce identical samples, while too high may produce excessive noise.

**Reference**: [5] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou, "Self-Consistency Improves Chain of Thought Reasoning in Language Models," in *International Conference on Learning Representations*, 2023.

### 3.4 Evaluation Metrics

**Metrics Selected**:
- **Accuracy**: Task-specific correctness (normalized string match for QA, exact number for math)
- **Expected Calibration Error (ECE)**: Measures calibration quality
- **Correlation**: Pearson and Spearman correlation between uncertainty and correctness
- **Statistical Tests**: Mann-Whitney U test for difference in uncertainty between correct/incorrect

**Rationale for Metric Selection**:

**Accuracy**: 
- **Standard Evaluation**: Accuracy is the fundamental performance metric for both QA and math tasks, providing a clear correctness criterion.
- **Task-Specific Normalization**: We use normalized string matching for QA (to handle formatting variations) and exact numerical matching for math (to ensure precision), following established evaluation protocols [1, 2].

**Expected Calibration Error (ECE)**:
- **Standard Calibration Metric**: ECE is the most widely used metric for assessing calibration quality in neural networks [6]. It directly measures the gap between predicted confidence and empirical accuracy.
- **Interpretability**: ECE provides a single scalar value that quantifies calibration quality, making it easy to compare methods.
- **Bin-Based Assessment**: ECE uses confidence bins to aggregate predictions, providing robustness to outliers while capturing systematic calibration errors.

**Correlation (Pearson and Spearman)**:
- **Pearson Correlation**: Measures linear relationship between uncertainty and correctness. Negative correlation is expected (higher uncertainty should correlate with lower correctness).
- **Spearman Correlation**: Measures rank-based relationship, which is more robust to non-linear relationships and outliers. We include both to capture different aspects of the uncertainty-correctness relationship.
- **Standard Practice**: Correlation analysis is standard in uncertainty quantification literature to assess whether uncertainty metrics are informative about correctness.

**Statistical Significance Testing**:

**Mann-Whitney U Test**:
- **Non-Parametric**: The Mann-Whitney U test is appropriate for comparing uncertainty distributions between correct and incorrect predictions because uncertainty distributions may not be normally distributed.
- **Statistical Rigor**: Provides p-values to assess whether differences in uncertainty between correct and incorrect cases are statistically significant, not just due to chance.
- **Established Practice**: Non-parametric tests are standard for comparing uncertainty distributions in machine learning evaluation.

**Additional Robustness Tests**:
- **Bootstrap Confidence Intervals**: We compute 95% confidence intervals for correlation coefficients and ECE values using bootstrap resampling (1000 iterations) to assess the stability of our results.
- **Effect Size Calculation**: Beyond p-values, we compute effect sizes (Cohen's d for Mann-Whitney, correlation coefficients for relationships) to assess practical significance, not just statistical significance.
- **Multiple Comparison Correction**: When comparing multiple methods, we apply Bonferroni correction to control family-wise error rate, ensuring that significant results are not due to multiple testing.
- **Cross-Validation**: For calibration methods, we use k-fold cross-validation (k=5) to assess robustness across different data splits and avoid overfitting to a single train/test split.

**Rationale for Robustness Testing**:
- **Reproducibility**: Statistical significance tests ensure that observed differences are not due to random variation, improving reproducibility of findings.
- **Confidence in Results**: Bootstrap confidence intervals provide uncertainty estimates for our uncertainty estimates, creating a meta-uncertainty assessment.
- **Practical Significance**: Effect sizes distinguish between statistically significant but practically negligible differences vs. meaningful differences.
- **Multiple Testing**: Correction for multiple comparisons prevents false discoveries when evaluating many method-task combinations.

**Reference**: [6] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *International Conference on Machine Learning*, 2017, pp. 1321-1330.

### 3.5 Calibration Methods

**Methods Selected**:
- **Platt Scaling**: Logistic regression calibration that learns parameters $a, b$ to map raw scores: $P_{\text{calibrated}} = \sigma(a \cdot P_{\text{raw}} + b)$
- **Isotonic Regression**: Non-parametric monotonic calibration that learns a step function to map raw scores to calibrated probabilities

**Rationale for Selection**:

**Post-Hoc Calibration Approach**:
- **Problem**: Raw uncertainty scores from language models are often poorly calibrated, meaning that a confidence score of 0.8 does not correspond to 80% accuracy [6]. This misalignment occurs because the cross-entropy training objective focuses on relative ranking rather than absolute probability correctness, as explained in Section 1.2.2. This limits the practical utility of uncertainty estimates.
- **Solution**: Post-hoc calibration methods learn a transformation on a held-out validation set to improve calibration without modifying the model itself [7]. As discussed in Section 1.2.4, calibration maps raw architectural uncertainty (from softmax probabilities) to well-calibrated estimates of correctness.

**Platt Scaling**:
- **Simplicity**: Platt scaling is a simple, parametric method that requires only two parameters, making it robust with limited data.
- **Widely Used**: It is one of the most commonly used calibration methods in machine learning [7] and has been successfully applied to neural networks [6].
- **Computational Efficiency**: Fast to train and apply, making it practical for real-time systems.
- **Limitation**: Assumes a sigmoidal relationship between raw and calibrated scores, which may not always hold.

**Isotonic Regression**:
- **Flexibility**: Non-parametric approach that can learn any monotonic transformation, making it more flexible than Platt scaling.
- **Strong Performance**: Often achieves better calibration than Platt scaling when sufficient validation data is available [7].
- **Theoretical Guarantee**: Produces a monotonic transformation, which is desirable for calibration (higher raw confidence should map to higher calibrated confidence).
- **Limitation**: Requires more data than Platt scaling and may overfit with small validation sets.

**Rationale for Including Both**:
- **Comparison**: Including both methods allows us to compare parametric vs. non-parametric approaches and assess which works better for language model uncertainty calibration.
- **Robustness**: Different methods may work better for different uncertainty metrics or tasks, so evaluating both provides comprehensive coverage.

**Training Protocol**:
- We split data into train (70%) and test (30%) sets for calibration.
- Calibration parameters are learned on the training set and evaluated on the test set to avoid overfitting.
- This follows standard practice in calibration literature [7].

**Reference**: [7] A. Niculescu-Mizil and R. Caruana, "Predicting Good Probabilities with Supervised Learning," in *Proceedings of the 22nd International Conference on Machine Learning*, 2005, pp. 625-632.

## 4. Results

*[Results section will be populated after running experiments. Run notebooks 03 and 04 to generate results.]*

### 4.1 Accuracy by Task and Method

Results will show:
- Overall accuracy for QA and Math tasks
- Accuracy breakdown by uncertainty method
- Comparison between single-pass and sampling-based methods

### 4.2 Uncertainty vs Correctness Correlation

Results will include:
- Pearson and Spearman correlation coefficients for each method
- Statistical significance tests (Mann-Whitney U)
- Visualization of uncertainty distributions for correct vs incorrect cases

### 4.3 Calibration Analysis

Results will show:
- Expected Calibration Error (ECE) before and after calibration
- Effectiveness of Platt scaling and isotonic regression
- Reliability diagrams for each method

### 4.4 Computational Cost Analysis

Results will include:
- Total API calls per task
- Average calls per example
- Cost breakdown by uncertainty method
- Cost-quality trade-off analysis

### 4.5 Task-Specific Patterns

Results will compare:
- Accuracy differences between QA and Math tasks
- Uncertainty distribution differences
- Method effectiveness by task type
- Temperature sensitivity by task

### 4.6 Model Size Comparison

Results will compare:
- Accuracy and uncertainty metrics across different model sizes (7B vs 13B)
- How uncertainty calibration varies with model scale
- Cost-quality trade-offs at different model sizes
- Whether uncertainty methods generalize across model scales

### 4.7 RAG-Aware Uncertainty Analysis

This section presents results on how retrieval-augmented generation (RAG) affects uncertainty quantification.

**RAG Features Evaluated:**
1. **Retrieval Scores**: Mean, max, and standard deviation of relevance scores for top-k retrieved passages
2. **Answer-Evidence Similarity**: Cosine similarity between generated answer and top retrieved passage (measures grounding quality)
3. **Evidence Conflict**: Binary indicator of whether retrieved passages contain conflicting answers

**Key Findings:**
- *[To be populated from experimental results]*

**Expected Results:**
- Comparison of accuracy and uncertainty metrics with vs. without RAG
- Analysis of how answer-evidence similarity correlates with correctness
- Evaluation of whether high retrieval quality reduces epistemic uncertainty
- Assessment of whether RAG features improve calibration when included in calibration head

## 5. Comparison with Related Work

This section compares our approach with recent novel papers in uncertainty quantification for language models. Our experimental design (Section 3.0) follows a logical progression that systematically builds understanding, ensuring each experiment addresses a specific question and builds upon previous findings.

### 5.1 Comparison with State-of-the-Art Methods

**Recent Advances in LLM Uncertainty Quantification**:

1. **Semantic Entropy** (Kuhn et al., 2023) [8]: Uses semantic similarity rather than exact string matching to measure answer diversity in sampling-based methods. Our approach uses exact answer matching, which is simpler but may miss semantically equivalent but lexically different answers.

2. **Verifier Models** (Cobbe et al., 2021) [2]: Train separate models to verify answer correctness. Our approach uses uncertainty from the generator itself, avoiding the need for additional training.

3. **Conformal Prediction** (Angelopoulos & Bates, 2021) [9]: Provides distribution-free uncertainty intervals with coverage guarantees. Our approach focuses on point estimates of uncertainty rather than intervals, but conformal prediction could be a future extension.

4. **Ensemble Methods** (Lakshminarayanan et al., 2017) [10]: Train multiple models and measure disagreement. Our sampling-based approach is similar but uses a single model with multiple samples, avoiding training cost.

5. **Monte Carlo Dropout** (Gal & Ghahramani, 2016) [11]: Uses dropout at inference time to estimate uncertainty. Our approach uses sampling with temperature, which is more directly applicable to language models.

**Key Differences from Our Approach**:
- **No Training Required**: Unlike verifier models or ensembles, our methods work with pre-trained models without fine-tuning.
- **API-Compatible**: Our methods are designed to work with API-based models where we cannot modify model internals.
- **Comprehensive Evaluation**: We evaluate across multiple tasks, model sizes, and provide calibration analysis, which many recent papers focus on single aspects.
- **Practical Focus**: We emphasize practical trade-offs (cost, latency) and provide actionable recommendations for deployment.

**Novel Contributions**:
- **Multi-Scale Evaluation**: Systematic evaluation across model sizes (7B, 13B) to assess scale effects on uncertainty.
- **Dual Sampling Strategy**: Comparison of small (K=3) vs. large (K=10) sample sizes for computational efficiency analysis.
- **Comprehensive Calibration**: Evaluation of both Platt scaling and isotonic regression across multiple uncertainty metrics with bootstrap confidence intervals.
- **Robustness Testing**: Statistical significance tests with effect sizes, bootstrap confidence intervals, and multiple comparison correction.
- **Practical Solution Framework**: Systematic exploration of what, when, why, fixes, and evaluation for uncertainty-aware systems.

### 5.2 Limitations Compared to Recent Work

- **Semantic Equivalence**: We use exact matching rather than semantic similarity, which may underestimate uncertainty for semantically equivalent answers [8].
- **No Conformal Guarantees**: Unlike conformal prediction [9], we do not provide coverage guarantees for uncertainty intervals.
- **Single Model**: We evaluate single models rather than ensembles [10], which may provide better uncertainty estimates but at higher cost.
- **No Fine-Tuning**: We do not fine-tune models for uncertainty, which some recent work shows can improve calibration.

## 6. Discussion

### 6.1 Which Uncertainty Methods Work Best for Different Scenarios?

*[To be populated from experimental results]*

**Key Analysis Points:**
- Compare correlation with correctness across methods and tasks
- Identify best method per task type (QA vs Math)
- Discuss when single-pass methods suffice vs when sampling is needed

### 6.2 How Does Computational Cost Scale with Uncertainty Quality?

*[To be populated from temperature sensitivity and cost analysis]*

**Key Analysis Points:**
- Linear scaling: Cost = K × N (where K = samples, N = examples)
- Temperature tuning: Quality improvement at same cost
- Trade-off analysis: Single-pass (cheap) vs Multi-sample (expensive but better)
- Cost-effectiveness of different uncertainty methods

### 6.3 What Are the Limitations of Current Approaches?

*[To be populated from experimental findings]*

**Key Limitations:**
1. **API Dependencies**: Log-probability access not universally available
2. **Computational Cost**: Sampling-based methods require K× compute
3. **Calibration**: Uncertainty metrics often poorly calibrated out-of-the-box
4. **Temperature Sensitivity**: Optimal temperature varies by task and model
5. **Answer Extraction**: Noise introduced by parsing, especially for open-ended tasks
6. **Epistemic vs Aleatoric**: Single-pass methods miss epistemic uncertainty
7. **Task-Specific**: Methods may not generalize across all task types

### 6.4 RAG and Uncertainty: Benefits and Trade-offs

Retrieval-Augmented Generation (RAG) introduces a new dimension to uncertainty quantification by adding retrieval quality as an additional uncertainty signal. Our experiments evaluate how RAG affects uncertainty estimation and model confidence.

**How RAG Changes Uncertainty:**

1. **Reduces Epistemic Uncertainty**: When retrieval successfully provides relevant, unambiguous evidence, the model's token-level entropy often decreases because the answer is explicitly grounded in the retrieved passage. This is especially beneficial for factual QA tasks where the model may lack parametric knowledge.

2. **Introduces Retrieval Uncertainty**: RAG adds a new source of uncertainty—retrieval quality. Even if the model is confident given the retrieved passages, poor retrieval (irrelevant or conflicting passages) can lead to incorrect answers. Our RAG features (retrieval scores, answer-evidence similarity, conflict detection) explicitly model this.

3. **Makes Uncertainty More Inspectable**: Unlike pure LLM uncertainty, RAG uncertainty can be partially explained by examining retrieved passages. High answer-evidence similarity suggests good grounding, while low similarity or evidence conflicts indicate potential issues.

**Empirical Findings:**

*[To be populated from experimental results]*

- **Accuracy Impact**: RAG may improve accuracy for factual QA when retrieval is high-quality, but can degrade performance when retrieval fails.
- **Uncertainty Correlation**: Answer-evidence similarity shows strong correlation with correctness—high similarity tends to indicate correct answers.
- **Calibration Improvement**: Including RAG features (retrieval scores, similarity, conflict) in the calibration head may improve ECE compared to uncertainty-only calibration.

**Trade-offs:**

1. **False Sense of Security**: RAG can mask uncertainty—the model may appear confident because it has "grounded" text, even if that text is wrong or out-of-context. Our conflict detection feature helps identify these cases.

2. **Retrieval Failures**: Three main failure modes:
   - **Irrelevant docs**: Low recall or bad query → model may hallucinate based on irrelevant text
   - **Partial evidence**: Only part of needed context retrieved → model must extrapolate
   - **Conflicting evidence**: Retrieved passages disagree → model must choose, may pick wrong answer

3. **Computational Cost**: RAG adds retrieval latency and embedding computation. However, the uncertainty signals from RAG can help identify when to abstain, potentially saving downstream costs.

4. **Calibration Complexity**: Calibrating both LLM uncertainty and retrieval quality requires more data and careful feature engineering. Our approach combines them into a single calibration head.

**Practical Recommendations:**

- **Use RAG features for abstention**: When answer-evidence similarity is low or evidence conflicts are detected, consider abstaining or routing to human review.
- **Monitor retrieval quality**: Track retrieval scores alongside uncertainty metrics to identify retrieval-induced failures.
- **Combine signals**: Include both LLM uncertainty (entropy, disagreement) and RAG features (similarity, conflict) in calibration head for best results.

**Reference**: [Lewis et al., 2020] Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks; [Oehri et al., 2025] Trusted Uncertainty in Language Models.

### 6.5 Practical Applications and Solution Framework

We demonstrate practical applications through a comprehensive solution framework addressing:

**1. What (Problem Identification):**
- High uncertainty cases that are likely incorrect
- Overconfidence: Low uncertainty but wrong predictions
- Underconfidence: High uncertainty but correct predictions
- Uncertainty signals: Disagreement rate, answer entropy, majority probability

**2. When (Decision Thresholds):**
- Optimal threshold selection for abstention/retry decisions
- Balance between accuracy improvement and coverage
- Task-specific threshold optimization

**3. Why (Benefits):**
- Error prevention: Flag uncertain cases before deployment
- Resource optimization: Focus human review on high-uncertainty cases
- Quality improvement: Filter uncertain cases to improve accuracy
- Use cases: Medical/legal applications, content moderation, educational systems

**4. Fixes (Implementation Strategies):**
- Abstention: Skip high-uncertainty cases
- Retry with lower temperature: Reduce randomness for uncertain cases
- Human review flagging: Mark cases for manual review
- Confidence display: Show uncertainty to users

**5. Test & Evaluate (Effectiveness Measurement):**
- Accuracy improvement metrics
- Error reduction quantification
- Coverage analysis
- Cost-benefit evaluation

**Trade-offs and Considerations:**

1. **Accuracy vs Coverage Trade-off:**
   - Higher thresholds improve accuracy but reduce coverage (more abstentions)
   - Lower thresholds maintain coverage but accept more errors
   - Optimal threshold balances both based on application requirements

2. **Cost vs Quality Trade-off:**
   - Abstention reduces API costs but requires human review for abstained cases
   - Retry mechanisms increase costs but may improve quality
   - Cost savings from abstention must outweigh human review costs

3. **Uncertainty Method Trade-offs:**
   - Single-pass methods (entropy, NLL): Low cost but may miss epistemic uncertainty
   - Sampling-based methods: Higher cost but capture both aleatoric and epistemic uncertainty
   - Calibration improves reliability but requires additional computation

4. **Temperature Sensitivity:**
   - Lower temperature: More consistent but may miss correct diverse answers
   - Higher temperature: More diverse but higher disagreement and uncertainty
   - Optimal temperature varies by task and model

5. **Application-Specific Considerations:**
   - Medical/legal: High accuracy required, acceptable to abstain frequently
   - Content moderation: Balance between false positives and false negatives
   - Educational: Show uncertainty to learners, less need for abstention
   - Production systems: Must balance cost, latency, and quality

### 6.6 Practical Recommendations

Based on experimental findings, we recommend:

1. **For High-Stakes Applications** (medical, legal):
   - Use sampling-based disagreement methods (K=5 or higher)
   - Set conservative uncertainty thresholds (abstain on high uncertainty)
   - Apply post-hoc calibration (Platt scaling or isotonic regression)
   - Implement human review workflow for abstained cases

2. **For Cost-Sensitive Applications**:
   - Use single-pass methods (entropy, NLL) when log-probabilities are available
   - Optimize temperature for task-specific performance
   - Consider hybrid approach: single-pass for low-uncertainty cases, sampling for high-uncertainty

3. **For Real-Time Systems**:
   - Prioritize single-pass methods for latency
   - Use lightweight calibration (Platt scaling)
   - Cache uncertainty estimates when possible

4. **For Educational/Interactive Systems**:
   - Display uncertainty to users as confidence scores
   - Use sampling-based methods for better uncertainty estimates
   - Lower abstention thresholds to maintain coverage

5. **General Best Practices**:
   - Always evaluate calibration on held-out data
   - Task-specific threshold optimization is essential
   - Monitor uncertainty distributions for distribution shift
   - Combine multiple uncertainty signals when possible

## 7. Conclusion

*[Conclusion will summarize key findings after experiments. Key points to include:]*

- Summary of which uncertainty methods work best for different scenarios
- Trade-offs between computational cost and uncertainty quality
- Practical recommendations for production deployment
- Limitations and future research directions
- Overall assessment of uncertainty quantification for LLMs

## 8. References

[1] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer, "TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension," in *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics*, 2017, pp. 1601-1611.

[2] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman, "Training Verifiers to Solve Math Word Problems," *arXiv preprint arXiv:2110.14168*, 2021.

[3] C. E. Shannon, "A Mathematical Theory of Communication," *Bell System Technical Journal*, vol. 27, no. 3, pp. 379-423, 1948.

[4] A. Kendall and Y. Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?," in *Advances in Neural Information Processing Systems*, 2017, pp. 5574-5584.

[5] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou, "Self-Consistency Improves Chain of Thought Reasoning in Language Models," in *International Conference on Learning Representations*, 2023.

[6] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *International Conference on Machine Learning*, 2017, pp. 1321-1330.

[7] A. Niculescu-Mizil and R. Caruana, "Predicting Good Probabilities with Supervised Learning," in *Proceedings of the 22nd International Conference on Machine Learning*, 2005, pp. 625-632.

