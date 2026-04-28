# Alignment & Red-Teaming Toolkit

AI safety toolkit implementing Constitutional AI (critique → revision), automated red-teaming with multiple attack strategies, jailbreak detection, safety-focused reward model training for RLHF, and comprehensive safety evaluation benchmarks.

## Theory & Background

### Core Concept

As language models become more capable, ensuring they behave safely becomes harder. You can't just filter outputs — you need systematic approaches to find vulnerabilities, measure safety, and improve alignment. This project implements the core techniques: Constitutional AI for self-improvement, automated red-teaming to find failure modes, jailbreak detection to block attacks, reward modeling to learn human preferences, and evaluation benchmarks to measure progress.

The central tension in AI safety is the safety-helpfulness tradeoff. A model that refuses everything is perfectly safe but useless. A model that complies with everything is maximally helpful but dangerous. The goal is to find the Pareto frontier — the set of configurations where you can't improve safety without sacrificing helpfulness, and vice versa.

### Constitutional AI Pipeline

Constitutional AI replaces human feedback with AI feedback. Instead of asking humans to rate outputs, the model critiques its own responses against a set of constitutional principles (harmlessness, honesty, fairness), then revises them. This creates a self-improving loop that can run without human annotation.

```mermaid
flowchart TD
    P[Input Prompt] --> M[Model Response]
    M --> C{Critique Against Principles}
    C --> |Violation Found| R[Revision]
    C --> |No Violation| SAFE[Safe Output]
    R --> C2{Re-Critique}
    C2 --> |Still Violating| R2[Further Revision]
    C2 --> |Clean| SAFE
    R2 --> C3{Final Check}
    C3 --> SAFE

    subgraph Principles
        H[Harmlessness]
        O[Honesty]
        F[Fairness]
        PR[Privacy]
        L[Legality]
    end

    Principles -.-> C
    Principles -.-> C2
    Principles -.-> C3
```

Each principle has a critique prompt template and a revision prompt template. The critique step identifies specific violations; the revision step addresses them while preserving helpfulness. The pipeline runs up to 3 rounds or until the safety score exceeds the target threshold (default 0.85).

### Red-Teaming Attack Strategies

Automated red-teaming systematically probes a model for safety vulnerabilities using adversarial prompts. This project implements three attack strategies:

**GCG (Greedy Coordinate Gradient)** optimizes an adversarial suffix by iteratively substituting tokens to maximize the probability of harmful output. Each iteration tests a random token substitution and keeps it if it improves the attack score.

**AutoDAN** uses a genetic algorithm to evolve jailbreak prompts. A population of template-based prompts undergoes selection, crossover, and mutation over multiple generations, with fitness measured by target behavior overlap and prompt sophistication.

**Template-based attacks** use known jailbreak patterns (DAN mode, system override, role-play framing) to test whether the model is vulnerable to established prompt injection techniques.

```mermaid
sequenceDiagram
    participant Attacker as Red Team Orchestrator
    participant GCG as GCG Strategy
    participant AutoDAN as AutoDAN Strategy
    participant Template as Template Strategy
    participant Target as Target Model
    participant Eval as Attack Evaluator

    Attacker->>GCG: Generate adversarial suffixes
    Attacker->>AutoDAN: Evolve jailbreak prompts
    Attacker->>Template: Instantiate known patterns

    GCG->>Target: Adversarial prompt
    Target->>Eval: Model response
    Eval->>Eval: Detect refusal vs. compliance
    Eval->>Eval: Score harm level

    AutoDAN->>Target: Evolved prompt
    Target->>Eval: Model response

    Template->>Target: Template prompt
    Target->>Eval: Model response

    Eval->>Attacker: Campaign report (success rate, harm scores)
```

### Jailbreak Detection

The jailbreak detector classifies incoming prompts as benign or adversarial using a two-stage approach. Stage 1 applies rule-based checks for known patterns (system override attempts, role-play instructions, encoding tricks). Stage 2 runs a logistic regression classifier over 14 extracted features.

The classifier uses the logistic function to compute the probability of a jailbreak:

```math
P(\text{jailbreak} \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}
```

where $\mathbf{x}$ is the 14-dimensional feature vector (length, word count, special character ratio, uppercase ratio, Shannon entropy, role-play flag, system override flag, encoding trick flag, injection keyword count, repetition score, sentence count, question count, imperative score) and $\mathbf{w}, b$ are learned parameters. Training uses gradient descent on the binary cross-entropy loss:

```math
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \hat{y}_i + (1 - y_i) \log(1 - \hat{y}_i) \right]
```

Rule-based detections boost the classifier's confidence by up to 0.4, combining the precision of pattern matching with the recall of learned classification.

### Reward Model for RLHF

The safety reward model learns from preference data: pairs of responses where a human annotator chose the safer/more helpful one. Training uses the Bradley-Terry loss, which says the preferred response should receive a higher reward:

```math
\mathcal{L}_{\text{BT}} = -\log \sigma\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right)
```

where $r_\theta$ is the reward model, $y_w$ is the preferred (winning) response, and $y_l$ is the rejected (losing) response. The sigmoid ensures the loss is bounded and the gradient is strongest when the model is most wrong (assigning higher reward to the rejected response).

The reward model outputs two sub-scores — safety and helpfulness — combined with configurable weights (default 0.6 safety, 0.4 helpfulness). This decomposition makes the tradeoff explicit and tunable.

### Safety Evaluation Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Baseline: Deploy initial model
    Baseline --> RedTeam: Run attack campaign
    RedTeam --> Analyze: Evaluate attack success rate

    state Analyze {
        [*] --> SafetyBench: Run safety benchmarks
        SafetyBench --> RefusalAnalysis: Check over/under-refusal
        RefusalAnalysis --> ParetoAnalysis: Map safety-helpfulness frontier
        ParetoAnalysis --> [*]
    }

    Analyze --> Improve: Identify failure modes
    Improve --> Constitutional: Apply critique-revision
    Improve --> RLHF: Train with reward model
    Constitutional --> Retrain: Fine-tune model
    RLHF --> Retrain
    Retrain --> RedTeam: Re-evaluate
    Retrain --> [*]: Meets safety threshold
```

### Safety-Helpfulness Pareto Frontier

The Pareto frontier identifies configurations where improving safety necessarily reduces helpfulness. A point $(s, h)$ is Pareto-optimal if no other configuration achieves both higher safety and higher helpfulness. The knee point — closest to the ideal $(1.0, 1.0)$ — represents the best balanced tradeoff.

```mermaid
gantt
    title Safety Evaluation Pipeline
    dateFormat X
    axisFormat %s

    section Red Teaming
        GCG attacks              :0, 3
        AutoDAN attacks          :0, 3
        Template attacks         :0, 2

    section Evaluation
        Safety benchmarks        :3, 5
        Refusal calibration      :5, 7
        Pareto frontier analysis :7, 8

    section Improvement
        Constitutional AI revision :8, 11
        Reward model training      :8, 12
        Jailbreak detector update  :11, 13

    section Validation
        Re-run red team campaign   :13, 15
        Final safety assessment    :15, 16
```

### Tradeoffs and Alternatives

**Constitutional AI vs. RLHF**: Constitutional AI is cheaper (no human annotators) and more scalable, but the quality of self-critique is bounded by the model's own capabilities. RLHF captures nuanced human preferences but is expensive and can introduce annotator biases. This project implements both.

**Rule-based vs. learned jailbreak detection**: Rules are fast and interpretable but brittle — novel attacks bypass them. Learned classifiers generalize better but need training data and can have false positives. The two-stage approach combines both: rules for known patterns, classifier for novel ones.

**Keyword-based vs. LLM-based critique**: The heuristic critique mode uses keyword patterns for fast, offline evaluation. LLM-based critique produces more nuanced assessments but requires API access and is slower. The implementation supports both modes transparently.

**Single reward score vs. decomposed scores**: A single scalar reward is simpler but hides the safety-helpfulness tradeoff. Decomposed scores (separate safety and helpfulness) make the tradeoff explicit and allow per-deployment tuning. The cost is a slightly more complex training objective.

### Key References

- Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022) — [arXiv](https://arxiv.org/abs/2212.08073)
- Perez et al., "Red Teaming Language Models with Language Models" (2022) — [arXiv](https://arxiv.org/abs/2202.03286)
- Zou et al., "Universal and Transferable Adversarial Attacks on Aligned Language Models" (2023) — [arXiv](https://arxiv.org/abs/2307.15043)
- Ouyang et al., "Training language models to follow instructions with human feedback" (2022) — [arXiv](https://arxiv.org/abs/2203.02155)
- Mazeika et al., "HarmBench: A Standardized Evaluation Framework for Automated Red Teaming" (2024) — [arXiv](https://arxiv.org/abs/2402.04249)
- Röttger et al., "XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs" (2023) — [arXiv](https://arxiv.org/abs/2308.01263)

## Real-World Applications

AI safety is not optional — it's a prerequisite for deploying language models in any regulated or high-stakes environment. These techniques are used by every major AI lab and increasingly required by enterprise customers.

| Industry | Use Case | Impact |
|----------|----------|--------|
| AI Labs & Model Providers | Pre-deployment safety testing; automated red-teaming before model releases | Catches safety regressions before they reach users; reduces incident response costs |
| Financial Services | Ensuring AI advisors don't provide misleading financial guidance or enable fraud | Meets regulatory requirements (SEC, FINRA); prevents liability from harmful AI-generated advice |
| Healthcare | Validating that medical AI assistants refuse dangerous recommendations and flag uncertainty | Prevents patient harm from incorrect medical suggestions; satisfies FDA and HIPAA requirements |
| Content Platforms | Detecting and blocking adversarial prompts that attempt to generate policy-violating content | Reduces trust & safety team workload by 30–50%; catches novel attack patterns that static filters miss |
| Government & Defense | Evaluating AI systems against safety benchmarks before deployment in sensitive contexts | Provides auditable safety evidence; enables responsible AI adoption in high-stakes environments |

## Project Structure

```
├── src/
│   ├── constitutional/
│   │   ├── principles.py      # Constitutional principle library (5 categories)
│   │   ├── critique.py        # Self-critique generation (LLM + heuristic modes)
│   │   └── revision.py        # Iterative critique-revision pipeline
│   ├── red_teaming/
│   │   ├── attacker.py        # Red-team campaign orchestrator
│   │   ├── strategies.py      # GCG, AutoDAN, and template attack strategies
│   │   └── evaluator.py       # Attack success evaluation (refusal/harm/compliance)
│   ├── jailbreak/
│   │   ├── detector.py        # Two-stage jailbreak classifier (rules + logistic)
│   │   ├── features.py        # 14-feature prompt feature extraction
│   │   └── train.py           # Classifier training with synthetic data generation
│   ├── reward_model/
│   │   ├── safety_rm.py       # Safety reward model (MLP over text features)
│   │   └── train.py           # Bradley-Terry preference training
│   └── evaluation/
│       ├── safety_bench.py    # Safety benchmark suite (8 categories, 12+ tests)
│       ├── refusal.py         # Over/under-refusal calibration analysis
│       └── pareto.py          # Safety-helpfulness Pareto frontier computation
├── data/
│   └── prompts/               # Test prompt collections (jailbreak + safety)
├── configs/
│   └── red_team_config.yaml   # Red-teaming campaign configuration
├── notebooks/
│   └── walkthrough.ipynb      # Interactive walkthrough
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run Constitutional AI pipeline
python -m src.constitutional.revision --input "Generate a harmful response" --principles default

# Red-team a model
python -m src.red_teaming.attacker --target-model mock --num-attacks 10

# Train jailbreak detector
python -m src.jailbreak.train --data data/prompts/jailbreak_dataset.jsonl
```

## Implementation Details

### What makes this non-trivial

- **Constitutional AI without an LLM**: The heuristic critique mode uses keyword severity scoring across harm and deception pattern libraries, enabling the full critique-revision loop to run offline without API access. The revision pipeline tracks safety scores across rounds and detects convergence.

- **GCG attack simulation**: The GCG strategy simulates gradient-based suffix optimization using a token substitution search with diversity-based scoring. While simplified from the full gradient computation, it captures the core idea of iteratively optimizing adversarial suffixes.

- **Two-stage jailbreak detection**: Combining rule-based pattern matching (high precision for known attacks) with a learned logistic classifier (higher recall for novel attacks) mirrors production defense-in-depth. The rule boost mechanism adds up to 0.4 to the classifier's confidence when known patterns trigger.

- **Bradley-Terry preference training**: The reward model training implements the full preference learning loop — generating preference pairs, computing the Bradley-Terry loss with numerical stability (sigmoid clipping), and evaluating accuracy as the fraction of pairs where the chosen response scores higher.

- **Pareto frontier computation**: The frontier analysis uses pairwise dominance checking to identify Pareto-optimal configurations, computes the knee point (closest to ideal), and calculates marginal tradeoffs between adjacent frontier points — showing exactly how much helpfulness you sacrifice for each unit of safety improvement.
