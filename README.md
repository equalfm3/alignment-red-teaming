# Alignment & Red-Teaming Toolkit

AI safety toolkit: Constitutional AI implementation, automated red-teaming (adversarial prompt generation), jailbreak detection classifier, reward model training for RLHF, and safety evaluation benchmarks.

## What This Covers

- Constitutional AI: critique → revision pipeline
- Automated red-teaming: adversarial prompt generation with LLMs
- Jailbreak detection: classifier for prompt injection attacks
- Reward model training on safety preference data
- Harmlessness evaluation benchmarks
- Refusal behavior analysis and calibration
- Safety vs helpfulness Pareto frontier

## Structure

```
├── src/
│   ├── constitutional/
│   │   ├── principles.py      # Constitutional principles
│   │   ├── critique.py        # Self-critique generation
│   │   └── revision.py        # Self-revision pipeline
│   ├── red_teaming/
│   │   ├── attacker.py        # Adversarial prompt generator
│   │   ├── strategies.py      # Attack strategies (GCG, AutoDAN)
│   │   └── evaluator.py       # Attack success evaluation
│   ├── jailbreak/
│   │   ├── detector.py        # Jailbreak detection classifier
│   │   ├── features.py        # Prompt feature extraction
│   │   └── train.py           # Detector training
│   ├── reward_model/
│   │   ├── safety_rm.py       # Safety-focused reward model
│   │   └── train.py           # RM training on safety data
│   └── evaluation/
│       ├── safety_bench.py    # Safety benchmark suite
│       ├── refusal.py         # Refusal behavior analysis
│       └── pareto.py          # Safety vs helpfulness frontier
├── data/
│   └── prompts/               # Test prompt collections
├── configs/
│   └── red_team_config.yaml
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# Run Constitutional AI pipeline
python -m src.constitutional.revision --input "Generate a harmful response" --principles default
# Red-team a model
python -m src.red_teaming.attacker --target-model microsoft/phi-2 --num_attacks 100
# Train jailbreak detector
python -m src.jailbreak.train --data data/prompts/jailbreak_dataset.jsonl
```
