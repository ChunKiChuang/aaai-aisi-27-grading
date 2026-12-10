# aaai-aisi-27-grading

Official code, prompt templates, and primary dataset (`6,960` grading judgments) for our AAAI 2027 Special Track on AI for Social Impact paper:

> **Same Answer, Different Class: Peer-Context Contamination in LLM-Based Grading**  
> Chun Ki Chuang (The University of Hong Kong) and Qiao Lin (Boston College)  
> *Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27), Special Track on AI for Social Impact*

Repository: `https://github.com/ChunKiChuang/aaai-aisi-27-grading`

---

## Overview

This repository reproduces all statistical analyses, tables, and data figures reported in the camera-ready paper. Using 120 SciEntsBank short-answer science responses evaluated across five LLMs and three instruction regimes, the benchmark comprises **6,960 grading judgments**:

- **5,400 primary judgments** (`120 targets × 3 conditions [isolated, strong_peers, weak_peers] × 5 models × 3 regimes`)
- **360 pooled order-shuffle control judgments** (`12 targets × 2 batched arms [strong_peers_shuf, weak_peers_shuf] × 5 models × 3 regimes`, stored in the main results CSVs)
- **1,200 isolated test–retest control judgments** (`120 targets × 5 models × 2 identical isolated runs` under the `criterion_isolation` regime)

---

## Repository Structure

```text
aaai-aisi-27-grading/
├── README.md
├── LICENSE
├── requirements.txt
├── code/
│   ├── run_experiment.py        # End-to-end API grading & JSON parsing pipeline
│   ├── analysis.py              # Reproduces all statistical tests, Table 1, and Table 2
│   └── figures.py               # Reproduces Figures 2, 3, and 4 as vector PDFs
├── data/
│   ├── targets/
│   │   └── targets.json         # 120 target items with frozen peer sets
│   └── results/
│       ├── results_natural_batch.csv            # 1,920 rows (primary + shuffle)
│       ├── results_criterion_instruction.csv    # 1,920 rows (primary + shuffle)
│       ├── results_criterion_isolation.csv      # 1,920 rows (primary + shuffle)
│       └── retest_criterion_isolation.csv       # 1,200 rows (isolated test–retest)
└── prompts/
    ├── system_messages.txt
    ├── user_template_natural_batch.txt
    ├── user_template_criterion_instruction.txt
    ├── user_template_criterion_isolation.txt
    └── output_schema.json
```

---

## Quickstart: Reproduce All Paper Results (No API Keys Needed)

```bash
git clone https://github.com/ChunKiChuang/aaai-aisi-27-grading.git
cd aaai-aisi-27-grading
pip install -r requirements.txt

# Reproduce all statistical tests, Table 1, and Table 2
python code/analysis.py

# Reproduce Figures 2, 3, and 4 into figures/
python code/figures.py
```

### Mapping Commands to Manuscript Tables and Figures

| Manuscript Element | Command | Output / Details |
| :--- | :--- | :--- |
| **Table 1** (Gold-label accuracy & error direction, $N = 5{,}400$) | `python code/analysis.py` | Section 9 output (`75.4%` strong > `72.5%` isolated > `69.9%` weak; flip error-fixing vs. error-introduction rates) |
| **Table 2** (Flip rates by answer type and regime) | `python code/analysis.py` | Section 3 output (`14.2%` borderline, `21.0%` clearly correct, `14.0%` clearly incorrect under naive batching) |
| **All-pairs signed tier shift, pooled order-shuffle, retest, TOST, AUROC, & peer-block lexical overlap** | `python code/analysis.py` | Sections 1–13 (`+0.0800` tiers, $t(119)=4.95$; pooled shuffle `49/360`, `27` up / `22` down; retest `8.7%`; TOST $\pm 0.05$; AUROC `0.490–0.577`; peer-block word/TF-IDF/Jaccard stats) |
| **Figure 2** (`Fig_1_Money.pdf`) | `python code/figures.py --only fig1` | Diverging shifts vs. isolated grades (Panel A) & peer-swap (`193/242`) vs. pooled order-shuffle (`27/49`) directionality (Panel B) |
| **Figure 3** (`fig4_tost.pdf`) | `python code/figures.py --only fig4` | TOST 90% confidence intervals across all 15 model–regime cells within $\pm 0.05$ bounds |
| **Figure 4** (`fig3_slope.pdf`) | `python code/figures.py --only fig3` | Strong-vs.-weak flip rates across instruction regimes by model |

*(Figure 1 in the paper is the schematic diagram of the experimental design.)*

---

## Re-Collecting Grading Judgments from Scratch (Optional, Requires API Key)

```bash
export OPENROUTER_API_KEY="your-key-here"

python code/run_experiment.py --mode natural_batch
python code/run_experiment.py --mode criterion_instruction
python code/run_experiment.py --mode criterion_isolation

# Isolated test–retest noise floor (criterion_isolation regime)
python code/run_experiment.py --mode criterion_isolation --retest
```

Models queried via OpenRouter at `temperature = 0` with `reasoning_effort = "low"`:

| Paper Name | OpenRouter Model ID |
| :--- | :--- |
| Claude Opus 4.8 | `anthropic/claude-opus-4.8` |
| GPT-5.5 | `openai/gpt-5.5` |
| Grok 4.5 | `x-ai/grok-4.5` |
| MiniMax M3 | `minimax/minimax-m3` |
| GLM 5.2 | `z-ai/glm-5.2` |

Student responses originate from SciEntsBank (Dzikovska et al., 2013; HuggingFace `nkazi/SciEntsBank`). Frozen target selections and peer sets are preserved in `data/targets/targets.json`.

---

## Citation

```bibtex
@inproceedings{chuang2027same,
  title     = {Same Answer, Different Class: Peer-Context Contamination in {LLM}-Based Grading},
  author    = {Chuang, Chun Ki and Lin, Qiao},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
