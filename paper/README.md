# Research Paper: Adaptive Multi-Agent Software Engineering via Cost-Aware Reinforcement Learning Orchestration

This folder contains the complete academic research paper prepared for IEEE / ACM conference format (such as ICSE, ASE, FSE, or NeurIPS/ICLR).

---

## 📁 Directory Structure

```text
paper/
├── main.tex                 # Master LaTeX document
├── references.bib           # Complete BibTeX bibliography (17 citations)
├── MANUSCRIPT.md            # Full-length manuscript draft in Markdown with equations & tables
├── figures/                 # Publication-grade figures
│   ├── benchmark_comparison.png
│   ├── confusion_matrix.png
│   └── performance_metrics_dashboard.png
└── sections/                # Modular LaTeX section files
    ├── 00_abstract.tex      # Abstract & IEEE keywords
    ├── 01_introduction.tex  # Context, motivation, RQs, and core contributions
    ├── 02_related_work.tex  # LLM code synthesis, Multi-Agent SE, RL orchestration, APR
    ├── 03_methodology.tex   # Formal MDP formulation, 15D state, action masking, reward, PPO
    ├── 04_architecture.tex  # 7-Agent pool, isolated sandbox, multi-provider engine, Studio UI
    ├── 05_evaluation.tex    # HumanEval + Custom benchmarks, Pass@k, confusion matrix, empirical tables
    ├── 06_discussion.tex    # Qualitative case studies, action masking ablation, cost sensitivity
    ├── 07_threats.tex       # Construct, internal, and external validity
    └── 08_conclusion.tex    # Summary and future work directions
```

---

## 🚀 How to Compile to PDF

### Option 1: Overleaf (Recommended for Collaborative Editing)
1. Select the `paper/` folder and compress it into a `.zip` archive.
2. Go to [Overleaf](https://www.overleaf.com) and click **New Project** $\rightarrow$ **Upload Project**.
3. Upload the `.zip` archive. Overleaf will automatically detect `main.tex` and compile the PDF with standard IEEEtran formatting.

### Option 2: Local LaTeX Compilation (TeX Live / MiKTeX / MacTeX)
In your terminal, navigate to the `paper/` directory and run:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Or using `latexmk`:
```bash
latexmk -pdf main.tex
```

---

## ✏️ Customizing Author & Affiliation Details

In `paper/main.tex`, update lines 24–30:
```latex
\author{
    \IEEEauthorblockN{Your Name}
    \IEEEauthorblockA{\textit{Your Department / Institution} \\
    \textit{City, Country} \\
    Email: your.email@institution.edu}
}
```

For double-blind review submissions, retain the anonymous block as currently configured.

---

## 📖 Immediate Reading in Markdown

You can immediately read and preview the full paper with KaTeX math and high-resolution figures by opening [`paper/MANUSCRIPT.md`](./MANUSCRIPT.md).
