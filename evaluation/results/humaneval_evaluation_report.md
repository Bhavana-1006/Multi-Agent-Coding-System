# HumanEval Benchmark Evaluation Report

- **Dataset:** OpenAI HumanEval (5 problems)
- **Samples per Problem ($n$):** 10
- **Evaluated $k$ Metrics:** pass@1, pass@5, pass@10
- **Evaluation Mode:** `SIMULATED`
- **Date Generated:** 2026-10-26 18:38:06

## 1. Overall Performance Comparison

| Architecture | Pass@1 (%) | Pass@5 (%) | Pass@10 (%) | LLM Calls | Total Tokens | Mean Steps | Avg Exec Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Fixed Sequential) | 82.0% | 100.0% | 100.0% | 4.00 | 4264 | 6.00 | 0.206 |
| **RL Orchestrator (Cost-Aware)** | **74.0%** | **99.9%** | **100.0%** | **4.20** | **4937** | **6.86** | 0.181 |
| **Delta (Difference)** | -8.0% | -0.1% | +0.0% | +0.20 (+5.0%) | +673 | +0.86 | -0.025 |

## 2. Stratified Performance by Problem Difficulty

| Difficulty | Count | Baseline Pass@1 | RL Pass@1 | Baseline Pass@10 | RL Pass@10 | Pass@1 Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Easy | 3 | 83.3% | **70.0%** | 100.0% | **100.0%** | -13.3% |
| Medium | 2 | 80.0% | **80.0%** | 100.0% | **100.0%** | +0.0% |
| Hard | 0 | 0.0% | **0.0%** | 0.0% | **0.0%** | +0.0% |

## 3. Algorithmic Category Breakdown

| Category | Count | Baseline Pass@1 | RL Pass@1 | Pass@1 Gain |
| :--- | :---: | :---: | :---: | :---: |
| Arrays | 1 | 90.0% | **70.0%** | -20.0% |
| Data Structures | 1 | 90.0% | **80.0%** | -10.0% |
| Math | 3 | 76.7% | **73.3%** | -3.3% |
