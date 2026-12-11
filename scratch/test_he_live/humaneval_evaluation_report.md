# HumanEval Benchmark Evaluation Report

- **Dataset:** OpenAI HumanEval (1 problems)
- **Samples per Problem ($n$):** 1
- **Evaluated $k$ Metrics:** pass@1
- **Evaluation Mode:** `LIVE`
- **Date Generated:** 2026-12-09 19:55:58

## 1. Overall Performance Comparison

| Architecture | Pass@1 (%) | LLM Calls | Total Tokens | Mean Steps | Avg Exec Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Fixed Sequential) | 100.0% | 4.00 | 4078 | 6.00 | 0.159 |
| **RL Orchestrator (Cost-Aware)** | **100.0%** | **4.00** | **4203** | **6.00** | 0.137 |
| **Delta (Difference)** | +0.0% | +0.00 (+0.0%) | +125 | +0.00 | -0.022 |

## 2. Stratified Performance by Problem Difficulty

| Difficulty | Count | Baseline Pass@1 | RL Pass@1 | Baseline Pass@10 | RL Pass@10 | Pass@1 Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Easy | 0 | 0.0% | **0.0%** | 0.0% | **0.0%** | +0.0% |
| Medium | 1 | 100.0% | **100.0%** | 0.0% | **0.0%** | +0.0% |
| Hard | 0 | 0.0% | **0.0%** | 0.0% | **0.0%** | +0.0% |

## 3. Algorithmic Category Breakdown

| Category | Count | Baseline Pass@1 | RL Pass@1 | Pass@1 Gain |
| :--- | :---: | :---: | :---: | :---: |
| Math | 1 | 100.0% | **100.0%** | +0.0% |
