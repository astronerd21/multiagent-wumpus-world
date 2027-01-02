# multiagent-wumpus-world

Project for "Intelligente Softwareagenten" @ University of Rostock (WS 2026/27). Multiagent Wumpus World simulation using Contract Net Protocol (CNP) and Belief-State Inference.

## Project Overview

This repository contains the source code and evaluation experiments for the term project in the course **Intelligente Softwareagenten** (WS 2026/27) at the University of Rostock.

The goal of this project is to extend the classic "Hunt the Wumpus" environment into a Multi-Agent System (MAS). The following core concepts are planned and being integrated:

* **Communication & Protocols:** Contract Net Protocol (CNP) for decentralized task allocation (e.g., exploration, gold retrieval) using an auction-based mechanism.
* **Knowledge & Logic:** Belief-State Inference to model risk and uncertainty (pits, Wumpus) based on incomplete percepts (breeze, stench).
* **Visualization:** Interactive GUI (Tkinter) for real-time visualization of agent states, percepts, and auction dynamics.

## Requirements & Setup

### Prerequisites

* Python 3.10 or higher
* `customtkinter` (`pip install customtkinter`)

### Installation & Quickstart

1. Clone this repository:
   ```bash
   git clone https://github.com/astronerd21/multiagent-wumpus-world.git
   cd multiagent-wumpus-world
   pip install customtkinter
   ```

2. Run the main application (Interactive GUI):
   ```bash
   python main.py
   ```

## Benchmark Evaluation

Export per-episode data and aggregate results, then generate comparison plots:

```bash
python scripts/export_benchmark.py --episodes 1000
python scripts/plot_results.py
```

Episode CSVs include raw solvability, death, combat, exploration, and per-message-type
counters. `move_actions` counts successful `MOVE_FORWARD` position changes; wall bumps
are excluded. Coverage can exceed 1.0 when agents visit pit cells before dying. The
reported SD uses population standard deviation (`pstdev`). Plot generation adds
derived comparisons and paired Full-Win step statistics to `summary.csv`, writes
`detailed_metrics.csv` with solvable seed sets, and creates the extended metric and
message-type charts.

## Authors & Group Members

* **astronerd21**, **MeisterBrowser**, **mojo532**, **Simon-jz**
* Course: *Intelligente Softwareagenten (23827)*
* Institution: University of Rostock

## AI Disclaimer & Policy Compliance (ACM Policy)

In accordance with the [ACM Policy on Authorship](https://www.acm.org/publications/policies/frequently-asked-questions), we transparently disclose the use of generative AI tools during the development of this project:

- **Tools Used:** ChatGPT, Gemini, and Claude.
- **Scope of Assistance:**
  - **Code & Architecture (ChatGPT, Gemini):** Used to generate the initial runnable baseline (single-agent prototype and repository structure) and to assist with architectural discussions and refactoring.
  - **Quality Assurance (Claude):** Used to help draft unit tests.
- **Verification & Responsibility:** All AI-generated code and test cases were manually reviewed, validated, adapted, and extended by the team. Final architectural decisions, implementations, and academic responsibility rest solely with the listed human authors.