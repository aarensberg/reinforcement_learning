## Overview
In this project, you will implement a deep reinforcement learning (DRL) algorithm covered in this course and train an agent in a trading environment. You will then use the observed results to guide and assess improvements to your initial implementation.

### Team Organisation

Work in teams of **exactly two students** (except for one pre-approved individual group). Each team submits one shared code implementation and evaluation CSV file, and gives one presentation.

### Project Requirements

1. **Implement course algorithms.** Choose one or two DRL algorithms covered in the course, implement them, and train an initial agent to establish a baseline. Explain why the chosen algorithm(s) are suitable for the task.
2. **Analyse the initial results.** Examine training behaviour and agent performance to identify limitations and opportunities for improvement.
3. **Optimise based on evidence.** Use your observations to motivate changes, for example to hyperparameters, network architecture, input features, reward design, or the training procedure. Compare the results with your baseline and explain what worked, what did not, and why.

### Deliverables and Schedule

- **Upload your code:** Jupyter Notebooks or Python scripts containing the algorithm implementation, training, optimisation experiments, and evaluation.
- **Upload `evaluation_results.csv`:** Generate this file for your final agent using the provided evaluation function.
- **Give a presentation of no more than 10 minutes per team, followed by Q&A:** Explain your choice of algorithm, the initial results, your optimisation ideas and their rationale, the experiments conducted, and the resulting performance compared with the baseline.

No written report is required. Upload the code and evaluation CSV **before your presentation**. Presentations will take place during **the last class session**.

### Environment
We will use Gym Trading Env as our trading environment. (https://gym-trading-env.readthedocs.io/en/latest/)

- This is a gymnasium-compatible environment designed to simulate trading (stocks or crypto) from historical market data.
- Its goal is to provide a fast and customizable platform for training RL agents in a trading scenario.

We will use BTC/USDT hour step historical data from Binance for training and evaluation. All students must use the same fixed evaluation period: **2026-08-17 00:00 UTC to 2026-09-17 00:00 UTC (exclusive)**, covering all complete days from August 17 through September 16. Do not change the evaluation dates for submission. Training uses only data from before the test period, with no overlap between training and test data.

Following code blocks demonstrate how to set up the environment and evaluate your agent.

### Grading Criteria

- **Implementation — 25%:** Correct implementation of a DRL algorithm covered in the course, with a functioning training and evaluation process.
- **Optimisation — 50%:** Analysis of observed results, well-motivated improvements, systematic experiments, and clear comparisons with the initial baseline. Explain both successful and unsuccessful changes.
- **Presentation — 25%:** Clear explanation of the algorithm choice, optimisation rationale, experimental results, and conclusions.

**Bonus:** The **top 3 teams** ranked by agent performance on the submitted evaluation results will each receive a **10% bonus** on their project grade.
