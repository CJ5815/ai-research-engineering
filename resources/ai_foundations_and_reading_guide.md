# AI Foundations and Modern AI Reading Guide

## Purpose

Source reference for the 20-week AI learning curriculum. See the [course reading map](../docs/chapters/ai-foundations-and-reading-guide.md) for current assignments. Develop mathematical understanding, implementation skills, research literacy, and expertise in AI-enabled quantitative finance and behavioral decision science. Use Python, PyTorch, Jupyter, VS Code, Codex and GitHub. Target 6--8 hours per week.

## Primary classical AI textbook

Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*, third edition (2009--2010). This is the edition already owned. It remains valuable for search, planning, uncertainty, decision theory and reinforcement learning, but predates transformers and modern LLM systems. The fourth edition (2020--2021) expands deep learning and other modern topics but also predates much of today's LLM engineering. Upgrading is optional.

-   [Official textbook site](https://aima.cs.berkeley.edu/)
-   [AIMA Python implementations](https://github.com/aimacode/aima-python)

### Chapter priorities (third edition)

  ------------------------------------------------------------------------------------------------------------------------------------------
  Chapters          Subject                               Priority          Modern connection
  ----------------- ------------------------------------- ----------------- ----------------------------------------------------------------
  2                 Intelligent agents                    Core              Agent state, actions, feedback

  3--4              Search                                Core              Search-based reasoning, planning

  5--6              Adversarial search and constraints    Supplementary     Strategic decisions, constrained actions

  7--9              Logic and inference                   Supplementary     Symbolic reasoning, verification

  10--11            Planning                              Core              Task decomposition and execution

  12                Knowledge representation              Core              Knowledge graphs and structured retrieval

  13--15            Probability and uncertain reasoning   Core              Bayesian forecasting and uncertainty

  16--17            Decisions                             Core              Utility, MDPs, POMDPs

  18--20            Learning                              Selective         Classical ML foundations; supplement with modern deep learning

  21                Reinforcement learning                Core              Bandits, adaptive decisions, policy learning

  22--23            NLP                                   Historical        Replace as primary NLP reading with transformer resources

  24--25            Perception and robotics               Optional          Multimodal and embodied AI background

  26--27            Philosophy and future of AI           Selective         Safety and limitations; supplement with current research
  ------------------------------------------------------------------------------------------------------------------------------------------

## Modern topics to supplement

-   Neural networks, backpropagation, optimization and deep learning
-   Tokenization, embeddings, attention, transformers and autoregressive generation
-   Foundation models, inference, sampling, reasoning and test-time computation
-   RAG, vector databases, hybrid retrieval and knowledge graphs
-   Fine-tuning, LoRA, QLoRA, RLHF and preference optimization
-   Tool calling, structured outputs, MCP, agent state and memory
-   Agent workflows, planning, multiagent systems, context engineering and loop engineering
-   Evaluation, verification, observability, security, cost, latency and deployment
-   Multimodal models and human oversight

## Supplementary textbooks

  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Resource                                                                                                                        Role
  ------------------------------------------------------------------------------------------------------------------------------- ------------------------------------------------------------------
  [Understanding Deep Learning --- Simon Prince](https://udlbook.github.io/udlbook/) (2023)                                       Mathematical foundations of modern neural networks

  [Build a Large Language Model (From Scratch) --- Sebastian Raschka](https://github.com/rasbt/LLMs-from-scratch) (2024)          Implement GPT-style models with PyTorch

  [AI Engineering --- Chip Huyen](https://github.com/chiphuyen/aie-book) (2025)                                                   RAG, evaluation and production applications

  [Reinforcement Learning: An Introduction --- Sutton and Barto](http://incompleteideas.net/book/the-book.html) (2nd ed., 2018)   Bandits, MDPs, temporal difference learning and policy gradients

  [Algorithms for Decision Making --- Kochenderfer, Wheeler and Wray](https://algorithmsbook.com/) (2022)                         Probabilistic and sequential decision-making
  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

## Foundational research papers

Dates below refer to initial preprints where applicable. This is a foundational list, not an exhaustive or current literature review.

  --------------------------------------------------------------------------------------------------------------------------------
  Paper                                                                                        Topic
  -------------------------------------------------------------------------------------------- -----------------------------------
  [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)                         Transformers

  [Language Models Are Few-Shot Learners (2020)](https://arxiv.org/abs/2005.14165)             In-context learning

  [Retrieval-Augmented Generation (2020)](https://arxiv.org/abs/2005.11401)                    RAG

  [LoRA (2021)](https://arxiv.org/abs/2106.09685)                                              Parameter-efficient adaptation

  [Training Language Models to Follow Instructions (2022)](https://arxiv.org/abs/2203.02155)   RLHF

  [Chain-of-Thought Prompting (2022)](https://arxiv.org/abs/2201.11903)                        Reasoning prompts

  [ReAct (2022)](https://arxiv.org/abs/2210.03629)                                             Reasoning and acting

  [Reflexion (2023)](https://arxiv.org/abs/2303.11366)                                         Feedback-driven agents

  [Tree of Thoughts (2023)](https://arxiv.org/abs/2305.10601)                                  Search-based reasoning

  [Direct Preference Optimization (2023)](https://arxiv.org/abs/2305.18290)                    Preference learning

  [Self-RAG (2023)](https://arxiv.org/abs/2310.11511)                                          Retrieval and critique

  [DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948)                                       RL and reasoning
  --------------------------------------------------------------------------------------------------------------------------------

For each paper, document its research question, mathematical formulation, experimental design, results, limitations, reproducibility and potential finance applications. Verify bibliographic details and supplement with recent literature when developing each week.

## Mathematical foundations

Use these as derivation and notebook targets, not just formulas to memorize.

### Bayesian inference

$$P(H\mid D)=\frac{P(D\mid H)P(H)}{P(D)}.$$

Exercise: update the probability of an investment thesis after new evidence; test sensitivity to priors and likelihood assumptions.

### Expected utility and sequential decisions

$$a^*=\arg\max_a \sum_s P(s\mid a)U(s,a).$$

$$V^*(s)=\max_a\left[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^*(s')\right].$$

Exercise: compare a normative trading policy against simulated loss-averse and anchoring policies. Include costs and uncertainty; do not assume simulated results establish real trading skill.

### Neural networks and language modeling

$$z=Wx+b,\qquad h=\sigma(z).$$

$$\mathcal L(\theta)=-\sum_t\log p_\theta(x_t\mid x_{<t}).$$

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.$$

Exercise: implement forward propagation, gradient descent, causal attention and a small next-token model. Explain dimensions and numerical stability.

### Retrieval and evaluation

$$\operatorname{cos}(u,v)=\frac{u^\top v}{\|u\|\|v\|}.$$

$$\operatorname{Brier}=\frac1n\sum_{j=1}^n(p_j-y_j)^2.$$

Exercise: compare keyword and embedding retrieval; evaluate recall@k and grounded answer accuracy. Use Brier scores only for explicit probabilistic forecasts with observable outcomes.

## Original 16-week integration proposal

This mapping records the initial proposal. The [20-week reading map](../docs/chapters/ai-foundations-and-reading-guide.md) assigns the current course sequence.

  -----------------------------------------------------------------------------------------------------------------------------------------------------------
  Weeks                   Reading                                                 Implementation and deliverable
  ----------------------- ------------------------------------------------------- ---------------------------------------------------------------------------
  1--2                    AIMA 2--4, 10--11                                       Implement BFS, A\* and a simple stateful agent; compare search costs

  3--4                    AIMA 13--17; Algorithms for Decision Making             Bayesian forecast updater and expected-utility/MDP notebook

  5--6                    Prince; selected AIMA 18--20                            Neural network from scratch, gradient checks, PyTorch comparison

  7--8                    Raschka; Attention Is All You Need                      Tokenizer, causal attention and small GPT-style model

  9--10                   Huyen; RAG and Self-RAG papers; AIMA 12                 Research assistant with citations, retrieval benchmarks and failure cases

  11--12                  AIMA 21; Sutton and Barto; preference-learning papers   Multiarmed bandit and trading-behavior simulation; compare policies

  13--14                  AIMA 2, 10--11; ReAct, Reflexion, Tree of Thoughts      Tool-using agent with bounded feedback loops, verification and logs

  15--16                  Huyen; recent evaluation and agent research             Integrated investment decision-support prototype with held-out evaluation
  -----------------------------------------------------------------------------------------------------------------------------------------------------------

## Classical agents versus LLM agents

Classical AI provides explicit models of states, actions, transitions and objectives. LLM agents often use probabilistic language models to select or propose actions. They do not automatically satisfy rationality or optimality assumptions.

``` mermaid
flowchart TD
    A[Observe and retrieve] --> B[Update state and plan]
    B --> C[Select and execute tool]
    C --> D[Verify against evidence and constraints]
    D --> E{Stop criteria met?}
    E -->|No, within budget| A
    E -->|Yes or budget exhausted| F[Return result or escalate]
```

Test loop-based agents against a single-pass baseline. Track accuracy, tool failures, latency, token cost, iterations and human interventions. Feedback does not imply model-weight updates. Require bounded retries, explicit stopping conditions and human approval for consequential actions.

## Weekly instructional standard

Suggested allocation: 2 hours reading and derivations, 3 hours implementation, 1 hour exercises and evaluation, up to 2 hours optional paper study.

Every weekly module should contain:

1.  Learning objectives and prerequisites.
2.  Assigned textbook sections and research papers with links.
3.  Mathematical notation, assumptions and step-by-step derivations.
4.  A small worked numerical example.
5.  A runnable notebook, progressing from first principles to libraries.
6.  Exercises, tests and separate solutions.
7.  A quantitative finance or behavioral science application.
8.  Evaluation metrics, baselines, limitations and reflection questions.
9.  Reproducible setup instructions and a short GitHub-ready summary.

## Capstone: AI investment decision-support research system

Integrate research retrieval, thesis representation, probabilistic forecasts, analyst conviction, behavioral diagnostics and an evidence-verification loop. Use synthetic or authorized data. Evaluate retrieval accuracy, forecast calibration, decision quality and robustness with chronological holdouts. Compare against simpler baselines and avoid look-ahead bias. Keep human approval for investment decisions; do not connect the educational prototype to live trading.

## Instructions for Codex

-   Read this guide alongside `AGENTS.md` and `master_prompt.md` before generating weekly materials.
-   Treat the existing curriculum as authoritative; propose changes before restructuring it.
-   Verify chapter numbering against the specified edition and do not invent section numbers or citations.
-   Prefer runnable notebooks and tests over illustrative pseudocode alone.
-   Separate established results, hypotheses and speculative applications.
-   Use synthetic data by default; never commit credentials or proprietary research data.
-   Add current papers and official documentation when relevant, recording publication dates and limitations.
-   Update the README and GitHub Pages navigation only after inspecting the repository's existing publishing configuration.
