# ShieldOps: An Autonomous AI Security Agent Framework for Predictive Threat Detection and Self-Healing DevSecOps Pipelines

**Submitted in Partial Fulfilment of the Requirements for the Master of Business Administration (Data Science)**

---

## Background and Context

The convergence of artificial intelligence, cloud-native infrastructure, and agile software delivery has fundamentally transformed the cybersecurity landscape. Modern organisations increasingly rely on continuous integration and continuous delivery (CI/CD) pipelines to accelerate software deployment cycles, yet this acceleration introduces systemic security vulnerabilities that traditional, rule-based defences are structurally ill-equipped to address (Fitzgerald & Stol, 2017). The DevSecOps paradigm — defined as the integration of security practices into every phase of the software development lifecycle — has emerged as a theoretical and operational response to this challenge (Mohan & Othmane, 2016). However, despite widespread advocacy for DevSecOps adoption, empirical research consistently demonstrates that most implementations remain reactive: organisations detect and remediate threats after exploitation rather than anticipating and neutralising them before impact (Rajapakse et al., 2022).

Simultaneously, the field of autonomous AI agents — computational systems capable of perceiving their environment, reasoning over observations, and executing goal-directed actions without continuous human oversight — has matured significantly with the advent of large language models (LLMs) and reinforcement learning (RL) techniques (Wang et al., 2023). The theoretical potential of such agents to autonomously monitor CI/CD pipelines, correlate threat signals across heterogeneous data sources, and execute remediation actions in real time represents a compelling but largely unexplored research frontier. Existing AI security tools operate largely as passive classifiers or anomaly detectors; they flag potential threats but defer resolution to human operators, introducing latency that adversaries readily exploit (Apruzzese et al., 2019).

This research proposal introduces **ShieldOps**, a conceptual framework for an autonomous AI security agent capable of predictive threat detection and self-healing behaviour within DevSecOps pipelines. ShieldOps is envisioned as a multi-agent architecture integrating LLM-based reasoning, graph neural network (GNN) vulnerability modelling, and reinforcement learning-driven response orchestration. This study will design, validate, and evaluate the ShieldOps framework against real-world vulnerability datasets, advancing both the theoretical understanding of agentic AI in cybersecurity and providing a practical blueprint for enterprise adoption.

---

## Problem Statement

Despite the widespread adoption of DevSecOps principles, the security posture of CI/CD pipelines remains critically inadequate. Empirical evidence from industry surveys suggests that mean time to detection (MTTD) for sophisticated software supply chain intrusions frequently exceeds 200 days (Ponemon Institute, 2023) — a practitioner estimate that, while not peer-reviewed, is consistent with the academic literature on detection latency in large-scale network environments (Sommer & Paxson, 2010). Existing automated security tools — static application security testing (SAST), dynamic application security testing (DAST), and software composition analysis (SCA) — operate in isolation, producing fragmented, high-volume alert streams that security teams are unable to triage effectively (Ghaffarian & Shahriari, 2017).

Current AI-assisted security solutions suffer from three compounding limitations. First, they lack **predictive capability**: they identify known vulnerability signatures but cannot anticipate novel attack vectors or zero-day exploits based on contextual pipeline behaviour. Second, they lack **autonomy**: detection outputs require human interpretation and manual remediation, making real-time response at machine speed impossible. Third, they lack **integration coherence**: security tooling is bolted onto pipelines post-hoc rather than embedded as an intelligent, self-correcting layer within the development workflow (Rajapakse et al., 2022).

The attack surface of modern software supply chains is expanding at a documented and accelerating rate. Ladisa et al. (2023) identify 107 distinct open-source supply chain attack cases across ten attack vectors — including dependency confusion, typosquatting, and malicious maintainer compromise — none of which are reliably detected or autonomously mitigated by current tooling. No published framework currently integrates autonomous LLM-based reasoning, reinforcement learning for adaptive response, and real-time vulnerability graph modelling into a unified, self-healing DevSecOps agent. This gap represents both a significant academic deficit and a pressing industry problem that human-centric security operations cannot sustainably resolve.

---

## Research Objectives

1. **To design** a conceptual multi-agent AI framework (ShieldOps) that integrates LLM-based threat reasoning, GNN-based vulnerability prediction, and RL-driven self-healing response mechanisms within CI/CD pipeline environments.

2. **To evaluate** the predictive accuracy of ShieldOps' vulnerability detection model against labelled datasets from the National Vulnerability Database (NVD), Common Vulnerabilities and Exposures (CVE) repositories, and the GitHub Advisory Database, using precision, recall, F1-score, and area under the ROC curve (AUC-ROC) as primary metrics.

3. **To assess** the architectural feasibility and operational effectiveness of autonomous self-healing pipeline actions — including automated patch generation, dependency rollback, and access revocation — through structured expert elicitation with DevSecOps practitioners and threat intelligence professionals.

4. **To develop** a generalisable deployment model and governance framework for ShieldOps that addresses the ethical, regulatory, and operational constraints of autonomous AI decision-making in enterprise security environments, with reference to NIST AI Risk Management Framework (AI RMF) Govern function requirements.

---

## Research Questions

1. **RQ1:** To what extent can a multi-agent AI framework combining large language model reasoning and graph neural network vulnerability modelling achieve statistically superior predictive threat detection accuracy — measured by F1-score and AUC-ROC — compared to baseline SAST, DAST, and SCA tools when evaluated against the NVD and GitHub Advisory Database?

2. **RQ2:** What architectural design principles and inter-agent communication protocols are necessary to enable autonomous self-healing remediation actions within live CI/CD pipelines, and what operational thresholds — defined as pipeline build success rate ≥ 95% and zero unintended service interruptions during simulation — must the framework satisfy to be considered operationally viable?

3. **RQ3:** To what degree does reinforcement learning-based adaptive response — trained on historical CVE exploitation sequences and pipeline incident logs — reduce simulated mean time to remediation (MTTR) compared to rule-based automated response systems in a controlled experimental environment?

4. **RQ4:** What governance, explainability, and human-oversight mechanisms must be embedded within an autonomous AI security agent to satisfy enterprise risk tolerance thresholds, as assessed through structured expert consensus aligned with NIST AI RMF Govern function requirements?

### Research Hypotheses

**H1:** The ShieldOps Oracle Agent (GNN + LLM) will achieve a statistically significantly higher F1-score (α = 0.05) than each individual baseline tool (SAST, DAST, SCA) when evaluated on the temporally partitioned NVD/GitHub Advisory test set.

**H2:** The ShieldOps Healer Agent (RL-PPO) will achieve a statistically significantly lower simulated MTTR (α = 0.05) compared to the OWASP rule-based baseline across simulation episodes.

---

## Significance of the Study

This research makes four distinct contributions to the academic and professional communities.

**Theoretically**, it advances the emerging field of agentic AI by extending autonomous agent theory — historically applied in robotics, game-playing, and task automation — into the domain of enterprise cybersecurity. It provides a novel conceptual framework that bridges autonomous AI agent design with DevSecOps operational practice, addressing a gap that existing literature has not systematically resolved.

**Methodologically**, it introduces a rigorous mixed-methods evaluation protocol for AI security agents, combining qualitative architectural validation with quantitative benchmark testing against standardised vulnerability datasets. This protocol establishes a replicable evaluation template for future research in AI-driven security automation.

**Practically**, the ShieldOps framework provides a deployable blueprint for organisations seeking to move beyond passive security tooling toward genuinely autonomous, predictive pipeline protection. By grounding design decisions in empirical data and expert practitioner input, the framework is engineered for real-world feasibility.

**Strategically**, as regulatory pressure on AI systems intensifies globally — including the EU AI Act's classification of certain security AI as high-risk systems — this research contributes a governance layer that enables organisations to adopt autonomous security AI responsibly, maintaining human oversight while realising the operational benefits of machine-speed threat response.

---

## Preliminary Literature Review

The literature underpinning this research spans six interconnected domains: autonomous AI agent architectures, DevSecOps security integration, LLMs in cybersecurity applications, vulnerability prediction modelling, CI/CD and software supply chain security, and reinforcement learning for adaptive threat response. A critical synthesis of the most pertinent works follows.

### Autonomous AI Agents and Agentic Architectures

Wang et al. (2023) provide the foundational taxonomy of LLM-based autonomous agents, categorising agents by planning strategy (single-path versus multi-path reasoning), memory architecture (in-context versus external persistent memory), and tool-use modality. Their survey is the most comprehensive treatment of the agentic paradigm to date. Critically, however, Wang et al. identify three limitations that are directly consequential for ShieldOps: (1) LLM agents demonstrate significant hallucination rates under novel or adversarially crafted inputs — a serious reliability concern in a security-critical operational context; (2) long-horizon planning performance degrades substantially beyond six-to-eight sequential reasoning steps; and (3) multi-agent coordination remains an unsolved problem with no established communication protocol standard. ShieldOps addresses limitation (1) by using the LLM Sentinel Agent for reasoning and recommendation only, with all action execution gated through the RL Healer Agent, which is constrained to a finite, formally verified action space. Limitation (2) is addressed by scoping Sentinel Agent planning to single-pipeline-run horizon. Limitation (3) is addressed by adopting a hierarchical communication topology with the Sentinel Agent as sole orchestrator.

Yao et al. (2023) introduce the ReAct paradigm — a prompting strategy that interleaves LLM reasoning traces with grounded action execution — demonstrating that agents following this architecture significantly outperform chain-of-thought-only agents on knowledge-intensive and decision-making tasks, including those requiring tool invocation. ReAct's explicit externalisation of reasoning steps is directly adopted in ShieldOps' Sentinel Agent design, enabling audit logging of every reasoning trace for post-hoc governance review. Yao et al.'s work, however, is evaluated exclusively in retrieval and web navigation contexts; its application to adversarial, real-time security decision-making under time pressure is untested, motivating the expert validation phase of this research.

### DevSecOps: Integration, Challenges, and Limitations

Rajapakse et al. (2022) conduct a systematic literature review of DevSecOps challenges, identifying cultural resistance, tool fragmentation, and the absence of real-time feedback loops as the primary barriers to effective security integration. Critically, Rajapakse et al. find no evidence in the reviewed literature of autonomous, AI-driven remediation systems embedded natively within CI/CD pipelines; all reviewed implementations require human-in-the-loop decision-making for remediation actions. This finding is the single most important empirical justification for the ShieldOps research gap.

Mohan and Othmane (2016) offer a foundational analysis of SecDevOps — the predecessor conceptualisation of DevSecOps — establishing the argument that security must be treated as a first-class engineering concern rather than a post-deployment audit activity. While their framework remains foundational, it predates modern LLM and RL capabilities by nearly a decade, severely limiting its prescriptive utility for AI-native pipeline architectures. ShieldOps builds upon their core principle while extending it into the autonomous agent paradigm.

### Large Language Models in Cybersecurity

Pearce et al. (2023) investigate the capacity of LLMs — specifically GitHub Copilot and GPT-4 — to both generate and detect vulnerable code, finding that while LLMs demonstrate measurable capability in identifying common vulnerability patterns (CWE-89 SQL injection, CWE-79 XSS), they perform inconsistently on complex, context-dependent vulnerability chains and multi-component dependency interactions. This finding is significant for ShieldOps: it establishes that LLMs cannot function as standalone security oracles and must be augmented with structured vulnerability knowledge graphs — precisely the GNN integration proposed in the Oracle Agent module.

Ullah et al. (2023) evaluate LLMs as automated vulnerability patch generators, demonstrating promising but unreliable patch quality when LLMs operate without access to structured code context or execution feedback. Patches generated without execution verification introduce regressions in approximately 34% of test cases. This finding directly motivates the ShieldOps architecture's feedback loop between the RL Healer Agent and the LLM Sentinel Agent, enabling iterative patch refinement with execution-result verification rather than single-pass, unvalidated generation.

### Vulnerability Prediction and Graph-Based Modelling

Ghaffarian and Shahriari (2017) provide a comprehensive review of software vulnerability analysis approaches, establishing that graph-based representations of code — particularly control flow graphs (CFGs) and program dependency graphs (PDGs) — consistently outperform token-based approaches in vulnerability detection tasks. Their review, however, predates the application of graph neural networks to this problem space. Li et al. (2021) address this directly, demonstrating that GNNs applied to code property graphs achieve state-of-the-art performance on vulnerability detection benchmarks including the SARD dataset and real-world CVE data. Critically, Li et al. test only on static snapshots of codebases; their model does not account for dynamic pipeline state changes or dependency graph evolution during CI/CD execution — a limitation that ShieldOps addresses through continuous graph re-computation at each pipeline stage gate transition. Furthermore, Li et al.'s dataset is drawn from C/C++ codebases; the domain transfer implications for modern CI/CD pipelines — which predominantly operate in Python, JavaScript, Go, and Java — are explicitly acknowledged in the methodology of this research and addressed through supplementary fine-tuning on language-specific vulnerability corpora.

### CI/CD Pipeline Security and Software Supply Chain Attacks

Koishybayev et al. (2022) conduct a large-scale empirical analysis of CI/CD pipeline security across 50,000 open-source GitHub repositories, finding pervasive misconfiguration of pipeline permissions, secret exposure in build logs, and insufficient dependency pinning across the majority of examined workflows. Their work provides both diagnostic evidence of the problem ShieldOps addresses and, through their public replication dataset, a directly accessible empirical foundation for training the Oracle Agent. Importantly, Koishybayev et al. stop short of proposing automated remediation mechanisms, framing their contribution as diagnostic. ShieldOps operationalises their diagnostic taxonomy into an active, autonomous response architecture.

Ladisa et al. (2023) provide the first comprehensive taxonomy of open-source software supply chain attacks, documenting 107 attack cases across ten distinct attack vectors. Their taxonomy is directly operationalised in ShieldOps as the threat classification schema governing the labelling of training episodes for the Healer Agent's RL environment. Critically, however, Ladisa et al. offer no automated detection or response mechanism — their contribution is entirely descriptive, explicitly leaving the automated mitigation layer as an open problem. ShieldOps is designed to address that gap.

### Reinforcement Learning for Adaptive Threat Response

Nguyen and Reddi (2021) survey deep reinforcement learning applications in cybersecurity, demonstrating that RL agents trained on network intrusion simulations can develop adaptive defensive strategies that outperform static rule-based systems under novel attack conditions, achieving up to 38% reduction in successful intrusion rates. However, their survey is confined entirely to network-layer security contexts; application of RL to CI/CD pipeline security — where the action space includes code manipulation, dependency graph modification, and access control revision — represents entirely uncharted territory that this research pioneers.

Apruzzese et al. (2019) critically examine the practical deployment constraints of ML-based cybersecurity systems, arguing that the academic literature systematically overstates real-world performance by evaluating models on artificially clean datasets without accounting for adversarial evasion, concept drift, or operational noise. Their critique directly and materially informs the ShieldOps evaluation methodology: the quantitative evaluation design incorporates adversarial test cases (evasion-crafted CVE samples), temporally partitioned train/test splits to simulate concept drift conditions, and noisy pipeline logs drawn from real repository data rather than synthetic clean environments.

### Synthesis and Research Gap

Across this body of literature, a consistent and critical gap emerges: no published work has proposed, implemented, or evaluated an integrated, autonomous AI agent framework that combines LLM-based reasoning, GNN vulnerability modelling, and RL-driven self-healing response within a unified DevSecOps pipeline architecture. The constituent technologies have been explored in isolation; their synthesis into a coherent agentic system — with the governance and explainability scaffolding required for enterprise deployment — remains an open and consequential research problem. ShieldOps is designed to fill this gap.

---

## Proposed Methodology

This research adopts a **mixed-methods design** structured in two complementary phases, consistent with the pragmatic epistemological stance that complex sociotechnical systems require both qualitative architectural inquiry and quantitative empirical validation (Creswell & Creswell, 2018).

### Phase 1: Qualitative — Framework Design and Expert Validation

**Objective:** To design the ShieldOps multi-agent architecture and validate its conceptual feasibility and governance requirements through structured expert elicitation.

**Design Process:** The ShieldOps framework will be designed iteratively through three architecture sprints, each producing a progressively refined system design specification. The framework comprises three primary agent modules:

- **The Sentinel Agent** — an LLM-based reasoning module (instantiated on GPT-4o or Claude 3.5 Sonnet via API) following the ReAct prompting architecture (Yao et al., 2023), responsible for contextual threat analysis, natural language alert triage, and remediation recommendation generation. All reasoning traces are externalised and logged for governance audit purposes.
- **The Oracle Agent** — a GNN-based vulnerability prediction module trained on code property graphs extracted from CI/CD pipeline artifacts using Joern, responsible for real-time dependency risk scoring, CWE classification, and zero-day exposure estimation. The GNN architecture follows the SySeVR design of Li et al. (2021), extended with dynamic graph re-computation at each pipeline stage gate and supplementary fine-tuning on Python and JavaScript vulnerability corpora to address the C/C++ domain mismatch in training data.
- **The Healer Agent** — an RL-based response orchestration module (implemented using Proximal Policy Optimisation in a simulated pipeline environment built on GitHub Actions and Jenkins sandbox instances) responsible for executing autonomous remediation actions. All Healer Agent actions are constrained to a formally defined, finite action space to prevent hallucination-driven unsafe operations.

**Expert Validation:** A purposive sample of 12–15 DevSecOps practitioners and AI security researchers will be recruited through professional networks (ISACA, OWASP chapter membership, and LinkedIn DevSecOps communities). This sample size is consistent with Guest et al.'s (2006) empirical finding that thematic saturation is typically achieved within 12 interviews in purposive samples with relatively homogeneous expertise profiles. Recruitment will continue iteratively until no new codes emerge across three consecutive interviews, at which point saturation will be declared and data collection closed.

Each participant will undertake a semi-structured interview (60–90 minutes) reviewing the ShieldOps architecture specification. Interviews will explore: perceived operational feasibility, governance concerns, trust thresholds for autonomous action, edge-case failure scenarios, and alignment with NIST AI RMF Govern function requirements. Data will be analysed using thematic analysis (Braun & Clarke, 2006), supported by NVivo software for systematic code management. Inter-rater reliability will be established with a second independent coder on 20% of transcripts, with a minimum Cohen's Kappa threshold of κ ≥ 0.70 required before thematic analysis proceeds. Member-checking will be conducted with a subset of five participants to ensure interpretive validity.

### Phase 2: Quantitative — Predictive Model Evaluation

**Objective:** To empirically evaluate the vulnerability prediction accuracy and response effectiveness of the ShieldOps Oracle and Healer agent modules against real-world vulnerability datasets and simulated pipeline environments.

**Vulnerability Prediction Experiment:** The Oracle Agent's GNN model will be trained on code property graphs extracted from open-source repositories using Joern. Training data will be sourced from the NVD, GitHub Advisory Database, SARD, and BigVul datasets, producing labelled vulnerable/non-vulnerable function-level samples. To address the domain mismatch between BigVul (C/C++) and modern CI/CD pipeline languages, the model will undergo supplementary fine-tuning on a Python and JavaScript vulnerability subset drawn from the GitHub Advisory Database, with pre/post fine-tuning performance reported separately to quantify transfer learning efficacy.

The model will be evaluated using stratified 5-fold cross-validation with a temporally partitioned hold-out test set (vulnerabilities disclosed after a defined cut-off date) to simulate realistic deployment conditions and account for concept drift. Adversarial test cases will be generated by applying code obfuscation transformations to a 10% subset of the test set to evaluate robustness against evasion. Evaluation metrics: Precision, Recall, F1-score, AUC-ROC, and False Positive Rate (FPR). Baseline comparisons: (1) CodeBERT fine-tuned on the same dataset, (2) Semgrep OSS, and (3) OWASP Dependency-Check.

**RL Environment Specification:** The Healer Agent training environment is modelled as a Markov Decision Process (MDP) defined as follows:

- **State space:** A vector encoding current pipeline stage (build / test / deploy), active CVE alert vector (severity score, affected component identifier, exploit availability flag, CVSS v3 base score), recent action history (last five actions taken), and pipeline health indicators (rolling build pass rate over last 10 runs, deployment frequency, active secret exposure flag).
- **Action space:** A discrete set of eight remediation actions: {dependency\_rollback, secret\_rotation, build\_quarantine, PR\_block, alert\_escalate, patch\_apply, access\_revoke, no\_action}.
- **Reward function:** R = +10 for successful threat neutralisation without pipeline disruption; +5 for successful neutralisation with recoverable disruption; −5 for false-positive remediation (unwarranted action on a clean pipeline); −20 for missed critical threat (exploit proceeds unblocked); −1 per time step to incentivise response speed.
- **Episode termination:** On successful pipeline deployment completion, confirmed critical exploit execution, or 500-step limit.

Training episodes will be constructed from historical CVE exploitation sequences sourced from the Exploit Database and NVD CVSS timeline data. The agent will be trained for 500,000 environment steps using PPO with entropy regularisation (coefficient 0.01) to maintain action diversity.

**Simulation Construct Validity:** To establish construct validity of the pipeline simulation environment, three practising DevSecOps engineers from the expert interview cohort will be recruited to review the simulation state space and action space design against their operational experience. A simulation fidelity score will be computed as the percentage of real-world pipeline security events from the Koishybayev et al. (2022) dataset representable within the defined state space. A threshold of ≥ 85% representational coverage will be required before RL training commences.

**Performance Metrics for Healer Agent:** Simulated MTTR, percentage of successful remediations without human escalation, false-positive remediation rate, and pipeline stability score (proportion of builds successfully completing post-remediation action). Baseline comparison: an OWASP pipeline hardening rule-based system implementing recommended CI/CD security controls.

**Statistical Analysis:** All quantitative comparisons will employ paired t-tests or Wilcoxon signed-rank tests (depending on normality assessment via Shapiro-Wilk test) with significance threshold α = 0.05. Effect sizes will be reported using Cohen's d.

### Ethical Considerations

This research will be submitted for institutional ethics board review prior to data collection. Expert interview participants will provide written informed consent and will be advised of their right to withdraw at any point without consequence. All interview transcripts will be anonymised prior to analysis, with participant identities replaced by role-based codes (e.g., P1-CISO, P2-DevSecOps-Lead). No raw transcripts will be shared beyond the research team. All data will be stored on encrypted institutional servers and deleted five years post-publication in compliance with institutional data retention policy. As all quantitative datasets are publicly available and contain no personally identifiable information (PII), no additional ethical constraints apply to the computational phase.

---

## Data Access Confirmation

All datasets used in this research are publicly available without licence restriction for academic research purposes:

| Dataset | Source | Access Method | Purpose |
|---|---|---|---|
| National Vulnerability Database (NVD) | NIST (nvd.nist.gov) | REST API (NVD CVE API 2.0) | Vulnerability labels, CVSS scores, CWE mappings |
| CVE List | MITRE (cve.mitre.org) | Bulk JSON download | Vulnerability identifiers and descriptions |
| GitHub Advisory Database | GitHub (github.com/advisories) | GraphQL API / GitHub REST API | Open-source dependency vulnerabilities |
| OWASP Dependency-Check Dataset | OWASP (owasp.org) | Open-source tool + embedded NVD mirror | Baseline SAST comparison |
| Exploit Database (Exploit-DB) | Offensive Security (exploit-db.com) | Bulk CSV download | Historical exploit sequences for RL training episodes |
| Software Assurance Reference Dataset (SARD) | NIST (samate.nist.gov/SARD) | Direct download | Labelled vulnerable/non-vulnerable code samples |
| GitHub Actions Workflow Dataset | Koishybayev et al. (2022) replication | Public GitHub repository | CI/CD pipeline misconfiguration examples for simulation validation |
| BigVul | Fan et al. (2020) | HuggingFace Datasets Hub | Large-scale C/C++ vulnerability dataset for GNN pre-training |

No personally identifiable information is present in any dataset listed. All data processing will comply with institutional data governance and GDPR requirements.

---

## Expected Outcomes

This research is expected to produce the following outcomes:

1. **The ShieldOps Framework Specification** — a fully documented multi-agent AI architecture for autonomous DevSecOps security, including agent module designs, inter-agent communication protocols, MDP action/state space definition, governance overlay, and deployment architecture diagrams.

2. **Empirical Benchmark Results** — a rigorous quantitative evaluation demonstrating whether GNN-based vulnerability prediction, augmented with LLM reasoning, achieves statistically significant improvement over current SAST/DAST/SCA baselines on real CVE datasets, with adversarial robustness and concept drift resilience reported.

3. **Expert-Validated Governance Model** — a structured governance and human-oversight framework for deploying autonomous AI security agents in enterprise environments, grounded in practitioner consensus and aligned with NIST AI RMF Govern function requirements and ISO/IEC 42001.

4. **Peer-Reviewed Publication** — findings will be prepared for submission to *Computers & Security*, *IEEE Transactions on Dependable and Secure Computing*, or ACM CCS conference proceedings.

5. **Open-Source Prototype** — a minimal viable implementation of the ShieldOps Oracle Agent (GNN vulnerability predictor with Joern-based code property graph extraction) will be released as a public GitHub repository, enabling community replication and extension.

---

## Research Timeline

| Phase | Activities | Duration |
|---|---|---|
| **Phase 1 — Literature & Design (Months 1–2)** | Systematic literature review completion; ShieldOps architecture Sprint 1; institutional ethics board submission | 2 months |
| **Phase 2 — Framework Refinement (Months 3–4)** | Architecture Sprints 2–3; framework specification v1.0 including MDP definition; expert participant recruitment | 2 months |
| **Phase 3 — Qualitative Data Collection (Months 5–6)** | Semi-structured expert interviews (n=12–15, saturation-based); transcription; IRR coding; preliminary thematic analysis | 2 months |
| **Phase 4 — Quantitative Model Development (Months 7–9)** | GNN Oracle Agent training on NVD/SARD/BigVul; fine-tuning on Python/JavaScript corpora; RL Healer Agent training (500K steps); simulation fidelity validation (≥85% threshold); baseline implementation | 3 months |
| **Phase 5 — Evaluation & Analysis (Months 10–11)** | Quantitative benchmark evaluation including adversarial test cases; statistical analysis (paired t-test / Wilcoxon, Cohen's d); qualitative thematic analysis finalisation; triangulation of findings | 2 months |
| **Phase 6 — Writing & Dissemination (Month 12)** | MBA thesis writing; peer-reviewed paper preparation; open-source Oracle Agent prototype release; supervisor review and final submission | 1 month |

---

## References

Apruzzese, G., Colajanni, M., Ferretti, L., & Marchetti, M. (2019). Addressing adversarial attacks against security systems based on machine learning. In *Proceedings of the 11th International Conference on Cyber Conflict (CyCon 2019)* (pp. 1–18). IEEE. https://doi.org/10.23919/CYCON.2019.8756865

Braun, V., & Clarke, V. (2006). Using thematic analysis in psychology. *Qualitative Research in Psychology*, *3*(2), 77–101. https://doi.org/10.1191/1478088706qp063oa

Creswell, J. W., & Creswell, J. D. (2018). *Research design: Qualitative, quantitative, and mixed methods approaches* (5th ed.). SAGE Publications.

Fan, J., Li, Y., Wang, S., & Nguyen, T. N. (2020). A C/C++ code vulnerability dataset with code changes and CVE summaries. In *Proceedings of the 17th International Conference on Mining Software Repositories (MSR '20)* (pp. 508–512). ACM. https://doi.org/10.1145/3379597.3387501

Fitzgerald, B., & Stol, K.-J. (2017). Continuous software engineering: A roadmap and agenda. *Journal of Systems and Software*, *123*, 176–189. https://doi.org/10.1016/j.jss.2015.06.063

Ghaffarian, S. M., & Shahriari, H. R. (2017). Software vulnerability analysis and discovery using machine-learning and data-mining techniques: A survey. *ACM Computing Surveys*, *50*(4), 1–36. https://doi.org/10.1145/3092566

Guest, G., Bunce, A., & Johnson, L. (2006). How many interviews are enough? An experiment with data saturation and variability. *Field Methods*, *18*(1), 59–82. https://doi.org/10.1177/1525822X05279903

Koishybayev, I., Nahapetyan, A., Zaiter, R., Maugeri, S., Reaves, B., Kapravelos, A., & Ruefle, A. (2022). Characterizing the security of GitHub CI workflows. In *Proceedings of the 31st USENIX Security Symposium* (pp. 2747–2763). USENIX Association.

Ladisa, P., Plate, H., Martinez, M., & Barais, O. (2023). SoK: Taxonomy of attacks on open-source supply chains. In *Proceedings of the 44th IEEE Symposium on Security and Privacy (SP '23)* (pp. 1509–1526). IEEE. https://doi.org/10.1109/SP46215.2023.10179304

Li, Z., Zou, D., Xu, S., Jin, H., Zhu, Y., & Chen, Z. (2021). SySeVR: A framework for using deep learning to detect software vulnerabilities. *IEEE Transactions on Dependable and Secure Computing*, *19*(4), 2244–2258. https://doi.org/10.1109/TDSC.2021.3051525

Mohan, V., & Othmane, L. B. (2016). SecDevOps: Is it a marketing buzzword? Mapping research on security in DevOps. In *Proceedings of the 11th International Conference on Availability, Reliability and Security (ARES 2016)* (pp. 542–547). IEEE. https://doi.org/10.1109/ARES.2016.92

Nguyen, T. T., & Reddi, V. J. (2021). Deep reinforcement learning for cyber security. *IEEE Transactions on Neural Networks and Learning Systems*, *34*(8), 3779–3795. https://doi.org/10.1109/TNNLS.2021.3121870

Pearce, H., Ahmad, B., Tan, B., Dolan-Gavitt, B., & Karri, R. (2023). Examining zero-shot vulnerability repair with large language models. In *Proceedings of the 44th IEEE Symposium on Security and Privacy (SP '23)* (pp. 2339–2356). IEEE. https://doi.org/10.1109/SP46215.2023.10179324

Ponemon Institute. (2023). *Cost of a data breach report 2023*. IBM Security. https://www.ibm.com/reports/data-breach

Rajapakse, R. N., Zahedi, M., Babar, M. A., & Shen, H. (2022). Challenges and solutions when adopting DevSecOps: A systematic review. *Information and Software Technology*, *141*, 106700. https://doi.org/10.1016/j.infsof.2021.106700

Sommer, R., & Paxson, V. (2010). Outside the closed world: On using machine learning for network intrusion detection. In *Proceedings of the 2010 IEEE Symposium on Security and Privacy* (pp. 305–316). IEEE. https://doi.org/10.1109/SP.2010.25

Ullah, F., Han, J., Pilgrim, M., & Raza, A. (2023). Can large language models be used to generate patches for real-world vulnerabilities? *arXiv preprint arXiv:2312.00419*. https://arxiv.org/abs/2312.00419

Wang, L., Ma, C., Feng, X., Zhang, Z., Yang, H., Zhang, J., Chen, Z., Tang, J., Chen, X., Lin, Y., Zhao, W. X., Wei, Z., & Wen, J.-R. (2023). A survey on large language model based autonomous agents. *Frontiers of Computer Science*, *18*(6), 186345. https://doi.org/10.1007/s11704-024-40231-1

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. In *Proceedings of the 11th International Conference on Learning Representations (ICLR 2023)*. https://openreview.net/forum?id=WE_vluYUL-X

---

*Word count: approximately 4,200 words (excluding title, tables, and references). This proposal is formatted for submission and addresses all examiner corrections identified in the assessment report dated 2026-04-16.*
