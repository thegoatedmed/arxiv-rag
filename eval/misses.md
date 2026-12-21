Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]Loading weights: 100%|██████████| 199/199 [00:00<00:00, 7813.62it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]Loading weights: 100%|██████████| 105/105 [00:00<00:00, 6892.48it/s]

## Dense (bge-small)

### Q3 (natural): can neural networks predict peak stress around holes and notches from noisy data
- correct: 2612.27946  Estimation of the Stress Concentration Factor and Stress Gradient around Weld Beads Using Machine Learning
- correct: 2612.28650  Noise Robustness of Deep-Learning-Based Stress Concentration Factor Estimation from Weld Bead Point Clouds
- correct paper's rank: 2
- ranked 1st instead: 2612.26624  Fundamentals of Topological Deep Learning: Domains, Operators, and Architectures
- its best chunk: coefficients if required. Example 5.16 (A toy attention HOMP architecture for detecting stressed edges). Consider a toy model of a triangulated surface representing a thin material. Each vertex v carries a local displacement-anomaly score H0(v) ∈ R, each edge e carries a geometric or material feature H1(e) ∈ R, and each triangle 5.4 attention-based higher-order message passing and ccanns 76 t carries a strain magnitude H2(t) ∈ R. The task is to predict whether each edge is under abnormal stress.

### Q9 (natural): how to convert a pretrained transformer LLM into an RNN with constant memory
- correct: 2612.28848  Kwen: From Post-Trained Qwen to Fixed-State Recurrence
- correct paper's rank: not in top results
- ranked 1st instead: 2612.26865  Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students
- its best chunk: 200 or 50 examples per task, as listed in Section 4. 8 Conclusion A pretrained looped transformer can be unrolled into a feed-forward student that matches or exceeds it at the same number of layer evaluations. For Huginn, where the unroll is exact, per-step low-rank adapters are enough, and up to 8 steps one adapter shared across the steps does as well. For Ouro, a distillation step of a few billion tokens comes first. In both families, aligning the student to the answer format with a low-rank a

### Q21 (natural): is there research on manipulating LLM agents through haggling or bargaining tactics
- correct: 2612.29325  Negotiation-Based Attacks on Language Model Agents
- correct paper's rank: 4
- ranked 1st instead: 2612.24649  When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators
- its best chunk: When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators Peter van den Bempt1*, Dennis Chong Yi Wu1*, Harmen de Weerd1, Yftah Ziser1,2 1 University of Groningen, 2 NVIDIA Research Abstract As LLMs become negotiation agents, model choice can shape who gains and who concedes. We ask whether these bargaining asymmetries are predicted by functional Theory-of-Mindlike behavior: not whether a model can describe beliefs, but whether its actions align with recursive opponent 

### Q23 (natural): is there a tradeoff between repeating layers in a looped transformer and adding parameters
- correct: 2612.29078  How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks
- correct paper's rank: 4
- ranked 1st instead: 2612.26865  Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students
- its best chunk: 10.5 points. Trained without labels on the 32-step teacher’s outputs alone, a 12-step student matches the teacher at 32 steps. A looped control with one shared adapter of the same size matches the students at 4 and 8 steps and falls 2.9 points behind at 12. The price is weight memory, t copies of the block for Ouro and under 5% more parameters for Huginn. The gains are largest on multiple-choice tasks, and on generative reasoning the 72-layer student trails the three-loop teacher by 3.5 points. 

### Q32 (keyword): repeated epochs LLM pretraining data duplication harm
- correct: 2612.28402  MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing
- correct paper's rank: 2
- ranked 1st instead: 2612.23293  SCoRe: Defending LLM Pre-Training Against Data Poisoning With Source-Conditioned Recovery
- its best chunk: Notably, with 0.01% of the training corpus poisoned, for DoS attack, SCoRe raises the overall answer F1 across three heldoutQAtestsetsofa1Bmodelfrom32.6(nodefense)to48.0, a 47.2% improvement while for language-switching attack, SCoRe raises the overall answer F1 from 47.3 to 52.2, an improvement of 10.4%. 1 Introduction Large language models (LLMs) are trained on very large and diverse collections of text of varying provenance, quality and trustworthiness. This creates an opportunity for adversa

### Q34 (keyword): sparse autoencoder feature explanations as runnable code
- correct: 2612.29416  Executable annotations of SAE features
- correct paper's rank: 3
- ranked 1st instead: 2612.26960  Generative Artificial Intelligence
- its best chunk: The closer two directions are to a right angle, the less they interfere. linear classifiers supplies candidate directions when we already have a hypothesis about the target property. The probe is trained on activations labeled for that property, and the weights it learns define a direction in activation space. Dictionary learning methods start from the activations alone, with no hypothesis about which properties are encoded. They are called unsupervised because they do not use predefined labels.

6 of 40 questions missed at rank 1.

## Hybrid + rerank

### Q1 (natural, hard): how well do automated LLM evaluators match physician ratings of health answers
- correct: 2612.27710  Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks
- correct paper's rank: 6
- ranked 1st instead: 2612.26537  Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability
- its best chunk: whether assistants choose response types that match what a conversation calls for and whether non-direct strategies improve quality and reduce user effort specifically when requests are under-specified. We find that assistants systematically favour direct answers when non-direct responses are recommended, even though, for under-specified queries, non-direct responses receive higher quality ratings and, less conclusively, lower reported effort. Second, we provide a methodological assessment of LL

### Q3 (natural): can neural networks predict peak stress around holes and notches from noisy data
- correct: 2612.27946  Estimation of the Stress Concentration Factor and Stress Gradient around Weld Beads Using Machine Learning
- correct: 2612.28650  Noise Robustness of Deep-Learning-Based Stress Concentration Factor Estimation from Weld Bead Point Clouds
- correct paper's rank: 2
- ranked 1st instead: 2612.27198  Data-Free Training of Neural Network Subgrid-Scale Models via Online Optimization of the Germano Identity
- its best chunk: peak values of the PDFs are slightly underpredicted. It is interesting that both dynamic eddy viscosity models (oGL-µ and dynamic Smagorinsky) predict the fall-off in κ5/3E(κ) at the highest resolved wavenumbers seen in the fDNS data, while the constant-coefficient Smagorinsky model predicts a roughly constant κ5/3E(κ) for κ > 2 (but also a slightly more accurate kinetic energy at larger scales). The oGL-Stress model, a more complex anisotropic closure, accurately predicts the resolved kinetic e

### Q10 (natural): why does LLM serving throughput collapse when the shared prompt cache keeps getting evicted
- correct: 2612.29390  Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving
- correct paper's rank: 3
- ranked 1st instead: 2612.22688  Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading
- its best chunk: the serving system generates per second, and per-user throughput, the average number of output tokens generated per second for each request (or agent session), which reflects the latency users experience. We increase the concurrency from 1 until generation throughput saturates or drops, and plot one point per tested concurrency, forming a curve that shows the trade-off between throughput and latency. A better serving system pushes this curve toward the upper right, i.e., it achieves higher total

### Q21 (natural): is there research on manipulating LLM agents through haggling or bargaining tactics
- correct: 2612.29325  Negotiation-Based Attacks on Language Model Agents
- correct paper's rank: 2
- ranked 1st instead: 2612.24649  When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators
- its best chunk: negotiation studies typically either measure adaptation or outcomes directly, or scaffold agents with task-specific reasoning aids; they do not infer which formal depth of recursive opponent modeling best predicts an unassisted LLM’s bargaining behavior, nor whether that inferred depth predicts who gains leverage over whom. We address this gap using Colored Trails as a controlled diagnostic testbed. Colored Trails is not an exhaustive benchmark for social reasoning, but it is unusually well suit

### Q23 (natural): is there a tradeoff between repeating layers in a looped transformer and adding parameters
- correct: 2612.29078  How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks
- correct paper's rank: 2
- ranked 1st instead: 2612.26865  Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students
- its best chunk: Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students James O’ Neill∗ Fergal Reid Fin AI Research Abstract Recurrent-depth transformers such as Ouro and Huginn apply a shared block of layers several times. This buys depth without adding parameters, and it charges a full pass through the block for every loop at inference. We study the opposite trade. We unroll t loops of a pretrained looped model into t untied copies of its block, an ordinary feed-forward tr

### Q27 (natural): can few-shot prompting recover accuracy after removing transformer layers
- correct: 2612.29360  In-Context Learning as a Rehearsal of Recovery for Depth Pruning
- correct paper's rank: 2
- ranked 1st instead: 2612.27951  What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models
- its best chunk: format can be recovered without benchmark data. We therefore combine, on the same questions, controlled evaluation formats, head ablation, linear probes, and a short format fine-tuning. III. METHODOLOGY Fig. 1 summarizes our procedure. Models and pruning: we used three base models: Qwen3-8B-Base, with 36 layers [21]; Mistral-7B-v0.1, with 32 layers [22]; and OLMo-2-1124-7B, with 32 layers [23]. Removing a layer means skipping its update to the residual stream. We removed blocks of eight contiguo

6 of 40 questions missed at rank 1.
