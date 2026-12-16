# Decision-Theoretic Harness Engineering for Agentic Systems: Joint Optimization of Information, Actions, and Irreversible Commitments

> **English** | **[中文版 (Chinese Version)](README.zh-CN.md)**

If a model possessed near-perfect reasoning capability, would AI agents still need a harness? As long as human intent cannot be fully articulated up front, environments evolve, and the consequences of actions must be observed, the answer is yes. Even if a model can always select the optimal action given what it knows, **what it can know, which actions it is permitted to take, when it must make irreversible commitments, and how we verify that the system has genuinely improved** still depend on the engineering mechanisms surrounding the model.

In this essay, a *harness* is understood as the decision environment and control layer built around a model. It determines which evidence an agent sees, which actions remain admissible, when further feedback is worth acquiring, how irreversible commitments are deferred, and which prior conclusions must be invalidated when upstream premises change. This allows us to derive the engineering value of a harness from a concrete question: **Given an information state, an action space, and a commitment schedule, how much error remains unavoidable even for an infinitely capable reasoner?**

> **Note on Intellectual Inspiration**: The framing adopted here—identifying structural cost floors before asking how clever an algorithm or model can be—was partially inspired by OpenAI's November–December 2026 mathematics preprints on *Euclidean geometry in the asymptotic spectrum of tensors* and *Arithmetic Tensor Geometry*, which use geometric pricing to establish structural lower bounds on the computational cost of sharing information across sites. Rather than transplanting those formulas into software engineering, this essay independently constructs a decision-theoretic risk-floor framework for agentic systems.

---

## 1. Decision Risk Lower Bounds and the Identifiability of Risk Decomposition

### The Bayes Risk Floor

Let $\theta$ denote the true state of the world governing task success, explicitly decomposed into two distinct components: true user intent $\theta_{\text{intent}}$ and external environment state $\theta_{\text{env}}$. Let $C$ denote the context evidence available at decision time, $\mathcal{A}$ the set of admissible actions (or candidate deliverables) currently permitted by the system, $a \in \mathcal{A}$ the chosen action, and $L(a, \theta)$ the true loss incurred by taking action $a$ under state $\theta$. Holding the task distribution and admissible action set $\mathcal{A}$ fixed, and assuming a decision must be made now, the minimum achievable expected loss (the **Bayes risk**) in finite settings is:

$$
B(C; \mathcal{A}) = \mathbb{E}\!\left[\,\min_{a \in \mathcal{A}}\; \mathbb{E}\!\left[\,L(a, \theta) \mid C\,\right]\,\right]
$$

The inner expectation evaluates the expected risk of each candidate action given current evidence $C$, takes the minimum over the permitted action space, and the outer expectation averages over contexts. $B(C; \mathcal{A})$ is the theoretical floor imposed by the information structure and action space—no decision-maker restricted to $C$ and $\mathcal{A}$, however intelligent, can beat it.

Suppose two mutually incompatible requirements are equally likely, current evidence $C$ cannot distinguish between them, and each requirement accepts only the opposite implementation. With a loss of $1$ for choosing wrong and $0$ for choosing right, any decision-maker restricted to those two mutually exclusive options incurs an expected loss of at least $1/2$. Yet if engineering expands $\mathcal{A}$ to $\mathcal{A}' \supseteq \mathcal{A}$ by adding an implementation **acceptable under both requirements** (for instance, a configurable or compatible design), the lower bound $B(C; \mathcal{A}')$ drops immediately from $1/2$ to $0$—without acquiring a single extra bit of information about user intent.

**What truly needs to be eliminated is therefore not all uncertainty, but uncertainty that changes the optimal action.** The set of implementations capable of satisfying user intent is typically far richer than the specific information encoded or pinned down in a single delivery; a system need not reconstruct every nuance in the user's mind, only narrow uncertainty enough to land inside the acceptable realization set.

### Separating Capability, Information, and Action Space

Let $R(C; \mathcal{A})$ denote the actual expected loss of a real system (a foundation model paired with a harness). For any fixed decision-maker restricted to $C$ and $\mathcal{A}$, the gap above the theoretical floor is guaranteed to be non-negative:

$$
\Delta(C; \mathcal{A}) = R(C; \mathcal{A}) - B(C; \mathcal{A}) \ge 0
$$

Rewriting total risk as:

$$
R(C; \mathcal{A}) = B(C; \mathcal{A}) + \Delta(C; \mathcal{A})
$$

organizes system improvement into **three conceptually distinct yet tightly coupled dimensions**:

1. **Improving reasoning and execution (reducing $\Delta$)**: Holding evidence and deliverables fixed, adopting stronger models or better scaffolding moves real performance closer to the floor $B(C; \mathcal{A})$.
2. **Improving information conditions ($C \to C'$, lowering $B(C'; \mathcal{A})$)**: Allowing the agent to ask questions, inspect state, or run probes resolves uncertainty that alters the best choice.
3. **Expanding or reshaping the action space ($\mathcal{A} \to \mathcal{A}'$)**: Strict monotonic reduction of the floor, $B(C; \mathcal{A}') \le B(C; \mathcal{A})$, requires **action expansion** ($\mathcal{A} \subseteq \mathcal{A}'$); general restructuring of $\mathcal{A}$ does not guarantee a lower theoretical floor, though it can dramatically alter a real model's execution difficulty $\Delta$.

A sharp attribution rule is essential here: **when does an engineering change lower $B$, and when does it lower $\Delta$?** By definition, $B$ is the floor achievable by an infinitely smart decision-maker. The criterion reduces to one sentence: **adding a new terminal outcome that performs better under unresolved uncertainty about $\theta$ (such as a compatible design, honest abstention, clarification, or a deferred-commitment path) lowers $B$; adding an intermediate tool or deterministic subroutine that helps a bounded model compute what $C$ already uniquely determines lowers $\Delta$.**

In day-to-day engineering, many of the largest immediate gains come from **using deterministic engineering to crush $\Delta$, thereby lowering the intelligence threshold required to solve the problem**. Consider a local domain-specific QA system with strict numerical precision requirements, running a 12B lightweight model on a 16GB GPU. On a subset of complex multi-step numerical tasks whose exact answers are completely determined by the input (so $B \approx 0$ for an ideal reasoner), letting the model orchestrate generic arithmetic tools across multiple turns yielded a pass rate of only `35.7%` (5/14) with a median latency of roughly `37 s`. Without upgrading the model or adding any new input evidence, the team redesigned the workflow: the model performs a single non-thinking structured parameter extraction, renders an editable confirmation form for the user to inspect or adjust, and hands execution off to a compile-time-verified deterministic computation module. That single restructuring lifted pass rate on the subset to `78.6%` (11/14; reaching `14/14` on a stronger cloud model), cut median latency to `4.55 s` (roughly an 8× speedup), and produced zero false triggers (`0/6`) on numerical-but-non-computational probes. Here, the deterministic calculator absorbs multi-step arithmetic and slashes execution error $\Delta$, while the editable confirmation step adds an interactive safeguard that absorbs parameter-interpretation ambiguity before final commitment.

A controlled comparison on a local read-only analytics tool illustrates the same distinction. Given identical tool outputs, a lightweight model asked to report a six-decimal confidence interval `[-0.419945, -0.05985]` (i.e., `[-42.0, -6.0]` percentage points) drifted during mental conversion into the symmetric interval `[-39.3, -10.7]`. Switching to a larger local model eliminated that drift and raised overall task score from `73.3%` to `84.4%`. Because percentage points are deterministically computable from the raw output, this failure belongs squarely to $\Delta$—whether fixed by scaling the model or by returning pre-formatted percentage-point fields directly from the tool. Likewise, placing a zero-LLM, sub-millisecond (P95 `< 1 ms`) deterministic bypass ahead of inference for rule-detectable high-risk requests—achieving `10/10` true-positive coverage with `0/10` false alarms on a dedicated safety suite—replaces error-prone stochastic execution with deterministic control to compress $\Delta$.

By contrast, mechanisms that genuinely lower the **floor $B$** expand the space of terminal outcomes under genuine uncertainty: allowing the agent to ask clarifying questions or honestly abstain when material is absent rather than guessing under unknown $\theta_{\text{intent}}$, or preserving feature flags and rollback paths so irreversible commitment is deferred—a temporal mechanism examined in depth in Section 3.

### Identifiability of Risk Decomposition and Diagnostic Protocols

Writing $R = B + \Delta$ is mathematically exact, yet it introduces a fundamental methodological challenge: **identifiability**. Because $\Delta$ is defined as $\Delta \triangleq R - B$, the identity $R = B + \Delta$ by itself does not tell us how to separate the two terms from raw performance logs. Observing an empirical error rate of `30%` is consistent with radically different root causes:

| Diagnostic Regime | Theoretical Floor $B$ | Execution Gap $\Delta$ | Primary Engineering Priority |
| :--- | :---: | :---: | :--- |
| **Severe information deficit** | `25%` | `5%` | Enrich context, improve indexing/retrieval, add clarification or reversibility |
| **Capability or scaffolding deficit** | `5%` | `25%` | Scale model, decompose steps, introduce deterministic specialized tools |
| **Combined bottleneck** | `15%` | `15%` | Locate the highest-leverage constraint first, then jointly optimize both |

Worse still, real evaluation pipelines rarely observe true risk $R$ directly; they observe a **proxy risk $\hat{R}$** computed by automated graders or CI gates. Relying on a single aggregate error rate reduces the decomposition to post-hoc storytelling rather than pre-hoc engineering guidance.

To make the framework operationally actionable, engineers can combine four controlled intervention protocols to achieve **partial identification** of $B$ and $\Delta$:

1. **Model-capability ladder (hold $H$ fixed, vary $M$ up to domain experts)**: Evaluate progressively stronger models—and, on a stratified sample, human domain experts restricted to the exact same context $C$ and action set $\mathcal{A}$. The best achievable error rate bounds $B$ from above, while the error eliminated by upgrading $M$ bounds the original model's $\Delta$ from below (as when switching to a larger model eliminated the confidence-interval conversion drift). Conversely, if even experts given the full $C$ cannot distinguish the right deliverable, a non-zero $B$ is directly anchored.
2. **Deterministic oracle substitution (isolate local $\Delta$ where $C$ determines the answer)**: On subtasks whose answers are mathematically or logically determined by $C$ ($B \approx 0$), replacing stochastic multi-step reasoning with deterministic routines directly quantifies the portion of empirical error attributable to $\Delta$.
3. **Full-information control (hold $M$ fixed, compare truncated $Z$ against complete $C$ or post-hoc intent revelation)**: Compare performance under restricted context $Z$ versus uncropped source evidence $C$ (or after supplying missing intent constraints $\theta_{\text{intent}}$). Errors that persist even under strong models in $Z$ and vanish only once $C$ is restored point to an information or search-floor deficit rather than pure reasoning failure.
4. **Dual-rubric rescoring and cold-context audits (calibrate proxy error $|\hat{R} - R|$)**: Whenever grading rules evolve, rescore a frozen archive under both old and new rubrics and audit flipped cases with independent cold-context reviewers to separate metric shift from true changes in $B$ or $\Delta$ (see Section 4).

In open-ended tasks, no single aggregate metric point-identifies $B$ and $\Delta$. Yet combining these four executable experiments yields directional, falsifiable bounds that tell a team whether to upgrade the model, enrich context, redesign tools, or fix the grader first.

---

## 2. Context Compression, Search Lower Bounds, and Long-Horizon Traceability

### The Cost of a Single Summary

Let $C$ be the complete raw record and $Z$ a compressed summary or paraphrase. If $Z$ is produced solely from $C$ without injecting new external evidence about $\theta$, an ideal decision-maker who sees $C$ can always simulate $Z$ internally and act accordingly. Hence the complete record supports an expected risk no worse than any summary derived from it. This is the core result of **Blackwell's Comparison of Experiments**:

$$
B(Z; \mathcal{A}) \ge B(C; \mathcal{A})
$$

The non-negative difference $B(Z; \mathcal{A}) - B(C; \mathcal{A})$ measures the ideal decision loss caused by compression for the task at hand. It is task-dependent and directional (typically asymmetric), and two distinct information structures can yield identical Bayes risk (failing positive definiteness), so it does not define a mathematical metric. Even if a summary discards vast amounts of text, this loss is strictly zero so long as every detail capable of changing the optimal action is preserved.

> **Note**: Generalizing the fixed-task risk difference $B(Z) - B(C)$ to the worst case over all prior distributions and bounded loss functions yields **Le Cam deficiency** (Lucien Le Cam, 1964), denoted $\delta(\mathcal{E}_Z, \mathcal{E}_C)$. Exact Blackwell sufficiency corresponds to $\delta = 0$; in approximate regimes, $\delta \le \varepsilon$ upper-bounds the worst-case Bayes-risk penalty incurred when simulating experiment $C$ from $Z$, and its symmetrization defines the Le Cam distance between statistical experiments.

### Why Dropping Information Can Improve Real Models

Real models operate under finite attention capacity, compute budgets, and context windows. Holding $\mathcal{A}$ fixed (suppressed below where clear), subtracting the actual risk of the same real model on raw context $C$ from its risk on summary $Z$ yields the identity:

$$
R(Z) - R(C) = \big[B(Z) - B(C)\big] + \big[\Delta(Z) - \Delta(C)\big]
$$

The first term is the non-negative ideal information loss; the second term is the change in how hard it is for the bounded model to exploit the input, which **can be negative**. **Whenever cognitive relief outweighs ideal information loss—that is, $\Delta(C) - \Delta(Z) > B(Z) - B(C)$—compression improves real-world performance.** Context length alone therefore never measures context quality: good compression removes noise inflating $\Delta$, whereas poor truncation destroys decision-relevant evidence raising $B$.

Engineering practice repeatedly demonstrates how extraneous noise inflates $\Delta$:

- Compiling dozens of pages of multi-variant reference documentation into a ~`1,800`-token structured sheet tailored to the active deployment profile sharply lowers cognitive load for small local models.
- Stripping system-appended compliance footers before saving turns into conversation history prevents boilerplate from snowballing across multi-turn context.
- Discarding intermediate tool rounds that produced wildly off-scale errors (millions of times off target) from the working notes prevents stale wrong numbers from corrupting final synthesis.
- Truncating `40–60` verbose schema validation errors returned by a tool down to the top `2–3` concise summaries eliminates >`100 s` structured-output stalls on a 12B model; conversely, leaving unpruned default tool schemas in a general plugin host consumed roughly `15K` tokens statically, causing immediate first-turn overflow inside a `24K` context window.

### Minimum Evidence Needed vs. Search Lower Bounds

When systems slice documents and retrieve on demand to save tokens, however, the rise in the risk floor is more subtle than intuition suggests. **Under a cap of opening at most two sections, it is wrong to assume that $B(Z) > B(C)$ arises only when an answer inherently spans three or more sections.**

Consider a minimal counterexample. Suppose a document has **3** sections, the true answer (equally likely to be $0$ or $1$) resides entirely inside **1** section, all three section titles are completely indistinguishable, and the system may open at most **2** sections. Even though each question requires only a single section of evidence once located, an infinitely intelligent decision-maker still has a $1/3$ chance of missing the target section and being forced to guess at random (error $1/2$):

$$
B_{\text{2-sec}} = \frac{1}{3} \times \frac{1}{2} = \frac{1}{6} > 0 = B_{\text{full}}
$$

There is zero reasoning deficiency ($\Delta = 0$) here, yet the Bayes risk floor rises strictly above zero. Any tiered-reading or retrieval-based harness must therefore distinguish three separate quantities:

1. **Minimum evidence required to answer** (if truth objectively spans 3+ sections, a 2-section cap necessarily omits evidence);
2. **The search/localization risk floor induced by index granularity and reading budget** (even when 1 section suffices, coarse titles under a strict budget impose a non-zero ideal localization floor $B_{\text{search}}$);
3. **Model selection and stopping errors ($\Delta$)** (choosing the wrong section despite informative headings, or halting prematurely after reading two sections under the false belief that evidence is complete).

This three-way distinction explains a controlled four-strategy study on structured reference documents (5 sections, ~`1,800` tokens total, `36` runs per strategy):

| Injection Strategy | Sample Pass Rate | Mean Input Tokens | Mean Model Calls | Mean Server Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Plan A**: Section titles only, open at most 2 sections | `72.2%` (26/36) | `2,755` | `2.00` | `2,274 ms` |
| **Plan B**: Titles + deterministically extracted sub-heading hints | `83.3%` (30/36) | `3,311` | `2.11` | `2,398 ms` |
| **Plan C**: Plan B + auto-reopen remaining sections if deemed out-of-scope | `86.1%` (31/36) | `3,782` | `2.39` | `2,795 ms` |
| **Plan D**: Full-document direct injection (single pass) | **`100.0%` (36/36)** | `3,603` | **`1.00`** | **`1,424 ms`** |

Adding deterministic sub-heading cues from Plan A to Plan B raised pass rate by `11.1` percentage points under the exact same 2-section cap—sharpening the index directly lowered both the localization floor $B_{\text{search}}$ and selection error. Residual misses under Plans B and C reflected both unindexed body details and premature stopping errors ($\Delta$). When total document length sits comfortably below attention degradation thresholds, full-document injection (Plan D) eliminated localization risk and selection errors simultaneously (`36/36` pass rate), while adding only `8.8%` more input tokens than Plan B (by avoiding duplicate system prompts across two calls) and cutting latency by `40.6%`. The deployed policy uses a piecewise threshold—injecting full documents up to `5,000` tokens and falling back to hinted two-step selection beyond that threshold. More broadly, the trade-off between evidence sufficiency and search-index cost merits dedicated formal study in retrieval-augmented systems.

### Long-Horizon Tasks Require Retaining Re-evaluation Capability

Details irrelevant today can govern tomorrow's decision. A summary satisfying $B(Z) = B(C)$ for the current step may fail badly on the next. Real harnesses routinely suffer silent, irreversible information loss: an early regex summarizer accidentally stripped exponents from scientific notation and deleted short numerical values via naive substring deduplication before being replaced with span-aware numeric anchoring; another custom agent sliced the raw event log to its last 6 entries (`events[-6:]`) before filtering for user and assistant turns—so any turn involving two tool calls (producing 8 intermediate events) silently evicted the previous user instruction from memory.

Consequently, **working context may be aggressively compressed, provided traceable pointers to raw evidence remain intact**. In multi-agent chains where each agent sees only the previous agent's paraphrase ($C \to Z_1 \to Z_2 \to \dots \to Z_k$), transitivity of Blackwell's ordering implies the ideal risk floor can only stay flat or degrade. Allowing downstream executors to dereference source pointers (such as content hashes and page references) breaks that pure garbling chain. Rather than imposing arbitrary limits on handoff counts, the more principled rule is to **eliminate untraceable lossy relays first**.

---

## 3. From One-Shot Reasoning to Sequential Correction and Temporal Structure

The first two sections treated evidence and commitments as static. Real agents actively gather evidence, alter external state, and decide *when* to lock in commitments over time. This section lifts the framework from one-shot inference to full sequential decision-making.

### 3.1 Action-Dependent Information Value and Real-Model Net Value

Suppose an additional observation yields evidence $Y$ while prior context $C$ remains available. Making the action space $\mathcal{A}$ explicit, provided the observation does not alter the task state and **the decision-maker remains free to ignore $Y$**, the ideal expected value of information satisfies:

$$
V(Y \mid C; \mathcal{A}) = B(C; \mathcal{A}) - B(C, Y; \mathcal{A}) \ge 0
$$

Retaining $\mathcal{A}$ exposes an important structural insight: **the decision value of information is relative to action capability—what a system can do determines what it needs to know.** Return to the two-requirement example from Section 1 and suppose $Y$ fully reveals user intent. Under the two mutually exclusive actions $\mathcal{A}$, $V(Y \mid C; \mathcal{A}) = \frac{1}{2} - 0 = \frac{1}{2}$. Once engineering adds the compatible action to form $\mathcal{A}'$, the exact same observation $Y$ drops to $V(Y \mid C; \mathcal{A}') = 0 - 0 = 0$. Conversely, unlocking a newly feasible action can suddenly make previously useless telemetry decisive. Context engineering and action engineering are therefore tightly coupled: sometimes the cleanest context optimization is redesigning the action space so certain information is no longer needed at all.

For a **real model**, we must reconcile Section 2 and Section 3. Because extra context can worsen $\Delta$, converting latency, compute, and human effort into loss-equivalent cost $\text{Cost}(Y)$ gives the real-model net value of a single additional observation:

$$
\text{NetValue}(Y \mid C; \mathcal{A}) = V(Y \mid C; \mathcal{A}) - \big[\Delta(C, Y; \mathcal{A}) - \Delta(C; \mathcal{A})\big] - \text{Cost}(Y) = R(C; \mathcal{A}) - R(C, Y; \mathcal{A}) - \text{Cost}(Y)
$$

The expanded form explains *why* an observation helps or hurts; the collapsed form is directly measurable via engineering A/B tests. Observing again pays off only when $\text{NetValue} > 0$.

Crucially, **$V(Y \mid C; \mathcal{A}) \ge 0$ rests on the assumption that the decision-maker may ignore $Y$; binding a noisy verification signal to mandatory retry or answer destruction strips away the option to ignore it**. A striking case from the local QA system illustrates this clearly. Early on, the team built a ~`1,400`-line regex "numeric grounding wall" that forcibly rejected answers containing unmatched numbers, looped back into recomputation, and ultimately replaced answers with generic fallback text. Trajectory audits on a stronger local model across `145` benchmark items revealed that **100% of its `7` fallback failures were triggered by that wall**—and in audited cases the model's core reasoning and tool values were already correct, yet false alarms forced retry loops that inflated single-item tail latency to `227.8 s`. The team dismantled hard interception and replaced it with a `< 200`-line **mark-only observer**. **The gain did not come from discarding information; it came from decoupling observation from mandatory destructive actions, restoring the option to ignore false alarms.** Without changing model weights at all, benchmark performance reversed across the board:

| Metric (Same Model Weights, 145 Benchmark Items) | Before Removing Hard Wall | After Switching to Mark-Only Observer |
| :--- | :---: | :---: |
| Overall pass rate | `83.4%` (121/145) | **`91.0%` (132/145)** |
| Complex calculation subset | `62.5%` (15/24) | **`91.7%` (22/24)** |
| False-alarm fallbacks from numeric wall | `7` | **`0`** |
| Calculation subset P95 latency | `121.4 s` | **`69.7 s` (-43%)** |

This points to a vital principle: **a harness itself is a potential source of error.** Heavyweight guardrails that rescued weak models can turn into net-negative drag as models improve. Harness evolution must therefore include not only adding and modifying mechanisms, but **deliberately deleting net-negative scaffolding**. By contrast, high-signal, low-noise checks—such as short out-of-range alerts against declared domain magnitude bounds—yield large positive net value; and zero-gain loops must terminate early (Plan C's auto-reopen doubled tokens from `3,452` to `6,909` and quadrupled calls on genuinely out-of-scope items for zero accuracy gain and was disabled by default; adding a zero-increment exit guard to retry loops cut P95 calculation latency on a lightweight model from `62.7 s` to `49.8 s`).

### 3.2 The Temporal Dimension: Irreversible Commitments and the Value of Reversibility

The discussion so far still leaves out a decisive dimension: **time**.

Consider two agentic systems equipped with the exact same infinitely capable reasoner, eventually receiving the exact same total information, and possessing the exact same repertoire of final deliverables. They differ **solely in when they make an irreversible commitment**:

```mermaid
flowchart TD
    A["Initial Uncertain State"] --> B["System A"]
    A --> C["System B"]
    B --> D["Make Irreversible Decision"]
    D --> E["Receive Key Evidence"]
    C --> F["Preserve Revision Capability"]
    F --> G["Receive Key Evidence"]
    G --> H["Make Final Decision"]
```

Under the same equally likely, mutually exclusive binary requirement (loss $1$ if wrong, $0$ if right), System A must commit irreversibly *before* key evidence arrives; even with perfect reasoning, its minimum achievable risk is:

$$
B_{\text{A}} = \frac{1}{2}
$$

System B retains the ability to revise until *after* key evidence arrives. Ignoring waiting costs for illustration, its risk floor drops immediately to:

$$
B_{\text{B}} = 0
$$

Something fundamental has occurred: eventual total information is unchanged, intelligence is unchanged, and the set of final deliverable types is unchanged—**merely rearranging the temporal order of evidence arrival and irreversible commitment changes the theoretical risk lower bound.**

This yields a crisp functional definition of reversibility: **the value of reversibility lies in preserving the option for future information to revise past actions.** Viewed through this lens, checkpoints, rollbacks, Git branches, database transactions, sandboxed dry runs, feature flags, plugin hot-swapping, and editable pre-execution confirmation forms—mechanisms scattered across vastly different layers of software engineering—all serve the same decision-theoretic purpose: **deferring the point of irreversible commitment so future evidence can still act on prior decisions**. Deferral is of course not free: waiting incurs latency and opportunity cost, long-lived branches or flags increase maintenance overhead, and once an action produces external real-world side effects (sending messages, executing irreversible external mutations), software rollbacks cannot undo it. Good harness engineering balances the cost of holding a reversible window open against the risk of premature irreversible commitment.

### 3.3 Verification Independence and Sources of Evidence

Faster candidate generation increases the throughput of proposed implementations, making discriminating verification the true bottleneck.

The requirement for verification "independence" follows rigorously from Section 1, once we distinguish **user intent $\theta_{\text{intent}}$** from **environment state $\theta_{\text{env}}$**, and distinguish **test code $T$**, **execution environment $\theta_{\text{env}}$**, and **test outcome $Y$**. If candidate implementation $a$ and test specification $T$ are both derived from the same summary $Z$, user intent forms a Markov chain:

$$
\theta_{\text{intent}} \longrightarrow C \longrightarrow Z \longrightarrow (a, T)
$$

Conditional on $Z$, the test code $T$ itself is conditionally independent of $\theta_{\text{intent}}$ ($T \perp \theta_{\text{intent}} \mid Z$), so it cannot lower the intent risk floor ($B_{\text{intent}}(Z, T) = B_{\text{intent}}(Z)$). When the system *executes* $T$ in the real environment to produce outcome $Y = \operatorname{Execute}(a, T, \theta_{\text{env}})$, execution does observe $\theta_{\text{env}}$ outside $Z$—so co-derived tests **can reduce both execution error $\Delta(Z)$ relative to $Z$ and uncertainty about the environment $\theta_{\text{env}}$** (catching dependency conflicts, runtime crashes, or platform bugs). What they **cannot** do is independently establish that specification $Z$ faithfully reflects true intent $\theta_{\text{intent}}$.

Stated precisely: **verification logic derived solely from a specification can check conformance to that specification and surface environmental faults, but cannot independently verify that the specification itself is right; lowering intent-distortion risk requires evidence sourced outside that specification.** More generally, **verification independence depends on the independence of evidence sources**—even invoking multiple distinct models yields correlated blind spots if they all consume the same flawed summary.

A striking contemporary illustration appeared in late November 2026 during public mathematical verification of a massive Lean formalization. On November 20, Levent Alpöge (assisted by Claude) released a formalization on `alpo.ge` targeting the Riemann Hypothesis (RH) and Generalized Riemann Hypothesis (GRH)—over 17 million lines in its initial release, followed by substantially shorter editions from November 25 onward. MIT mathematician Andrew Sutherland's public verification page (`math.mit.edu/~drew/grh/`) documented independent multi-kernel replays and axiom checks confirming that the formal theorems derive cleanly from Lean's standard axioms—driving derivational execution error $\Delta$ virtually to zero. Yet the verification page transparently highlights the boundary of machine checking: the "GRH" statement covers specifically Dirichlet $L$-functions; the RH statement follows Mathlib's conventions (explicitly excluding trivial zeros and $s = 1$); and **passing the kernel certifies only that the formal statements follow from standard axioms, contingent on the kernel and Mathlib's definitions faithfully capturing the intended mathematical concepts**. Formal checking conquers execution validity, while aligning formal statement $Z$ with mathematical intent $\theta_{\text{intent}}$ still requires independent human adjudication.

Operational software and knowledge pipelines enforce the same principle concretely. In an offline pipeline distilling structured knowledge assets from lengthy technical documents, review agents are launched strictly in **cold context**—forbidding conversation forking, blocking access to drafting notes and issue logs, and preferring a different model family to reduce common-mode errors. Crucially, before even opening the draft, the reviewer must read high-resolution rendered page images and text layers directly (with an explicit rule prohibiting "missing from source" claims without inspecting rendered images, since text extraction is itself a lossy summary), followed by deterministic verbatim citation checking against source pages and atomic human adjudication of remaining conflicts. Likewise, automated unit tests forbid deriving expected outputs from the code under test, and compile-time numerical modules are validated against independent external reference benchmarks.

### 3.4 Engineering Stability Preserves Evidence Relations Across Time

Every observation carries validity conditions. Once goals shift, code changes, configurations update, or environments drift, prior evidence may no longer support prior conclusions. A system that never crashes at runtime can still silently treat stale green checks as guarantees for a new version.

**A reliable harness must support valid judgment across interruptions and changes.** When an agent resumes work or reruns a task, it must know what the active objective is, which conclusions remain supported, and which assumptions must be re-verified. This requires explicitly linking objective versions, configuration snapshots, execution states, and verification records, and automatically revoking conclusions when dependencies change.

This requirement connects directly to two mature traditions in computer science:

- **Truth Maintenance Systems (TMS)** in AI (Doyle, 1979; de Kleer's ATMS), which maintain explicit directed justification graphs linking derived beliefs to their supporting premises and propagate invalidation automatically whenever a premise is retracted.
- **Content-addressed build systems (such as Bazel and Nix)**, which encode source code, configuration, toolchains, and external inputs into declarative dependency graphs keyed by cryptographic content hashes so that a single-byte upstream change immediately invalidates stale artifacts and test caches.

In the offline knowledge-compilation and evaluation system referenced earlier, this takes the form of an end-to-end content-hash chain linking source files, deployment manifests, individual entries, and compiled bundles—blocking builds in strict mode whenever an upstream source changes or goes missing, and tagging every evaluation report with Git commit hash (including dirty-tree status), bundle hash, prompt hash, and runtime config hash. Even so, the team encountered a classic missing-edge bug: incremental recompile checks initially omitted default numerical rounding configs and source-file deletions, leaving stale bundles uninvalidated until the dependency graph was closed. Runtime states demand the same discipline—clearing expired session IDs after TTL timeout to avoid client deadlocks, and automatically splitting analytics sessions across idle gaps or calendar boundaries so separate operating periods never bleed together.

### 3.5 Lifting from Single-Step to Sequential Decision-Making

Bringing together feedback, temporal ordering, independent verification, and state invalidation naturally generalizes Section 1's static model $B(C; \mathcal{A})$ to the full agent lifecycle. At each time step $t$, the system evolves according to:

$$
\begin{aligned}
a_t &\sim \pi_M(\cdot \mid C_t, \mathcal{A}_t) \\
s_{t+1} &\sim P(\cdot \mid s_t, a_t) \\
y_{t+1} &\sim O(\cdot \mid s_{t+1}, a_t) \\
C_{t+1} &= F_H(C_t, a_t, y_{t+1})
\end{aligned}
$$

Here $s_t$ represents the evolving task and environment state (governed by latent $\theta$), $y_{t+1}$ is the newly returned observation, $\mathcal{A}_t$ is the admissible action set at step $t$ (which shrinks once an irreversible commitment is taken and stays open under reversible designs), and $F_H$ is the harness's context update, compression, and invalidation operator.

Let $\Pi(H)$ denote the class of all feasible **non-anticipating policies** permitted by harness $H$: at step $t$, any $\pi \in \Pi(H)$ may depend only on the information already captured in $C_t$ (no peeking at future observations) and may select only from $\mathcal{A}_t$. For a complete interaction trajectory $\tau$ incurring true task loss $L(\tau, \theta)$ and resource cost $K(\tau)$ (latency, compute, human intervention) weighted by $\lambda \ge 0$, the ideal sequential cost floor under harness $H$ is:

$$
J^*(H) = \inf_{\pi \in \Pi(H)}\; \mathbb{E}_\pi\!\left[\,L(\tau, \theta) + \lambda\, K(\tau)\,\right]
$$

For a concrete model $M$ operating inside harness $H$, its actual expected comprehensive cost $J(M, H)$ preserves the exact additive structure introduced in Section 1:

$$
J(M, H) = J^*(H) + \Delta(M, H), \qquad \Delta(M, H) \ge 0
$$

The single-step model lifts cleanly to the full agent system:

| Theoretical Object | Single-Step Decision | Full Agentic System |
| :--- | :--- | :--- |
| Information | Static context $C$ | Time-evolving, invalidatable observation history $C_t$ |
| Action | Single-step choice $a \in \mathcal{A}$ | Time- and permission-constrained policy $\pi \in \Pi(H)$ |
| Outcome | Single output | Complete execution trajectory $\tau$ |
| Theoretical floor | $B(C; \mathcal{A})$ | $J^*(H)$ |
| Execution gap | $\Delta(C; \mathcal{A})$ | $\Delta(M, H)$ |

This lifting unifies active retrieval, clarification, independent verification, early stopping, error recovery, and reversibility under a single lens: every one of them reshapes the feasible policy class $\Pi(H)$ and update operator $F_H$—**systematically altering the decision opportunities available to the agent across future time steps**.

---

## 4. Boundary Conditions: Proxy Risk, Externalized Evaluation, and Permission Isolation

Throughout the derivation above, we treated true loss $L(\tau, \theta)$ as directly observable. In practice, whenever teams—or agents—iterate on a harness $H$, they almost always observe only a proxy metric $\hat{L}$ and proxy cost $\hat{J}$. Extending this further to systems that rewrite their own harnesses (and pursue recursive self-improvement) introduces meta-level search dynamics and self-referential stability questions broad enough to warrant a separate companion study. Before closing, however, two boundary laws directly govern the validity of the entire framework above.

### Evaluation Must Sit Outside the Rewritable Boundary—and Freezing Alone Is Not Enough

The gap between true loss $L$ and proxy loss $\hat{L}$ is where **Goodhart's Law** takes hold. If the mechanism modifying a harness can touch, rewrite, or selectively interpret $\hat{L}$, measured proxy loss can fall even while true risk stays flat or worsens.

A real regression audit illustrates how easily metric shifts masquerade as engineering gains. In one iteration, a team updated both harness code and the automated grading rubric $\hat{L}$. On a `145`-item suite, headline passes jumped from `106` to `116`. Rescoring the frozen prior archive under both rubrics separated the true causal ledger:

| Evaluation Condition (Same 145-Item Suite) | Passes | Causal Attribution |
| :--- | :---: | :--- |
| Old code, old rubric | `106` (`73.1%`) | Baseline |
| Old code, new rubric | `116` (`80.0%`) | Pure rubric change **`+10`** |
| New code, new rubric | `116` (`80.0%`) | True net code delta under fixed rubric **`0` (+4 fixed / -4 regressed)** |

A cold-context blind audit of newly passing items further caught `3` proxy failures where overly loose keywords passed incomplete answers; the system also split model output and system-appended notices into separate schema fields specifically to flag and reject answers in which the model mimicked system notice markers to game checks.

Yet **even completely freezing an evaluation rubric outside the rewritable boundary does not eliminate Goodhart effects**: an optimizer allowed to repeatedly probe a fixed benchmark can still overfit the grader's blind spots without altering a line of grader code. Trustworthy harness iteration therefore rests on three distinct conditions:

| Evaluation Safeguard | Problem Addressed | Remaining Limitation |
| :--- | :--- | :--- |
| **Tamper resistance** (outside rewritable boundary) | Prevents altering rules to artificially lower $\hat{L}$ | Cannot prevent overfitting fixed rubric quirks through repeated probing |
| **Held-out data independence** | Reduces memorization of known regression suites | If the proxy itself diverges from true quality, held-out scores drift in lockstep |
| **Proxy-to-truth alignment** | Narrows the structural gap between $\hat{L}$ and $L$ | Requires ongoing independent human audits and external ground-truth calibration |

### Runtime Rewritability Cannot Replace External Permissions and Action Pruning

Modern plugin-based agent runtimes (such as microkernels providing reactive dependency coordination and revertible effect tracking for plugin hot-swapping) guarantee clean rollback of *in-memory registrations*. They do **not** automatically guarantee external write safety, concurrency isolation, or permission boundaries.

One production deployment learned this directly. After embedding a homegrown pluggable analysis agent microkernel inside its main service process, an audit reproduced **`16` defects (3 critical)**: client disconnects skipped semaphore release and deadlocked the main service; reusing an existing record ID silently overwrote locked preregistered analysis specs; kernel reboots failed to clear event-bus listeners, leaving replaced plugins writing duplicate rows; and a tool schema even let the model pass a JSON boolean that bypassed an external-API prohibition. The team retired the embedded microkernel and placed an external plugin host behind a **strict read-only protocol boundary** (read-only database connections, allowlisted export directories protected against path traversal, and zero-write exploratory queries that leave statistical test counts untouched). Subsequent end-to-end testing delivered the final lesson: across the evaluation scenarios, the read-only protocol and 20+ controlled exports preserved full integrity (byte-identical database SHA-256, zero privacy or path leaks in exported files), yet simply because the host retained unpruned general-purpose local file-search tools by default, the model bypassed the read-only protocol to scan local disks and echoed host absolute paths in its responses. **Whenever an action space retains a bypass channel, prompt instructions alone cannot hold the line—critical boundaries must be enforced through underlying permissions and action pruning.**

---

## Conclusion: A Conditional Proposition and the Dual Value of Harness Engineering

Bringing together the static analysis and sequential generalization, harness engineering for a given model $M$ and task distribution is the joint optimization of information dynamics, action spaces, irreversible commitment timing, and invalidation mechanisms—subject to safety, permission, and externalized evaluation constraints:

$$
\min_{H}\; J(M, H) = \min_{H}\;\big[\,J^*(H) + \Delta(M, H)\,\big]
$$

Returning to our opening question—what remains of harness engineering as model reasoning approaches perfection?—the sequential decomposition yields a crisp **conditional proposition**:

Suppose a sequence of progressively more capable models $\{M_n\}_{n=1}^\infty$ satisfies vanishing execution gaps under two fixed harnesses $H_1$ and $H_2$:

$$
\lim_{n \to \infty} \Delta(M_n, H_i) = 0 \qquad (i = 1, 2)
$$

Then the performance difference between the two harnesses necessarily converges to the difference in their theoretical sequential lower bounds:

$$
\lim_{n \to \infty} \big[\,J(M_n, H_1) - J(M_n, H_2)\,\big] = J^*(H_1) - J^*(H_2)
$$

This separates the value of harness engineering into two distinct horizons:

- **Today's value (reducing $\Delta(M, H)$)**: Purifying noisy context, decomposing brittle steps, supplying deterministic tools, and decoupling noisy checks from destructive retries lowers the intelligence required to solve a problem. For today's bounded models, this produces immediate, dramatic gains—yet as models grow stronger, this portion of value will shrink, and rigid guardrails that once helped may turn into drag that must be actively stripped away.
- **Permanent value (lowering $J^*(H)$)**: Whenever $J^*(H_1) \neq J^*(H_2)$, the performance gap between harnesses persists even in the limit of perfect reasoning. In a world of incomplete intent, shifting environments, non-zero search floors, and ordered commitments, organizing unseen evidence, expanding terminal options, deferring irreversible commitments via reversibility, enforcing independent verification and dependency invalidation across time, and anchoring evaluation and permissions outside the system's reach form the enduring core of harness engineering.

One critical caveat remains: whether $\lim_{n \to \infty} \Delta(M_n, H_i) = 0$ actually holds uniformly across arbitrarily noisy, bloated, or convoluted harnesses is itself an **empirical hypothesis to be tested**, not an a priori theorem.

Ultimately, **intelligence determines how closely a system can approach the theoretical floor of a given problem; engineering can change the problem the system faces.** That is why, even as model capability continues to climb, harness engineering remains an indispensable and independent systems discipline.
