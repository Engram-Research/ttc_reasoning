# EXPERIMENT: Test time compute / reasoning

Some thoughts on experiment design

## take 1
Your premise touches on one of the most critical debates in current AI research: whether "reasoning" via test-time compute (TTC) provides genuine computational capability or is merely an expensive heuristic for activation steering over memorised, interpolative primitives.

To test this, we must reconcile your view with a key theoretical counterweight from circuit complexity theory: a fixed-depth Transformer forward pass has bounded expressivity ($O(1)$ sequential operations per output token). If a task requires $N$ sequential algorithmic steps that exceed the network's layer depth, a single forward pass cannot compute it, regardless of how optimal the activation state or weight matrix adjustment ($\Delta W$) is. Test-time tokens allow the network to act as an unrolled recurrence engine, functionally expanding its computational circuit depth.

To empirically prove or disprove whether reasoning is doing genuine dynamic computation (extrapolation) versus expensive activation steering, we can design a controlled experiment using Synthetic Counterfactual State Machines.

Experimental Protocol: Synthetic Counterfactual State Machines
1. Domain Design (Eliminating Interpolation & Memorisation)
To ensure the LLM cannot rely on pre-trained distribution heuristics, construct an environment with guaranteed zero-data contamination:

* Task Structure: A novel grid-world or graph-traversal problem defined by synthetic rules generated at runtime (e.g., custom state-transition matrices, inverted logic operators, or synthetic cellular automata).
* Counterfactual Constraints: The rules must explicitly contradict common internet text (e.g., "In this logic system, $A \land B = \text{False}$ if both are True, but True if both are False").
* Scalable Difficulty ($k$): The minimum path or rule-application depth $k$ required to reach the solution can be scaled from $k=2$ to $k=50$ steps.
2. Experimental Arms (Comparing Methods)
For a given base model, compare three distinct conditions across increasing problem depths ($k$):

* Arm 1: Direct Forward Pass (Baseline System 1)
    * The model is prompted to output only the final state or answer in a single forward pass without thinking tokens.
* Arm 2: Optimised Activation / Weight Shift (Your Hypothesis)
    * Instead of spending tokens on reasoning, apply parameter-efficient fine-tuning (e.g., LoRA), soft-prompt tuning, or activation steering vectors to find the optimal weight delta ($\Delta W$) that maximises direct-answer accuracy on a validation set of these synthetic rules. The output is still forced to be immediate ($O(1)$ tokens).
* Arm 3: Test-Time Compute / Chain-of-Thought (System 2)
    * The base model (without weight modifications) is allowed to generate $N$ intermediate tokens using test-time search (e.g., Monte Carlo Tree Search, self-correction loops, or long chain-of-thought tokens) before yielding the answer.
Expected Curves & Falsification Criteria
By plotting accuracy against the algorithmic depth ($k$) of the task, the results will definitively resolve the question:

Accuracy
  100% |----------- Arm 3 (Test-Time Compute)
       |          \
       |           \   Arm 2 (Optimised Weights / Steering)
       |            \_________
       |                      \  Arm 1 (Direct Baseline)
    0% +-----------------------------------> Algorithmic Depth (k)
Falsification of your hypothesis (Reasoning is real):
* Outcome: As $k$ increases, Arm 2's accuracy drops to near zero once $k$ exceeds the model's physical layer depth, while Arm 3 maintains high accuracy scaling linearly with available test-time tokens.
* Conclusion: Test-time tokens serve as an external working memory (scratchpad) that increases the model's dynamic circuit depth. Weight activations alone cannot compress an arbitrary $k$-step sequential execution into a fixed layer depth.
Verification of your hypothesis (Reasoning is a gimmick):
* Outcome: Arm 2 achieves comparable accuracy to Arm 3 across all depths $k$, or Arm 3 fails on novel counterfactual rules at the exact same threshold as Arm 2.
* Conclusion: Test-time tokens do not enable dynamic algorithmic execution. "Reasoning" is simply an inefficient, token-expensive method of wandering through activation space until standard interpolative circuits trigger.
Would you like to refine the specific synthetic domain for this setup—such as using counterfactual chess/puzzles or custom cellular automata—to make it easy to run on standard open-weights models?



## Take 2
I'll check what's already been published on this so the design builds on existing results rather than repeating them.Making this falsifiable is the right move, but two steps in your argument need tightening first, or no result could count against it. Existing research also already splits your claim in two. One half has decent support. The other half is contradicted by both theory and data. The design below is meant to make that split visible.
Two things to tighten first
"No extrapolation" doesn't imply "no need for test-time compute." A forward pass has a fixed number of layers. Each generated token is fed back in at the bottom, so T reasoning tokens buy roughly T × depth of sequential computation, plus a scratchpad.
Some problems need that extra depth no matter what the weights are. Composing a long sequence of elements of a non-solvable group like A5 is NC¹-complete. Fixed-depth (log-precision) transformers sit in TC⁰. So unless TC⁰ = NC¹ (conjectured false), no weight setting solves it at arbitrary length in one pass (Merrill & Sabharwal; Li, Liu, Zhou & Ma 2024; Feng et al. 2023). Yet every individual step of that problem is pure interpolation.
Put another way: CoT is a for-loop, and your proposal is to unroll the loop into the weights. Unrolling works, but only up to the number of iterations you unrolled.
"There exist weights that give the right answer for this problem" is always true, so it can't be tested. Fine-tune on the answer and you have them. There are two testable versions:
* (a) One weight change, fixed in advance, that matches CoT on held-out problems of a class.
* (b) A weight change computed per problem from the problem alone.
But (b) is test-time compute by another name; test-time training on ARC does exactly this. A hypernetwork that outputs weight changes is just a bigger fixed-depth network with the same ceiling. So the real comparison is test-time compute in token space vs. in weight space vs. none at all.
That leaves three separate claims, and your position answers "no" to all of them:
* Compute: do the tokens do work a single pass can't?
* Novelty: does reasoning reach beyond the training distribution?
* RL: does reasoning training create capabilities, or only select existing ones?
These can come apart. A model can need CoT to track 50 swaps and still fail at 200 if it never trained past 50.
Experiment 1: can weights replace the loop?
Train small transformers from scratch, so you know exactly what's in the training data.
Tasks
* A5 word problem: k group elements in, their product out (60 possible answers).
* Z60 word problem: identical format, same 60 answers, same lengths. The difference is that the group is abelian, so a constant-depth shortcut exists.
    * This is the key control, and the same pairing Merrill et al. used in The Illusion of State. The model knows both multiplication tables equally well; only the amount of sequential composition differs.
    * It's also a good general proxy. Finite-automaton simulation and boolean expression evaluation, among other tasks, reduce to permutation composition, and transformers trained on it learn an associative-scan-style mechanism whose reach grows exponentially with layer depth.
* k-hop over stored facts: a synthetic world where each fact is learned from its own document, then questions chain k relations together.
    * Every fact is in the weights; only the composition is missing. That makes it the purest test of "all the right neurons are in there."
    * Prior result: models failed entirely at latent two-hop reasoning over synthetic facts learned via fine-tuning, though they could do it when the two facts had been seen together.
Arms (tune each one separately, with equal training budgets)
1. Direct answer, trained on (question, answer) pairs from the task distribution. This is "finding the right weight matrices": gradient descent searching for exactly that weight change, with unlimited supervised data. It's the strongest version of your proposal.
2. Direct answer plus stepwise internalization of the CoT. Deng et al. 2024 got GPT-2 Small to do 9×9 multiplication with no visible steps. Multiplication is in TC⁰, so that fits the theory.
3. Filler tokens: as many extra positions as CoT would use, but with no content. This separates "more forward passes" from "feeding results back." Pfau et al. showed filler can help on parallelizable problems but adds no serial depth, and a 2026 study of frontier models found its effect negligible for most model–benchmark pairs.
4. CoT, writing out the running state with one token per step.
5. (Optional) Latent recurrence (Coconut, recurrent-depth models): loop the hidden state without emitting words. If this matches CoT, the words were wasted but the computation wasn't.
Sweeps
* k from 4 to about 1,000.
* Depth from 1 to 12 layers.
* Width varied at matched parameter count.
* At least 3 seeds.
* Then replicate on an open model with a thinking toggle, using freshly generated instances: think vs. no-think vs. no-think plus a LoRA trained for direct answers (the best weight change you can actually find).
Measurements
* Accuracy vs. k, and k* (the largest k with at least 90% accuracy) for each arm and architecture.
* FLOPs per correct answer.
* A mid-CoT corruption test (as in Lanham et al. 2023).
* A linear probe for the final answer at the last question token, before any reasoning happens.
Measurement	If reasoning = activating the right weights	If reasoning = extra serial computation
Best direct-answer model vs. CoT as k grows	Gap stays near zero	Gap opens past k*; direct falls to chance on A5
A5 vs. Z60	Same behaviour	CoT essential for A5, nearly irrelevant for Z60
More layers vs. more width, equal params	Interchangeable	Only depth moves k* on A5, roughly exponentially
Corrupt the running state mid-CoT	Answer stays right or degrades randomly	Answer equals the correct result from the corrupted state
Probe for the answer before any CoT	Decodable	Not decodable once k > k*
CoT accuracy vs. single-step accuracy p	No particular relation	Tracks pᵏ
How to read the outcome:
* If direct-answer models match CoT on A5 far beyond what their depth allows, across widths, the computation view is in real trouble.
* If direct answering fails where theory says it should, and only depth moves the frontier, the activation view is falsified for this class of problem. It will probably still hold for Z60 and short chains, which is exactly where reasoning is wasted money.
The last table row also explains "larger models benefit disproportionately" without any activation story. A model with 99% per-step reliability finishes a 100-step chain about 37% of the time; at 99.9% it finishes about 90% of the time. Small per-step gains from scale compound over long chains.
One fairness caveat. For A5, depth only has to grow with log k, so a deep enough single pass goes a long way. Your hypothesis partly survives there, at the cost of sizing the model's depth for the worst case. To show the other regime, add Boolean circuit evaluation, which is P-complete. There, the required depth can't stay polylogarithmic (unless P = NC), so unrolling costs as much as CoT.
Experiment 2: does reasoning extrapolate?
Use the same synthetic worlds, but define novelty levels before running anything:
* N1: a new instance of a seen template. Every benchmark does this; it's uninteresting.
* N2: longer or deeper than anything in training (train on k ≤ 8, test on 12–32).
* N3: a new combination of seen parts. Every fact and relation appears in training, but certain relation pairs never co-occur in training chains.
* N4: a strategy never demonstrated, such as items that need backtracking when every training trace only chains forward.
Compare out-of-distribution to in-distribution accuracy for CoT vs. direct answering, against chance. Your view predicts that CoT's advantage shrinks to zero going from N1 to N4. Pre-register the CoT format, because length generalisation is very sensitive to positional encoding and you don't want to end up measuring that instead.
Decide in advance whether your bar is N3 or N4, because the strongest real-world case sits at N3:
* In May 2026 an OpenAI general-purpose reasoning model disproved Erdős's unit distance conjecture with an infinite family of configurations beating the expected bound by a polynomial factor.
* Mathematicians found the counterexample inside a long transcript of the model's reasoning.
* The human-verified write-up by Alon, Bloom, Gowers, Litt and Sawin credits its crucial ideas to Ellenberg–Venkatesh, Golod–Shafarevich and Hajir–Maire–Ramakrishna.
That's a new result assembled from known pieces. It can't settle your question, since there's no no-CoT control and the training data and compute are unknown. But it shows that "only interpolation" and "novel results" aren't opposites.
Experiment 3: does RL training add capability?
This is where your view has the most support.
Protocol:
1. Pretrain in the controlled world with known coverage.
2. Run RL on problems at different distances from the base model's competence.
3. Measure pass@k up to about 4,096 on held-out problems.
4. Count the problems the RL model solves that the base model never does.
Evidence in your favor:
* Yue et al. found RL-trained models win at small k but base models overtake them at large k, with the RL models' reasoning paths already inside the base model's sampling distribution.
* The closest published version of your idea found that steering base models at the right moments recovered roughly 76% of the gap to RL-trained thinking models but only 11% of the gap to SFT-distilled ones.
* That supports you on training. But note that what the steering elicits is a thinking-model-style reasoning chain. It replaces the training, not the tokens.
Evidence against you:
* RL taught models unseen compositions of functions they already knew, generalizing to deeper compositions, while next-token training on the same data did not.
* Real pass@128 gains appeared only when pretraining left headroom and the RL data sat at the model's edge of competence.
So make edge of competence your main sweep variable. Also use a large answer space here: with only 60 possible answers, pass@1024 is won by guessing.
Traps
* Unknown training data: frontier models can't answer "is it novel?" because you don't know what they were trained on. Keep the decisive tests synthetic and use real models only for replication.
* Fake collapse: output-length caps and unsolvable instances can masquerade as reasoning collapse. That was the core dispute over Apple's Illusion of Thinking paper.
* Weak baselines: a poorly trained no-CoT baseline makes CoT look magical. Give it curriculum training, internalisation, and its own hyperparameter search.
What I'd bet you find
You're largely right about training. RL mostly selects and times what the base model already has, and a lot of everyday reasoning spend goes to problems a single pass could handle.
You're wrong about the tokens. The A5/Z60 split should be stark, and frontier data already points that way:
* Opus 4.5's no-CoT 50% time horizon on math was 3.5 minutes, while the best models with CoT are estimated at several hours.
* No-CoT horizons are doubling about half as fast as CoT ones.
* Every model tested was at or near chance on 4-hop questions without CoT.
If you want to start with Experiment 1, I can write the harness as runnable PyTorch: A5/Z60 generators, the five arms, depth/width sweeps, probes and corruption tests.
Sources:
* Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? (Yue et al.)
* Base Models Know How to Reason, Thinking Models Learn When (Venhoff et al.)
* From f(x) and g(x) to f(g(x)): LLMs Learn New Skills in RL (Yuan et al.)
* On the Interplay of Pre-Training, Mid-Training, and RL (Zhang et al.)
* Lessons from Studying Two-Hop Latent Reasoning (Balesni et al.)
* (How) Do Language Models Track State? (Li, Guo & Andreas)
* Measuring no-CoT math time horizon (Greenblatt)
* Recent LLMs can do 2-hop and 3-hop latent reasoning (Greenblatt)
* Think Fast: Estimating No-CoT Time Horizons
* OpenAI: model disproves discrete geometry conjecture
* Verification abundance, adjudication scarcity
* Checking the math behind OpenAI and Anthropic's latest headlines (Marcus)
