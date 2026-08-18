# Interview Q&A: Robot Visual Representation Probing

## 30-second project introduction

“I built a controlled robot representation probe comparing frozen ImageNet ResNet18 and DINOv2 ViT-S/14. Both received the same ALOHA top-camera image, robot proprioception, episode split, and lightweight MLP action head. Instead of only reporting one final score, I added image/state ablations and matched-episode data-efficiency repeats. DINO’s fused features were better on this small task, especially with less data, but the state-only control was strong and image-only was weak. So my conclusion is deliberately narrow: the foundation feature improved accessibility of action-relevant information in this setup; it does not replace state or prove closed-loop control quality.”

## Q1. Why use an action-regression probe instead of training a full policy?

It makes the question tractable and controlled. A full policy changes temporal architecture, action chunking, optimization, and rollout distribution all at once. A frozen-feature probe asks whether information useful for the current action is accessible under a shared head. It is an open-loop diagnostic, complementary to—not a substitute for—closed-loop success rate.

## Q2. Why was the split by episode rather than random frames?

Robot trajectories are temporally autocorrelated. Randomly splitting frames can place near-identical adjacent observations in train and validation, creating optimistic estimates. Episode-level split prevents that direct trajectory leakage. It is still not full out-of-distribution generalization, but it is the right minimum hygiene for this setting.

## Q3. Why did state-only beat image + state in some cases?

The target is instantaneous action in a simulated demonstration dataset. State can be tightly coupled to the action, while a frozen image descriptor may add noise or make optimization harder. That result is useful: it stops us from making an “images always help” story. In a task with contact uncertainty, occlusion, object pose, or hidden state, the balance could differ and should be tested rather than assumed.

## Q4. What does the DINO result actually mean?

For matched episodes and a fixed head, DINO features produced lower held-out MAE when fused with state and at each measured data fraction. The evidence is consistent with more sample-efficient transferable features on this benchmark slice. It does not prove DINO understands actions, causality, dynamics, or all robot tasks.

## Q5. Why repeat low-data subsets, and what is the standard deviation over?

Low-data outcomes can depend strongly on which demonstrations are chosen. I sampled complete episode subsets repeatedly, then gave each exact subset to both encoders. The reported standard deviation is subset-selection variability within this dataset; it is not a confidence interval over robot deployments or a substitute for independent data collections.

## Q6. Why is the first data fraction 12.5%, not 10%?

With 16 available training episodes, two complete episodes are 12.5%. I preserved whole trajectories and stated the deviation instead of choosing random frames just to produce a round percentage. That keeps the protocol aligned with the episode-split principle.

## Q7. How did you prevent a misleading backbone comparison?

I froze both encoders, shared probe architecture/optimizer/update count, fixed validation episodes, normalized states from training data only, and matched the selected training episodes per seed. I also reported image-only, state-only, and per-action-dimension controls rather than a single aggregate figure.

## Q8. Why not claim the brightness result shows ResNet is more robust?

That would be too broad. I tested one fixed brightness scale on a clean-trained probe, and both degraded. DINO’s degradation was larger in that one condition, but a robustness claim needs a predeclared suite of shifts, severities, tasks, and ideally closed-loop tests.

## Q9. What would you improve if given another week?

First, rerun with explicit DINO state-dict conversion coverage and environment lockfiles. Then replicate on another task/embodiment, benchmark latency/VRAM with a defined microbenchmark, and use a parameter-matched temporal head. I would preserve the open-loop probe while adding a small closed-loop evaluation if the simulator permits it.

## Q10. How did you protect other infrastructure while using a shared GPU machine?

The π0.5 checkpoint transfer had higher priority. Before batches I checked GPU, disk, and downloader state. I kept all visual-probing output in a separate directory, did not alter OpenPI code/env/cache/checkpoint, and stopped launching new extensions when the download resumed. That is the operational discipline expected on shared research infrastructure.

## Q11. What is your strongest portfolio claim?

“Designed and executed a storage-constrained, episode-controlled robot representation study; measured ablations and matched-subset data efficiency; documented uncertainty and limitations rather than turning a small open-loop result into an unsupported policy claim.”

## Q12. What question would you ask an interviewer about their team?

"When you evaluate a new visual representation for manipulation, how do you separate feature quality from policy architecture and data-collection effects, and which offline metrics have proven predictive of closed-loop success in your stack?"
