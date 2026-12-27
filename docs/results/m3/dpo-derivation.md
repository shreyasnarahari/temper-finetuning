# From a KL-constrained reward to the DPO loss

**The objective.** For a prompt $x$, let $\pi_{ref}(y|x)$ be the frozen starting model and $r(x,y)$ a
reward that we never observe. We want a policy that earns reward without drifting far:

$$\max_\pi \; \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta\, \mathrm{KL}(\pi(\cdot|x)\,\|\,\pi_{ref}(\cdot|x))$$

A large $\beta$ keeps the policy close to the reference. A small one lets the reward dominate.

**The best policy.** Add a Lagrange multiplier $\lambda$ for $\sum_y \pi(y|x) = 1$ and set the derivative
with respect to $\pi(y|x)$ to zero:

$$r(x,y) - \beta\left(\log\frac{\pi(y|x)}{\pi_{ref}(y|x)} + 1\right) - \lambda = 0
\;\;\Rightarrow\;\;
\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{ref}(y|x)\,e^{r(x,y)/\beta}$$

The objective is concave in $\pi$, so this is the maximum. $Z(x) = \sum_y \pi_{ref}(y|x)e^{r(x,y)/\beta}$
collects everything that does not depend on $y$. It sums over all possible replies, so it cannot be computed.

**Reward as a log ratio.** Solve the same equation for the reward:

$$r(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta\log Z(x)$$

**The normalizer cancels.** Preferences only depend on the difference between two replies to the *same*
prompt. Let $\Delta(y) = \log\pi(y|x) - \log\pi_{ref}(y|x)$. Then for a chosen $y_c$ and a rejected $y_r$:

$$r(x,y_c) - r(x,y_r) = \beta\,(\Delta(y_c) - \Delta(y_r))$$

$\beta\log Z(x)$ appears in both terms and disappears. That is why a pair must share its prompt exactly,
and why no reward model is needed.

**The likelihood of a preference.** The Bradley-Terry model says that $y_c$ is preferred with
probability $\sigma(r(x,y_c) - r(x,y_r))$. Replace $\pi^*$ by the model $\pi_\theta$ being trained and
maximize that likelihood over the pairs:

$$\mathcal{L}(\theta) = -\,\mathbb{E}\left[\log\sigma\big(\beta(\Delta_\theta(y_c) - \Delta_\theta(y_r))\big)\right]$$

**What receives a gradient.** Write $m$ for the margin inside $\sigma$. Then

$$\nabla_\theta\mathcal{L} = -\,\mathbb{E}\big[\sigma(-m)\,\beta\,(\nabla_\theta\log\pi_\theta(y_c|x) - \nabla_\theta\log\pi_\theta(y_r|x))\big]$$

- Only $\log\pi_\theta$ depends on $\theta$, so only the policy's trainable tensors move. With LoRA these
  are A and B. The base weights and the whole reference branch are constants, which is why the
  reference can be the same model with its adapter switched off, computed without gradients.
- $\sigma(-m)$ is a weight between 0 and 1. Pairs that are already well separated barely contribute.
- The loss sees only the *difference*. It also falls when both log-probabilities drop and the rejected
  one drops faster, so `logps/chosen` has to be watched in M5.

**Sequence log-probabilities.** $\log\pi(y|x)$ is the sum over the tokens that the assistant wrote. Tool
results inside a reply come from the environment. They are part of the condition, not of the choice, and
are masked. TRL's own collator does not mask them, so M5 has to supply the mask.

**Checked numbers.** Equal policy and reference give $m = 0$ and a loss of $\ln 2$. With $\Delta(y_c)=2$,
$\Delta(y_r)=-1$ and $\beta=0.1$, $m = 0.3$ and the loss is $0.554355$. See
`tests/train/scratch/test_dpo_loss.py`.
