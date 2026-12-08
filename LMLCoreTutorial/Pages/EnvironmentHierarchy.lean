/-
Copyright (c) 2025 Rémy Degenne. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Rémy Degenne, Paulo Rauber
-/
module

public import VersoManual
public import LeanMachineLearning
-- `import all` is needed to load the docstrings for the `{docstring}` blocks below.
import all LeanMachineLearning.SequentialLearning.BayesStationaryEnv
import all LeanMachineLearning.SequentialLearning.StationaryEnv

set_option linter.style.header false
set_option linter.style.setOption false
set_option linter.hashCommand false
set_option linter.style.longLine false
set_option pp.rawOnError true
set_option verso.code.warnLineLength 100

set_option verso.docstring.allowMissing true

@[expose] public section

open Verso.Genre Manual Verso.Genre.Manual.InlineLean Verso.Code.External
  Learning

#doc (Manual) "Environment Hierarchy" =>
%%%
htmlSplit := .never
%%%

```lean -show
open MeasureTheory ProbabilityTheory

variable {𝓞 𝓐 𝓨 𝓔 Ω : Type*} [MeasurableSpace 𝓞] [MeasurableSpace 𝓐] [MeasurableSpace 𝓨]
  [MeasurableSpace 𝓔] [MeasurableSpace Ω]
```

This chapter first describes an environment hierarchy that culminates in the definition of a stochastic bandit and then introduces the Bayesian stochastic bandit setting.
In this hierarchy, the kernels of the environment do not depend on some of their inputs.
The library provides functions that build such environments, together with classes that state the corresponding properties.

# Oblivious environments

In many applications neither the observation nor the feedback depends on the prior history: the observation at time `n` has a fixed law, and the feedback depends only on the current observation and action.

An environment `env : Environment 𝓞 𝓐 𝓨` is _oblivious_ if there is a sequence `μ : ℕ → Measure 𝓞` of probability measures over observations such that `env.obs n` is the constant kernel `Kernel.const _ (μ n)` for every `n`, and if there is a sequence `ν : ℕ → Kernel (𝓞 × 𝓐) 𝓨` of Markov kernels such that `env.feedback n` maps a history, an observation `o` and an action `a` to `ν n (o, a)` for every `n`.

We provide an `Environment.oblivious` definition that builds an environment for those cases from a sequence of observation laws and a sequence of feedback kernels.

{docstring Environment.oblivious}

The environment `Environment.oblivious μ ν` has a registered instance of the `Environment.IsOblivious` class, so that results that require such an instance automatically apply.

{docstring Learning.Environment.IsOblivious +hideFields}

```lean
example (μ : ℕ → Measure 𝓞) [∀ n, IsProbabilityMeasure (μ n)]
    (ν : ℕ → Kernel (𝓞 × 𝓐) 𝓨) [∀ n, IsMarkovKernel (ν n)] :
    (Environment.oblivious μ ν).IsOblivious :=
  inferInstance
```

# Stationary environments

If furthermore those sequences do not change with time, we can use the `Environment.stationary` definition to build the environment.

An environment `env : Environment 𝓞 𝓐 𝓨` is _stationary_ if there is a probability measure `μ : Measure 𝓞` over observations such that `env.obs n` is the constant kernel `Kernel.const _ μ` for every `n`, and if there is a Markov kernel `ν : Kernel (𝓞 × 𝓐) 𝓨` such that `env.feedback n` maps a history, an observation `o` and an action `a` to `ν (o, a)` for every `n`.
Such an environment is a kind of contextual bandit.

{docstring Environment.stationary}

The environment `Environment.stationary μ ν` has a registered instance of the `Environment.IsStationary` class.

{docstring Learning.Environment.IsStationary +hideFields}

Clearly, every stationary environment is an oblivious environment, and registering the corresponding instance makes results that require oblivious environments automatically apply to stationary environments.

```lean
example (μ : Measure 𝓞) [IsProbabilityMeasure μ] (ν : Kernel (𝓞 × 𝓐) 𝓨) [IsMarkovKernel ν] :
    (Environment.stationary μ ν).IsStationary :=
  inferInstance

example (env : Environment 𝓞 𝓐 𝓨) [env.IsStationary] : env.IsOblivious :=
  inferInstance
```

# Stochastic bandits

Many settings have no observations at all: the algorithm sees only the past rounds.
Those are described by taking `𝓞 = Unit`, and we write `noObs Ω` for the corresponding (constant) observation process.
An `Environment Unit 𝓐 𝓨` only has a single (and therefore uninformative) possible observation `() : Unit`.
The only probability measure over `Unit` is the Dirac measure at `()`, so the observation kernel is trivial.

When there is a single possible observation (`𝓞 = Unit`) and the feedback depends only on the current action (and possibly on the time), we get bandit environments.
`Environment.banditSeq` builds such an environment from a sequence of kernels `ν : ℕ → Kernel 𝓐 𝓨`, and `Environment.bandit` from a single kernel `ν : Kernel 𝓐 𝓨` used at every time.

If `ν : ℕ → Kernel 𝓐 𝓨` is a sequence of Markov kernels, then the feedback kernel of `Environment.banditSeq ν` for time `n` maps a history, the observation `()` and an action `a` to `ν n a`.
This environment is defined through `Environment.oblivious`, and it is a kind of non-stationary bandit.

If `ν : Kernel 𝓐 𝓨` is a Markov kernel, then the _stochastic bandit_ `Environment.bandit ν` is an `Environment Unit 𝓐 𝓨` whose feedback kernel for every time maps a history, the observation `()` and an action `a` to `ν a`.
Intuitively, observations are uninformative and the feedback only depends on the current action.
The environment `Environment.bandit ν` is clearly stationary, and the code even defines it through `Environment.stationary`.
Note that our definition of stochastic bandit generalizes beyond the case where `𝓨 = ℝ`.

{docstring Environment.bandit}

We consider any `Algorithm Unit 𝓐 𝓨` a _bandit algorithm_ for being compatible with a stochastic bandit.

# Bayesian stochastic bandits

Intuitively, in a Bayesian stochastic bandit, a stochastic bandit is drawn from a probability measure called a prior and fixed during the interaction with an algorithm.
We model this setting using partial observability.

We call `𝓔` the _parameter_ type, which we assume to have an associated measurable space.
Suppose there is a Markov kernel `κ : Kernel (𝓔 × 𝓐) 𝓨`.
For a given parameter `e : 𝓔`, the kernel `κ.sectR e : Kernel 𝓐 𝓨`, which maps an action `a` to `κ (e, a)`, can be used to build the corresponding stochastic bandit `Environment.bandit (κ.sectR e)`.
A probability measure `Q` over `𝓔` then indirectly corresponds to a prior over stochastic bandits.

The environment `Environment.bayesBandit Q κ : Environment 𝓔 𝓐 𝓨` draws a parameter `e : 𝓔` from `Q` as its first observation, fixes this parameter as the observation of every round, and responds to an action `a : 𝓐` with feedback drawn from `κ (e, a)`.
Concretely, the first observation has law `Q`, the observation kernel for time `n + 1` maps a history to the Dirac measure at the observation of its first round, and the feedback kernel for every time maps a history, an observation `e` and an action `a` to `κ (e, a)`.
Note that this environment is neither stationary nor oblivious.

{docstring Environment.bayesBandit}

An algorithm interacting with `Environment.bayesBandit Q κ` should remain unaware of the underlying parameter.
Given a bandit algorithm `alg : Algorithm Unit 𝓐 𝓨`, recall that `alg.comapObs (fun _ : 𝓔 ↦ ())` is an `Algorithm 𝓔 𝓐 𝓨` that ignores its observations and otherwise behaves just like `alg` (see the section on {ref "partial-observability"}[partial observability]).
This leads to the idea of a Bayesian algorithm-environment sequence.

The proposition `IsBayesAlgEnvSeq Q κ alg E A Y P` states that the measure space `Ω` with measure `P` carries a parameter variable `E : Ω → 𝓔`, and, for every `n : ℕ`, an action variable `A n : Ω → 𝓐` and a feedback variable `Y n : Ω → 𝓨`, such that an observation process defined by `O n = E` for every time `n : ℕ` together with `A` and `Y` forms an algorithm-environment sequence under `P` for the algorithm `alg.comapObs (fun _ : 𝓔 ↦ ())` and the environment `Environment.bayesBandit Q κ`.

{docstring IsBayesAlgEnvSeq}

```lean
example (Q : Measure 𝓔) [IsProbabilityMeasure Q] (κ : Kernel (𝓔 × 𝓐) 𝓨) [IsMarkovKernel κ]
    (alg : Algorithm Unit 𝓐 𝓨) (E : Ω → 𝓔) (A : ℕ → Ω → 𝓐) (Y : ℕ → Ω → 𝓨) (P : Measure Ω) :
    IsBayesAlgEnvSeq Q κ alg E A Y P ↔
      IsAlgEnvSeq (fun _ ↦ E) A Y (alg.comapObs (fun _ : 𝓔 ↦ ()))
        (Environment.bayesBandit Q κ) P :=
  Iff.rfl
```

The conditional laws of these variables represent the interaction between `alg` and the stochastic bandit that corresponds to the kernel `κ.sectR (E ω)`.
For example, if `P` is a probability measure, then the law of `E` is `Q`, and `κ` is a conditional distribution of the feedback `Y n` given the parameter `E` and the action `A n` for every `n`.

```lean
example (Q : Measure 𝓔) [IsProbabilityMeasure Q] (κ : Kernel (𝓔 × 𝓐) 𝓨) [IsMarkovKernel κ]
    (alg : Algorithm Unit 𝓐 𝓨) (E : Ω → 𝓔) (A : ℕ → Ω → 𝓐) (Y : ℕ → Ω → 𝓨)
    (P : Measure Ω) [IsProbabilityMeasure P] (h : IsBayesAlgEnvSeq Q κ alg E A Y P) :
    HasLaw E Q P :=
  h.hasLaw_env

example (Q : Measure 𝓔) [IsProbabilityMeasure Q] (κ : Kernel (𝓔 × 𝓐) 𝓨) [IsMarkovKernel κ]
    (alg : Algorithm Unit 𝓐 𝓨) (E : Ω → 𝓔) (A : ℕ → Ω → 𝓐) (Y : ℕ → Ω → 𝓨)
    (P : Measure Ω) [IsProbabilityMeasure P] (h : IsBayesAlgEnvSeq Q κ alg E A Y P) (n : ℕ) :
    HasCondDistrib (Y n) (fun ω ↦ (E ω, A n ω)) κ P :=
  h.hasCondDistrib_feedback' n
```

Just as before, it is important to establish that, for every compatible choice of probability measure `Q`, Markov kernel `κ`, and algorithm `alg`, there is a probability space that carries the variable `E` and the stochastic processes `A` and `Y` such that `IsBayesAlgEnvSeq Q κ alg E A Y P`.
Otherwise, theorems that assume this proposition could be vacuous for some choices.
This requires the diagonal of `𝓔 × 𝓔` to be measurable, which the code represents by requiring an instance of `MeasurableEq 𝓔`.
This instance is already available when `𝓔` is a standard Borel space.

The previous chapter already guarantees a probability space together with processes that describe the interaction between the algorithm `alg.comapObs (fun _ : 𝓔 ↦ ())` and the environment `Environment.bayesBandit Q κ` because of their compatibility.
The corresponding measure is called `IT.bayesTrajMeasure Q κ alg`.
The natural choice of parameter variable `E = IT.obs 0` gives the desired processes in the same probability space.

```lean
example [MeasurableEq 𝓔] (Q : Measure 𝓔) [IsProbabilityMeasure Q]
    (κ : Kernel (𝓔 × 𝓐) 𝓨) [IsMarkovKernel κ] (alg : Algorithm Unit 𝓐 𝓨) :
    IsBayesAlgEnvSeq Q κ alg (IT.obs 0) IT.action IT.feedback (IT.bayesTrajMeasure Q κ alg) :=
  IT.isBayesAlgEnvSeq_bayesTrajMeasure Q κ alg
```
