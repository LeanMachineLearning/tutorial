/-
Copyright (c) 2025 Rémy Degenne. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Rémy Degenne, Paulo Rauber
-/
module

public import VersoManual
public import LeanMachineLearning
-- `import all` is needed to load the docstrings for the `{docstring}` blocks below.
import all LeanMachineLearning.SequentialLearning.Algorithm
import all LeanMachineLearning.SequentialLearning.Comap
import all LeanMachineLearning.SequentialLearning.Deterministic
import all LeanMachineLearning.SequentialLearning.IonescuTulceaSpace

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

#doc (Manual) "Algorithms and Environments" =>
%%%
htmlSplit := .never
%%%

```lean -show
open MeasureTheory ProbabilityTheory

variable {𝓞 𝓞' 𝓐 𝓨 Ω : Type*} [MeasurableSpace 𝓞] [MeasurableSpace 𝓞'] [MeasurableSpace 𝓐]
  [MeasurableSpace 𝓨] [MeasurableSpace Ω]
```

This chapter describes the sequential decision making framework at the core of LMLCore.
It explains the structures used to describe algorithms, the environment they interact with, and how to state theorems about their interaction.
The stochastic bandit setting is a special case of this framework, and the last chapter of this tutorial illustrates it with the UCB bandit algorithm.

# Rounds and histories

Each round of the interaction consists of three stages: the environment draws an observation (e.g., the context in a contextual bandit), the algorithm takes an action based on that observation, and the environment responds with feedback (e.g., rewards for the bandit case).
In general, observation, action and feedback can depend on the entire history up to the current time and can be randomized.

We call `𝓞` the _observation_ type, `𝓐` the _action_ type, and `𝓨` the _feedback_ type.
We assume that these three types have associated measurable spaces, since we consider stochastic algorithms and environments.
A _round_ is a triple composed of an observation, an action, and a feedback.
For every natural number `n`, a _history_ of `n` rounds is a sequence of `n` rounds.
The history of zero rounds is the empty sequence.
In the code, the type of rounds is called `Round 𝓞 𝓐 𝓨` and the type of histories of `n` rounds is called `Hist 𝓞 𝓐 𝓨 n`.

{docstring Round}

{docstring Hist}

These types are defined as follows.

```lean
example : Round 𝓞 𝓐 𝓨 = (𝓞 × 𝓐 × 𝓨) := rfl

example (n : ℕ) : Hist 𝓞 𝓐 𝓨 n = (Fin n → Round 𝓞 𝓐 𝓨) := rfl
```

The rounds are indexed from `0`, so the history before time `n` is composed of the `n` rounds at times `0, ..., n - 1`.

# Algorithms

For every `n`, an algorithm `alg` defines a policy kernel `alg.policy n` that maps a history of `n` rounds together with an observation to a probability measure over actions.
Intuitively, at every _time_ `n`, the algorithm may take a non-deterministic action based on the past rounds and the current observation.

The `Algorithm` structure is defined as follows:

{docstring Algorithm}

The `policy` field contains for each time `n` the policy kernel, a kernel from the history before time `n` together with the observation at time `n` to the action space.
That is, it maps every possible history and current observation to a random action at time `n` (and that map is measurable).
The `isMarkovKernel_policy` field records that the measure describing the action is a probability measure (and it is in square brackets to tell Lean to infer it automatically whenever possible).
At time `0` the history is empty: `Hist 𝓞 𝓐 𝓨 0` has a unique element, and the distribution of the first action given the first observation is `policy 0` applied to that element.
That kernel is called `Algorithm.policyZero`.

# Environments

For every `n`, an environment `env` defines an observation kernel `env.obs n` that maps a history of `n` rounds to a probability measure over observations, and a feedback kernel `env.feedback n` that maps a history of `n` rounds together with an observation and an action to a probability measure over feedbacks.
Intuitively, the environment first reveals a non-deterministic observation based on the past rounds, and then responds to the resulting action with feedback based on the entire past.

The `Environment` structure is the mirror of the `Algorithm` structure, with a kernel for the observation and a kernel for the feedback instead of the actions.

{docstring Environment}

`obs n` gives the distribution of the observation at time `n` given the history before `n`.
`feedback n` gives the distribution of the feedback at time `n` given the history before `n`, the observation and the action at time `n`.
The distribution of the first observation is `obs 0` applied to the empty history; it is called `Environment.obsZero`.
The distribution of the first feedback given the first observation and action is `feedback 0` applied to the empty history; it is called `Environment.feedbackZero`.

We say that an algorithm and an environment are _compatible_ if they use the same observation type, action type, and feedback type.

# Algorithm-environment sequences

Once algorithm and environment are defined, we can introduce sequences of observations, actions and feedback and assume that they are generated by the interaction of the algorithm with the environment.
This is done by the `IsAlgEnvSeq` structure.

{docstring IsAlgEnvSeq}

This structure takes as input three sequences of random variables (three stochastic processes), `O`, `A` and `Y`, which represent the observations, actions and feedback generated by the interaction of the algorithm with the environment.
It states that those sequences are measurable and that they have the correct conditional distributions given by the algorithm and environment.

More concretely, the history before time `n` is the random variable `history O A Y n`, which is composed of the first `n` rounds: the rounds at times `0, ..., n - 1`.
The proposition `IsAlgEnvSeq O A Y alg env P` affirms that, under the measure `P` and for every `n`, the observation kernel `env.obs n` is a conditional distribution of the observation `O n` given `history O A Y n`, the policy kernel `alg.policy n` is a conditional distribution of the action `A n` given `history O A Y n` and `O n`, and the feedback kernel `env.feedback n` is a conditional distribution of the feedback `Y n` given `history O A Y n`, `O n`, and `A n`.
Note that if `P` is a probability measure, then the law of `O 0` is `env.obsZero`, since the history before time `0` is empty.

The conditional distributions are expressed with `HasCondDistrib`: the proposition `HasCondDistrib Y X κ P` states that the kernel `κ` is a conditional distribution of `Y` given `X` under `P` (see the section on {ref "conditional-distributions"}[conditional distributions] of the chapter on Markov kernels).
This definition makes no assumption on the measurable spaces.
Some results about algorithm-environment sequences, for example those using Mathlib's conditional distribution `condDistrib` or conditional independence, require the spaces to be nonempty standard Borel spaces.
All spaces of interest in machine learning are standard Borel, so this is not a restriction in practice.

# Uniqueness and existence

The measurable space `Ω` and the measure `P` are not imposed: they can be chosen as we want, as long as the conditions of `IsAlgEnvSeq` are satisfied.
The properties encoded by `IsAlgEnvSeq` are sufficient to characterize the interaction between an algorithm and an environment while allowing us to employ different probability spaces depending on the setting.
This mimics the flexibility that informal probability often enjoys by leaving the probability space implicit.

Which sequence we choose does not matter for the results we prove, since all such sequences are equal in distribution, as stated by the following theorem.
In its statement, `trajectory O A Y` is the random variable that gives the sequence of all rounds.

{docstring Learning.IsAlgEnvSeq.identDistrib_trajectory}

It is important to establish that there is a probability space that carries an algorithm-environment sequence for every compatible algorithm and environment.
Otherwise, theorems that assume `IsAlgEnvSeq` could be vacuous for some choices.

For every `n`, the _step kernel_ `stepKernel alg env n` is defined as `env.obs n ⊗ₖ (alg.policy n ⊗ₖ env.feedback n)`, which maps a history of `n` rounds to a probability measure over rounds (see the section on the {ref "kernel-composition"}[composition] of kernels for the composition-product).

For an arbitrary choice of compatible algorithm `alg` and environment `env`, the Ionescu-Tulcea theorem provides a probability measure `trajMeasure alg env` on the type `ℕ → Round 𝓞 𝓐 𝓨` of sequences of rounds, which is built from the step kernels.
The lemma `IT.isAlgEnvSeq_trajMeasure` proves that this measure has the desired properties with stochastic processes `IT.obs`, `IT.action`, and `IT.feedback` composed of projections.

```lean
example (alg : Algorithm 𝓞 𝓐 𝓨) (env : Environment 𝓞 𝓐 𝓨) :
    IsAlgEnvSeq IT.obs IT.action IT.feedback alg env (trajMeasure alg env) :=
  IT.isAlgEnvSeq_trajMeasure alg env
```

This measure is also crucial in the proof of the theorem above: the trajectory of every algorithm-environment sequence on a probability space has law `trajMeasure alg env` (lemma `IsAlgEnvSeq.hasLaw_trajectory`).

Thus, given any algorithm and environment, there always exists a sequence of observations, actions and feedback that satisfies `IsAlgEnvSeq`.
However other constructions of such sequences are possible, and it is easier to work with generic sequences satisfying `IsAlgEnvSeq` than with a specific construction.

# Deterministic algorithms

If the algorithm's actions are not random, we can use the `Algorithm.deterministic` definition to build an algorithm from the data of a measurable function for the action at each time, as a function of the history before that time and of the current observation.
The first action is the value of that function at time `0` on the empty history.

{docstring Algorithm.deterministic}

```lean
example (nextA : (n : ℕ) → Hist 𝓞 𝓐 𝓨 n × 𝓞 → 𝓐) (h_next : ∀ n, Measurable (nextA n)) :
    Algorithm.deterministic nextA h_next =
      { policy := fun n ↦ Kernel.deterministic (nextA n) (h_next n) } :=
  rfl
```

We can see here that we did not need to prove that the kernels are `IsMarkovKernel`.
Lean knows that deterministic kernels are Markov.

# Partial observability
%%%
tag := "partial-observability"
%%%

We now introduce an operation on algorithms that allows modeling partial observability, and that the next chapter uses to define the Bayesian stochastic bandit setting.

Consider an algorithm `alg : Algorithm 𝓞 𝓐 𝓨`.
Given a measurable function `F n : Hist 𝓞' 𝓐 𝓨' n × 𝓞' → Hist 𝓞 𝓐 𝓨 n × 𝓞` for every `n`, we may define an algorithm `alg' : Algorithm 𝓞' 𝓐 𝓨'` whose policy kernel for time `n` is the comap of `alg.policy n` by `F n`, which maps a history `h` and an observation `o` to `alg.policy n (F n (h, o))` (see the section on the {ref "kernel-composition"}[composition] of kernels for the comap).
The algorithm `alg'` is called the _comap_ of `alg` by `F`.

{docstring Learning.Algorithm.comap}

As a particular application, `Algorithm.comap` allows modeling partial observability.
Concretely, consider a measurable function `f : 𝓞' → 𝓞` that converts a _full_ observation into a _partial_ observation.
From an algorithm `alg : Algorithm 𝓞 𝓐 𝓨` that receives partial observations, it is possible to create an algorithm `alg' : Algorithm 𝓞' 𝓐 𝓨` that receives full observations but relies on partial observations through the choice of measurable functions `F n (h, o) = (Hist.mapObs f h, f o)`, where `Hist.mapObs f h` applies `f` to the observation of every round of the history `h`.
Intuitively, the comap of `alg` by `F` allows modeling the interaction between an `Environment 𝓞' 𝓐 𝓨` and an incompatible `Algorithm 𝓞 𝓐 𝓨`.

The example above is sufficiently important that the comap of `alg` by `F` can be created from `alg` and `f` by a function called `Algorithm.comapObs`.

{docstring Learning.Algorithm.comapObs}

In Lean, `Unit` is the canonical type with a single element, which is denoted by `()`.
Calling `Algorithm.comapObs` with an `Algorithm Unit 𝓐 𝓨` and a function from `𝓞` to `Unit` results in an `Algorithm 𝓞 𝓐 𝓨` that ignores its observations.

```lean
example (alg : Algorithm Unit 𝓐 𝓨) : Algorithm 𝓞 𝓐 𝓨 := alg.comapObs (fun _ ↦ ())
```
