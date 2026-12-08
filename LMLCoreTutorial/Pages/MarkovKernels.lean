/-
Copyright (c) 2025 Rémy Degenne. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Rémy Degenne, Paulo Rauber
-/
module

public import LMLCoreTutorial.References
public import VersoManual
public import Mathlib.Probability.HasCondDistrib
public import Mathlib.Probability.Kernel.Composition.Lemmas
public import Mathlib.Probability.Kernel.CondDistrib

set_option linter.style.header false
set_option linter.style.setOption false
set_option linter.hashCommand false
set_option linter.style.longLine false
set_option linter.style.emptyLine false
set_option pp.rawOnError true
set_option verso.code.warnLineLength 100

@[expose] public section

open Verso.Genre Manual Verso.Genre.Manual.InlineLean Verso.Code.External

#doc (Manual) "Markov Kernels" =>
%%%
htmlSplit := .never
%%%

This tutorial presents a central object in our treatment of stochastic algorithms: Markov kernels, which are measurable maps between a measurable space and the probability measures on another measurable space.

For a more in-depth exposition, see {citep Docs.degenne2025markov}[].

# Definition

In probability theory, we need functions to be measurable to be able to work with them.
A transition kernel from a measurable space `𝓧` to a measurable space `𝓨` is a function `𝓧 → Measure 𝓨` that is measurable.
What it means in practice is that each time one wants to work with a function that takes measures as values, the right thing to do is to manipulate it as a kernel.

```lean -show

open MeasureTheory ProbabilityTheory
open scoped ENNReal

variable {𝓧 𝓨 : Type*} {m𝓧 : MeasurableSpace 𝓧} {m𝓨 : MeasurableSpace 𝓨}
variable {P : Measure 𝓧} [IsProbabilityMeasure P]
  {κ : Kernel 𝓧 𝓨} [IsMarkovKernel κ]
```

```lean
example (κ : Kernel 𝓧 𝓨) (x : 𝓧) : Measure 𝓨 := κ x

example (κ : Kernel 𝓧 𝓨) : Measurable κ := κ.measurable

example (f : 𝓧 → Measure 𝓨) (hf : Measurable f) : Kernel 𝓧 𝓨 := ⟨f, hf⟩
```

Of course there is a big gap in that explanation: what does it mean for a measure-valued function to be measurable?

Such a function is measurable if for every measurable set `B` of `𝓨`, the function `𝓧 → ℝ≥0∞` defined by `fun x ↦ κ x B` is measurable.
```lean
example (f : 𝓧 → Measure 𝓨) :
    Measurable f ↔ ∀ B : Set 𝓨, MeasurableSet B → Measurable (fun x : 𝓧 ↦ f x B) :=
  ⟨fun hf _ hB ↦ (Measure.measurable_coe hB).comp hf,
    Measure.measurable_of_measurable_coe f⟩
```

Kernels arise naturally when describing the outcomes of sequential experiments.
For a toy example, suppose that if the weather is good one day, we know that it will be good the next day with probability 0.8, and if it is bad weather instead, it will be good the next day with probability 0.4.
We can describe that situation with a Markov kernel `κ` from a type with two elements `{good, bad}` to itself such that `κ good` is the probability measure giving probability 0.8 to good weather and 0.2 to bad weather, and `κ bad` is the probability measure giving probability 0.4 to good weather and 0.6 to bad weather.
On such a simple example there is no need for the measurability condition of kernels: every function from a finite set with discrete sigma-algebra to a measurable space is measurable.
However, the measurability is important in non-discrete spaces.


Kernels are fully specified by their action on measurable functions.
That is, if two kernels `κ η : Kernel 𝓧 𝓨` are such that for every measurable function `f : 𝓨 → ℝ≥0∞` and every `x : 𝓧`, `∫⁻ y, f y ∂(κ x) = ∫⁻ y, f y ∂(η x)`, then `κ = η`.
```lean
example (κ η : Kernel 𝓧 𝓨) :
    κ = η ↔ ∀ x f, Measurable f → ∫⁻ y, f y ∂(κ x) = ∫⁻ y, f y ∂(η x) :=
  Kernel.ext_fun_iff
```
Another way to show that two kernels are equal is to show that their values `κ x` and `η x` are equal for all `x`, which since they are measures can be checked by checking that they give the same value to all measurable sets.

# Classes of kernels

A kernel `κ : Kernel 𝓧 𝓨` is a Markov kernel if `κ x` is a probability measure for every `x : 𝓧`.
If the supremum of `κ x univ` over `x : 𝓧` is finite, then `κ` is said to be a finite kernel.
Finally, Mathlib also contains the class of s-finite kernels, which are kernels that can be expressed as a countable sum of finite kernels.
Those three properties are denoted by typeclasses {InlineLean.module}`[IsMarkovKernel κ]`, `[IsFiniteKernel κ]` and `[IsSFiniteKernel κ]` respectively.

```lean
example (κ : Kernel 𝓧 𝓨) [IsMarkovKernel κ] (x : 𝓧) :
    κ x Set.univ = 1 := by simp

example (κ : Kernel 𝓧 𝓨) [IsFiniteKernel κ] :
    ∃ C : ℝ≥0∞, C < ∞ ∧ ∀ a, κ a Set.univ ≤ C :=
  IsFiniteKernel.exists_univ_le

example (κ : Kernel 𝓧 𝓨) [IsFiniteKernel κ] (x : 𝓧) :
    IsFiniteMeasure (κ x) := inferInstance
```

A measurable random variable `X : 𝓧 → 𝓨` can be seen as a `Kernel 𝓧 𝓨` that maps `ω : 𝓧` to the Dirac measure at `X ω`.
Such a kernel is called a deterministic kernel and is a Markov kernel.
It is denoted by `Kernel.deterministic X hX`, where `hX` is the measurability condition on `X`.
Among the deterministic kernels, a few play a special role.
The identity kernel `Kernel.id : Kernel 𝓧 𝓧` is the deterministic kernel associated with the identity function: it maps `x` to the Dirac measure at `x`.
The copy kernel `Kernel.copy : Kernel 𝓧 (𝓧 × 𝓧)` maps `x` to the Dirac measure at `(x, x)`.
The discard kernel `Kernel.discard : Kernel 𝓧 Unit` maps `x` to the unique probability measure on the one-point space `Unit`.
Another useful (not deterministic) kernel is the constant kernel `Kernel.const Ω μ : Kernel Ω 𝓧` which maps every point of `Ω` to the same measure `μ` on `𝓧`. It is a Markov kernel if `μ` is a probability measure.


# Composition
%%%
tag := "kernel-composition"
%%%

Measures and kernels can be combined in several ways.
This section presents the operations that the following chapters use: the composition-product, the composition and the comap.

```lean -show
variable {𝓩 Ω : Type*} {m𝓩 : MeasurableSpace 𝓩} {mΩ : MeasurableSpace Ω}
```

## Composition-product

Consider a probability measure `μ` on `𝓧` and a Markov kernel `κ : Kernel 𝓧 𝓨`.
The composition-product `μ ⊗ₘ κ` of `μ` and `κ` is the measure on `𝓧 × 𝓨` such that `(μ ⊗ₘ κ) (s ×ˢ t) = ∫⁻ x in s, κ x t ∂μ` for all measurable sets `s` of `𝓧` and `t` of `𝓨`.

```lean
noncomputable example (μ : Measure 𝓧) (κ : Kernel 𝓧 𝓨) : Measure (𝓧 × 𝓨) := μ ⊗ₘ κ

example (μ : Measure 𝓧) [IsProbabilityMeasure μ] (κ : Kernel 𝓧 𝓨) [IsMarkovKernel κ]
    {s : Set 𝓧} {t : Set 𝓨} (hs : MeasurableSet s) (ht : MeasurableSet t) :
    (μ ⊗ₘ κ) (s ×ˢ t) = ∫⁻ x in s, κ x t ∂μ :=
  Measure.compProd_apply_prod hs ht
```

Consider an additional measurable space `𝓩` and a Markov kernel `η : Kernel (𝓧 × 𝓨) 𝓩`.
The composition-product `κ ⊗ₖ η` of `κ` and `η` is the kernel from `𝓧` to `𝓨 × 𝓩` such that `(κ ⊗ₖ η) x (s ×ˢ t) = ∫⁻ y in s, η (x, y) t ∂(κ x)` for every `x : 𝓧` and all measurable sets `s` of `𝓨` and `t` of `𝓩`.

```lean
noncomputable example (κ : Kernel 𝓧 𝓨) (η : Kernel (𝓧 × 𝓨) 𝓩) : Kernel 𝓧 (𝓨 × 𝓩) := κ ⊗ₖ η

example (κ : Kernel 𝓧 𝓨) [IsMarkovKernel κ] (η : Kernel (𝓧 × 𝓨) 𝓩) [IsMarkovKernel η]
    (x : 𝓧) {s : Set 𝓨} {t : Set 𝓩} (hs : MeasurableSet s) (ht : MeasurableSet t) :
    (κ ⊗ₖ η) x (s ×ˢ t) = ∫⁻ y in s, η (x, y) t ∂(κ x) :=
  Kernel.compProd_apply_prod hs ht
```

The composition-product of a probability measure and a Markov kernel is a probability measure, and the composition-product of two Markov kernels is a Markov kernel.
The typeclass inference system knows both facts.

```lean
example (μ : Measure 𝓧) [IsProbabilityMeasure μ] (κ : Kernel 𝓧 𝓨) [IsMarkovKernel κ] :
    IsProbabilityMeasure (μ ⊗ₘ κ) := inferInstance

example (κ : Kernel 𝓧 𝓨) [IsMarkovKernel κ] (η : Kernel (𝓧 × 𝓨) 𝓩) [IsMarkovKernel η] :
    IsMarkovKernel (κ ⊗ₖ η) := inferInstance
```

## Composition of kernels

The composition `η ∘ₖ κ` of two kernels `κ : Kernel 𝓧 𝓨` and `η : Kernel 𝓨 𝓩` is the kernel from `𝓧` to `𝓩` such that `(η ∘ₖ κ) x s = ∫⁻ y, η y s ∂(κ x)` for every `x : 𝓧` and every measurable set `s` of `𝓩`.
Similarly, the composition `κ ∘ₘ μ` of a measure `μ` on `𝓧` and a kernel `κ : Kernel 𝓧 𝓨` is a measure on `𝓨`.
It is the second marginal of the composition-product `μ ⊗ₘ κ`, whose first marginal is `μ`.

```lean
noncomputable example (κ : Kernel 𝓧 𝓨) (η : Kernel 𝓨 𝓩) : Kernel 𝓧 𝓩 := η ∘ₖ κ

example (κ : Kernel 𝓧 𝓨) (η : Kernel 𝓨 𝓩) (x : 𝓧) {s : Set 𝓩} (hs : MeasurableSet s) :
    (η ∘ₖ κ) x s = ∫⁻ y, η y s ∂(κ x) :=
  Kernel.comp_apply' η κ x hs

noncomputable example (μ : Measure 𝓧) (κ : Kernel 𝓧 𝓨) : Measure 𝓨 := κ ∘ₘ μ

example (μ : Measure 𝓧) [IsProbabilityMeasure μ] (κ : Kernel 𝓧 𝓨) [IsMarkovKernel κ] :
    (μ ⊗ₘ κ).snd = κ ∘ₘ μ := Measure.snd_compProd μ κ

example (μ : Measure 𝓧) [IsProbabilityMeasure μ] (κ : Kernel 𝓧 𝓨) [IsMarkovKernel κ] :
    (μ ⊗ₘ κ).fst = μ := Measure.fst_compProd μ κ
```

## Comap

If `κ : Kernel 𝓧 𝓨` is a kernel and `f : 𝓩 → 𝓧` is a measurable function, then the comap of `κ` by `f` is the kernel from `𝓩` to `𝓨` that maps `z` to `κ (f z)`.
It is written `κ.comap f hf`, where `hf` is a proof that `f` is measurable.

```lean
example (κ : Kernel 𝓧 𝓨) (f : 𝓩 → 𝓧) (hf : Measurable f) : Kernel 𝓩 𝓨 := κ.comap f hf

example (κ : Kernel 𝓧 𝓨) (f : 𝓩 → 𝓧) (hf : Measurable f) (z : 𝓩) :
    κ.comap f hf z = κ (f z) := Kernel.comap_apply κ hf z
```

The comap is often used to build a kernel that ignores a part of its input.
For example, the comap of `κ` by the second projection is a kernel from `𝓩 × 𝓧` to `𝓨` that ignores the first component of its input.

```lean
example (κ : Kernel 𝓧 𝓨) : Kernel (𝓩 × 𝓧) 𝓨 := κ.comap Prod.snd measurable_snd
```

Mathlib has other operations on kernels, such as the map of a kernel by a measurable function (`Kernel.map`) and the product of two kernels with the same domain (`κ ×ₖ η`).

# Conditional distributions
%%%
tag := "conditional-distributions"
%%%

Consider a measure `P` on `Ω` and two random variables `X : Ω → 𝓧` and `Y : Ω → 𝓨`.
A conditional distribution of `Y` given `X` under `P` is a Markov kernel `κ : Kernel 𝓧 𝓨` such that the joint law of `(X, Y)` under `P` is the composition-product of the law of `X` under `P` and the kernel `κ`.
Intuitively, `κ x` is the law of `Y` when the value of `X` is `x`.

This property is expressed by the predicate `HasCondDistrib`: the proposition `HasCondDistrib Y X κ P` states that the law of `(X, Y)` under `P` is `(P.map X) ⊗ₘ κ`.
It is stated with `HasLaw`, so it also implies that `X` and `Y` are almost everywhere measurable.
This definition makes no assumption on the measurable spaces.

```lean
example (P : Measure Ω) (X : Ω → 𝓧) (Y : Ω → 𝓨) (κ : Kernel 𝓧 𝓨)
    (h : HasCondDistrib Y X κ P) :
    P.map (fun ω ↦ (X ω, Y ω)) = (P.map X) ⊗ₘ κ :=
  h.map_eq
```

A conditional distribution of `Y` given `X` does not always exist.
If `P` is a finite measure and `𝓨` is a nonempty standard Borel space, then Mathlib provides one, which is called `condDistrib Y X P`.
In that case, every other conditional distribution of `Y` given `X` is equal to `condDistrib Y X P` for almost every value of `X` (see `condDistrib_ae_eq_of_measure_eq_compProd`).

```lean
example [StandardBorelSpace 𝓨] [Nonempty 𝓨] (P : Measure Ω) [IsProbabilityMeasure P]
    (X : Ω → 𝓧) (Y : Ω → 𝓨) (hX : Measurable X) (hY : Measurable Y) :
    HasCondDistrib Y X (condDistrib Y X P) P :=
  ⟨(hX.prodMk hY).aemeasurable,
    (compProd_map_condDistrib hX.aemeasurable hY.aemeasurable).symm⟩
```
