/-
Copyright (c) 2026 Rémy Degenne. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Rémy Degenne, Paulo Rauber
-/
module

public import LMLCoreTutorial.Pages.AlgorithmsAndEnvironments
public import LMLCoreTutorial.Pages.BasicProbability
public import LMLCoreTutorial.Pages.EnvironmentHierarchy
public import LMLCoreTutorial.Pages.Installation
public import LMLCoreTutorial.Pages.MarkovKernels
public import LMLCoreTutorial.Pages.Martingales
public import LMLCoreTutorial.Pages.UCBExample
public import VersoManual

set_option linter.style.header false
set_option linter.style.setOption false
set_option linter.hashCommand false
set_option linter.style.longLine false
set_option pp.rawOnError true
set_option verso.code.warnLineLength 100

@[expose] public section

open Verso.Genre Manual Verso.Genre.Manual.InlineLean Verso.Code.External

#doc (Manual) "LMLCore Tutorial" =>
%%%
authors := []
shortTitle := "LMLCore Tutorial"
%%%

[Lean Machine Learning](https://leanmachinelearning.org) is an open-source project that develops formal machine learning definitions and theorems in Lean.
It comprises two libraries.
[LMLCore](https://github.com/LeanMachineLearning/LML) contains definitions and theorems carefully reviewed by humans.
LMLExplore grows automatically by employing formalization agents under high-level human guidance, and it also serves as a proving ground for definitions and statements before they are integrated into LMLCore.

These tutorial pages will guide you through using LMLCore.
The first chapter explains how to install the library.
The next three chapters present the parts of the probability theory of Mathlib that the library builds on: probability spaces, Markov kernels, and stochastic processes.
The last three chapters describe the framework of LMLCore for sequential decision making: algorithms and environments, an environment hierarchy, and the UCB algorithm as an example.

This tutorial is checked against the release `v4.37.0-rc1` of LMLCore.

{include 0 LMLCoreTutorial.Pages.Installation}

{include 0 LMLCoreTutorial.Pages.BasicProbability}

{include 0 LMLCoreTutorial.Pages.MarkovKernels}

{include 0 LMLCoreTutorial.Pages.Martingales}

{include 0 LMLCoreTutorial.Pages.AlgorithmsAndEnvironments}

{include 0 LMLCoreTutorial.Pages.EnvironmentHierarchy}

{include 0 LMLCoreTutorial.Pages.UCBExample}
