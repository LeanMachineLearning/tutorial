# LMLCore tutorial

**Website:** https://leanmachinelearning.org/tutorial/

This repository contains the tutorial of [LMLCore](https://github.com/LeanMachineLearning/LML), the core library of [Lean Machine Learning](https://leanmachinelearning.org/).
The tutorial has seven chapters.

1. Installation and setup
2. Probability spaces and measures
3. Markov kernels
4. Stochastic processes and martingales
5. Algorithms and environments
6. Environment hierarchy
7. Example: the UCB algorithm

The tutorial is written with [Verso](https://github.com/leanprover/verso), so that its Lean code and the declarations that it cites are checked by Lean.

## Pinned release

The tutorial is pinned to a release of LMLCore, so that changes to LMLCore do not break it.
The releases of LMLCore are named after the version of Lean that they use, such as `v4.37.0-rc1`.

Moving the tutorial to another release requires three changes, which must name the same version:

- the `rev` of `LeanMachineLearning` and the `rev` of `verso` in `lakefile.toml`;
- the file `lean-toolchain`;
- the release named in `LMLCoreTutorial/Front.lean`.

The command `lake update` then updates `lake-manifest.json`.

## Building

```bash
lake exe cache get
lake build --wfail
lake exe tutorial --output _out/site
```

The first command fetches the prebuilt files of Mathlib.
The second command treats warnings as errors, as continuous integration does.
The website is written to `_out/site/html-multi/`, and the files of `LMLCoreTutorial/static_files/` must be copied to its `static/` folder.
Continuous integration builds the tutorial for every pull request and deploys the website for every push to `main`.

## Contributing

Corrections and new chapters are welcome as pull requests.
The [contribution page](https://leanmachinelearning.org/contribute/) describes the other kinds of contributions to Lean Machine Learning.
