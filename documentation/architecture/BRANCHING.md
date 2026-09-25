# Branching Strategy

XRisk is developed solo, so the strategy prioritizes **safety and history clarity**
over coordination overhead. Full GitFlow (develop/release/hotfix branches) is
unnecessary complexity for one contributor — it exists to coordinate multiple
people, which doesn't apply here. A lightweight trunk-based model with short-lived
feature branches gets the real benefits (safe experimentation, clean history,
revertable commits, a portfolio-readable `git log`) without the ceremony.

## Branches

- **`main`** — always in a working, demoable state. Nothing broken is ever merged
  here. This is what a reviewer or interviewer would check out.
- **`feature/<short-description>`** — one branch per unit of work, scoped to a
  single phase or component from the development sequence, e.g.:
  - `feature/auth-and-session`
  - `feature/dataset-upload-validation`
  - `feature/preprocessing-pipeline`
  - `feature/training-service`
  - `feature/shap-lime-explainability`
  - `feature/reliability-indicators`
  - `feature/prediction-history`
  - `feature/reporting`
  - `feature/frontend-dashboard`
- **`fix/<short-description>`** — for bug fixes discovered after a feature has
  already merged to `main` (kept distinct from `feature/` so history clearly
  shows what was new work vs. a correction).

## Workflow

1. Branch from `main`: `git checkout -b feature/dataset-upload-validation`
2. Commit in small, meaningful units — each commit should represent one coherent
   change with a clear message (see convention below), not an end-of-day dump.
3. Before merging, the branch should be in a state you'd be comfortable showing
   in a code review — this is a portfolio project, and `git log --oneline` is
   part of what gets evaluated.
4. Merge back to `main` (a rebase-and-merge or squash-merge is fine solo; avoid
   merge commits that add noise without adding information).
5. Delete the feature branch after merge — `main` and a short list of active
   branches should always reflect current, real work in progress, not a
   graveyard of stale branches.

## Commit Message Convention

Use [Conventional Commits](https://www.conventionalcommits.org/) — cheap to adopt,
and it makes the project's own history a legible artifact:

```
feat(auth): add JWT refresh token rotation
fix(dataset): handle empty CSV upload without 500 error
docs(architecture): add reliability methodology
test(ml): add leakage detection unit tests
refactor(explainability): extract FeatureNameMapper from SHAPExplainer
chore(deps): pin xgboost to 2.x
```

Types used on this project: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `perf`.

## Tags

Tag meaningful milestones on `main` (not every commit) so the phased development
sequence is traceable after the fact:

```
v0.1.0-scaffold        Repository structure, no app code
v0.2.0-auth             Auth + session management complete
v0.3.0-dataset-pipeline  Upload/validate/explore complete
v0.4.0-training           Training + evaluation complete
v0.5.0-explainability      SHAP/LIME complete
v0.6.0-reliability          Reliability layer complete
v1.0.0                        Full workflow, hardened, documented
```

## What This Deliberately Avoids

- **No `develop` branch** — with one contributor, `main` + short feature
  branches gives the same safety without a permanent second integration branch
  to keep in sync.
- **No release branches** — unnecessary until there's a need to maintain more
  than one deployed version simultaneously, which this project doesn't have.
- **No long-lived branches other than `main`** — a feature branch open for
  weeks tends to drift and produces painful merges; phases in the development
  sequence are already scoped small enough to avoid this.
