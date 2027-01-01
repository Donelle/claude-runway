---
name: cr-gh-run-baseline
description: "Record the baseline of one or more codebase-reviewer harness configs: lists the configs in harness/live-tests/configs/ with the baselines they already have, asks which to record, then for each one runs it 3 times, has the judge read the findings and, once you have seen its answers, writes the config's <name>.baselines.json."
---

# Skill: cr-gh-run-baseline

A baseline is how often a config's pipeline found each known defect of its change (and, for a clean change, how many findings it raised). It is `<config name>.baselines.json` beside the config, and a later `judge` is compared with it. See "Baselines" in `harness/live-tests/README.md`.

This skill is `/cr-gh-run-harness` with 3 runs and a recording step at the end. **Read `.claude/skills/cr-gh-run-harness/SKILL.md` first.** Its Rules apply here, and its steps are used by number below rather than repeated.

## Usage
```
/cr-gh-run-baseline
/cr-gh-run-baseline <config-name> [<config-name> ...]
```
A `<config-name>` is a config's file name without `.json`. Several are recorded one after another, never at the same time.

## Steps

1. **Check the branch.** A baselines file is committed, so if `git branch --show-current` says `main`, stop and say a branch is needed.

2. **Unload all models, then list.** Run-harness step 1. Then see which configs already have a baseline:
   ```bash
   ls harness/live-tests/configs/*.baselines.json 2>/dev/null # --porcelain
   ```

3. **Choose.** If the person named configs, use those. Otherwise show the runnable configs, each marked with the `measured` date of its baselines file or "none", and ask which to record. Ask in plain text: there are too many for AskUserQuestion's four options. Say in a line why the others are not runnable.

4. **For each chosen config,** in the order given:

   1. **Say what will be recorded against.** Run `git status --short harness/live-tests/configs/<name>.json # --porcelain`. If it has uncommitted changes, say so: the baseline describes the file as it is now, so the two belong in one commit.
   2. **Pre-check.** Run-harness step 3.
   3. **Run it 3 times.** Run-harness steps 4 to 7, adding `--runs 3` (or the number the person gave). The shipped configs stay at `runs: 1`; do not edit them for this.
   4. **Stop here for this config unless the run is `complete`.** The `the run is <status>` line says it. `record` refuses any other run, so do not judge it: say which reviewer failed or what else was reported, and go on to the next config. A `complete` run can still have lost a reviewer: `record` then refuses the count of findings on a clean change (it may be short), and the `baselines:` lines say so. Report that and go on to the next config.
   5. **Judge it.** Run-harness step 8, A to C, with these differences:
      - Judge even when the report lists no finding, which step 8 skips: the command loads no model, and every known defect counts as missed, or as not known where a review gave no result.
      - In the report of the judge's answers, also give what the `baselines:` lines say: both counts for each defect (for a clean change, its findings beside the limit) and the models of both runs, or why they were not compared.
      - Pass `--baselines <file>` only when the person names the file to compare with (a copy of a config has none of its own).
   6. **Ask before recording.** Show what would be written: each known defect with the reviews that found it, or, on a clean change, the most findings any one run raised. If there is a baselines file already, show its counts beside them and say it will be replaced. The judge is unverified, so this is where the person reads its answers.
   7. **Record,** once they agree:
      ```bash
      PYTHON=$(if [ -f .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; else echo .venv/bin/python; fi)
      $PYTHON harness/orchestrator/orchestrate.py record <run-folder> # --porcelain
      ```
      Exit code `0`: written. `2`: not recorded; give its reason. A line naming models with no known build is worth repeating.

5. **Sum up.** For each chosen config: the run folder, the counts, and whether it was recorded or why not. Name the files written and say they are not committed. Commit nothing unless asked.

Do not edit a config, a finding or a baselines file by hand to make a config recordable.
