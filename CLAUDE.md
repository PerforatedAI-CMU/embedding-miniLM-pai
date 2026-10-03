# CLAUDE.md — Practicum-PAI

This is a research repo, not a product. The output that matters is a **defensible experimental result**, not working code. A run that finishes but whose numbers can't be trusted is worse than a run that doesn't start.

These are rules, not suggestions.

---

## What this project is

We add Perforated Backpropagation (PB) "dendrite" nodes to `sentence-transformers/all-MiniLM-L6-v2` (22.7M params) and test whether they improve retrieval, with the eventual goal of showing a **data-efficiency** ("Less Data") advantage — same accuracy from less training data.

The experimental design has three numbered arms. Never conflate them:

- **#1 zero-shot reference** — published MTEB scores, already validated. Not something we produce.
- **#2 dendrites-off control** — our own fine-tuning run with PAI in `DOING_NO_SWITCH` mode. Self-generated, never borrowed from a paper.
- **#3 dendrites-on experiment** — same code, `DOING_HISTORY` mode.

**The reported result is #3 − #2.** Any change that makes #2 and #3 differ in anything other than the PB mode invalidates the result. This is the single most important constraint in the repo.

Sponsor: Perforated AI (Rorry Brenner, technical lead). Course: CMU INI 14-798, Fall 2026.

---

## Hard constraint: every line must be explainable

Rorry reviews this code at weekly check-ins. If Hailey can't explain why a line is there, it doesn't ship.

Practically, that means:

- **No clever code.** A loop she can read beats a comprehension she has to decode.
- **No unexplained constants.** If you write `128`, say in a comment why 128.
- **When you generate something non-obvious, explain it in the response** — not in a docstring nobody reads, in the chat message. One or two sentences: what it does and why this way.
- **If you're not sure a library API exists with that exact signature, say so and check.** Don't produce confident code against a hallucinated `mteb` or `perforatedai` interface. Read the installed package source under `~/venv-pai/lib/python3*/site-packages/` and cite what you found.

---

## Environment facts (verified 2026-09-20 — don't re-derive, don't assume otherwise)

**AWS box** (`pai-gpu`, instance `i-0c6fb6e93f54e4ff5`, us-east-2):

- **Tesla T4, sm_75, 16GB VRAM.** No bf16. No FlashAttention. No FlexAttention. fp16 only. Do not propose any of these — the hardware forecloses them.
- **15GB system RAM.** Less than Colab high-RAM. FEVER's 5.42M-passage corpus has already OOM'd on system RAM once; it will not fit here by loading it whole. Any FEVER work on this box must stream or shard.
- **96G EBS root, ~83G free** at `/home/ubuntu` — persistent across stop/start. Put everything here.
- **`/opt/dlami/nvme` (115G) is instance store and is WIPED on every stop.** Never write checkpoints, datasets, or HF cache there. Scratch only.
- Python env is a venv at `~/venv-pai`. Activate it before any pip or python command. Never `pip install` into the system Python.

**Colab A100** is the other machine, used for runs needing bf16 or more RAM. Numbers from the two machines are **not directly comparable** — fp16 accumulation differs. Never subtract a T4 number from an A100 number. Each machine needs its own control arm.

---

## Landmines — these cost real days to find. Do not re-introduce them.

**1. LR after a PAI restructure.**
When PAI restructures the model, the optimizer and scheduler must be rebuilt, and lr must come back to a value the new dendrites can learn at. Two runs were lost to this: (a) NFCorpus — the linear scheduler was rebuilt over only the *remaining* steps, so it restarted from step 0, lr logged 0.0 on every restructure epoch and re-entered warmup; (b) FEVER query-tower — the linear schedule had already decayed to 0 when dendrites were added, so every dendrite cycle trained at lr 0. Both gave a false "dendrites don't help".
On this branch the optimizer and scheduler are therefore **created by PAI**: `GPA.pai_tracker.setup_optimizer` with `ReduceLROnPlateau` (`make_optimizer` in the notebook). PAI steps the scheduler inside `add_validation_score`; **never call `scheduler.step()` in the training loop**, and after every restructure call `make_optimizer` again — nothing else. There is no warmup and no fixed step budget.
**Verification:** lr is logged at every feed (`lr_after` in `outputs/{RUN_NAME}.json`). Right after a restructure it must read `CFG["lr"]` (or `CFG["lr"]` times a power of `lr_factor` while PAI tries lower starting rates). If it reads 0 or a warmup-sized value, stop and investigate before trusting any result from that run.

**2. NFCorpus dev split is one-to-many.**
11,385 qrel pairs over only 323 unique queries (one has 919). Expanding each qrel into an MNRL pair and evaluating with `shuffle=False` puts ~8 pairs of the *same* query in every batch, so dev MNRL loss measures all-false-negatives and **rises as retrieval improves** — it is not a usable validation signal. Dev must be **deduped by query** (keep the highest-score positive). Train is left as-is; `shuffle=True` disperses same-query pairs.
The validation signal fed to `add_validation_score` is **dev nDCG@10 over the 323 deduped dev queries**, never dev loss.

**3. PAI checkpoints cannot be reopened with plain `SentenceTransformer(path)`.**
Saved keys are the wrapped names (`...main_module.weight`, `dendrite_module.layers.0.weight`, `dendrites_to_top.0`), so every base key comes back MISSING and is silently randomly initialized. **Any parameter count or eval score read that way is garbage.** If you need to load a PAI checkpoint, load it through PAI's own path, and say explicitly which you used.

**4. PAI writes its artifacts to `./<save_name>/` in the working directory** — best model, validation-score / PBScores / learning-rate / epoch-time graphs, csvs. On this box that's fine (persistent disk), but the folder must be either committed as results or explicitly gitignored. Don't let it silently accumulate untracked.

**5. `DOING_NO_SWITCH` is a verified-valid control.** A 50-step probe gave loss sequences identical to bare MiniLM (max diff 1e-6); the +1,181,568 params it adds at conversion are `dendrite_module.parent_module` template copies whose grads stay `None`. **Do not "fix" or re-verify this.** It also does not depend on which modules are perforated, so the control does not need re-running when the insertion position changes — only when the machine, data, or hyperparameters change.

**6. No fixed epoch counts.** Per Rorry: training stops itself via an early-stop function driven by the validation score inside a while-loop, with a hard cap as a safety net (currently 50). Don't hardcode `for epoch in range(N)`.

---

## Experiment protocol

**One notebook, config-driven.** Not one notebook per arm — arms drift when you edit one and forget the other, and a drifted control is a dead result. A single config cell at the top drives everything:

```python
CFG = dict(
    mode="DOING_HISTORY",        # or DOING_NO_SWITCH for the control arm
    layers=[...],                # which modules to perforate
    seed=42, lr=5e-6, batch=64, max_epochs=50,
)
RUN_NAME = "t4_on_all6"
```

Nothing downstream may hardcode a value that lives in `CFG`.

**Every run dumps `outputs/{RUN_NAME}.json`** containing, per epoch: dev nDCG@10, train loss, lr, and which epoch each restructure happened on. Plus the full `CFG`, the git commit hash, and PAI's best epoch with its **test nDCG@10, measured once after training on PAI's `best_model.pt`** (a full FEVER test pass is ~1.5 h on the T4, too slow per epoch; model selection uses dev only). A result without its config and commit recorded is not a result.

**Commit before every run**, with a message naming the configuration — `"all-6-layer MLP dendrites, lr 5e-6, seed 42"` beats `"update notebook"`. This is how we reconstruct which number came from which code.

**Long runs go in tmux.** SSH drops kill foreground processes; the whole point of this box is unattended runs.

---

## Canonical values — use these, don't invent alternatives

- Metric: `scores.test[0].ndcg_at_10`
- MTEB results repo revision: `8b3219a92973c328a8e22fadcfa821b5dc75636a`
- Datasets loaded via the `mteb/<name>` HuggingFace packages (not the split BeIR repos)
- NFCorpus run settings: seed 42, lr 5e-6, batch 64, manual training loop
- Models capped at ~125M params by the sponsor
- NFCorpus is the **debug harness** (3,633 passages, seconds per eval). FEVER is the **primary experiment dataset** — NFCorpus overfits (train loss falls while dev nDCG stays flat), which is why Rorry directed the move.

---

## Change protocol — applies to every code change, no exceptions

**One request per change.** If the ask contains two things, do the first, stop, and say what's left. Don't bundle. Don't fix something you noticed on the way. A diff that does two things can't be reverted for one of them.

**Justify every hunk in one sentence.** For each change in the diff, one sentence on why it is necessary. If you can't write that sentence, the change doesn't belong in this diff.

**Predict the behavior change in one sentence.** Before/after, concretely: "before, lr logged 0.0 on every restructure epoch; after, it stays on the original decay curve and reads 4.556e-06 at epoch 9." Not "this should fix the scheduler." If the change is expected to alter a number we report, say which number and in which direction.

**Mark your own uncertainty explicitly.** Anywhere you're not sure — an API signature you didn't verify, a PAI behavior you assumed, a side effect you haven't traced — flag it inline in the response, on that specific hunk. "I'm not certain `add_validation_score` is called before or after the restructure check; if it's after, this ordering is wrong." Blanket disclaimers at the end don't count.

---

## How to work in this repo

**Read before you write.** Open the notebook and look at how the existing arm does it before adding a new one. Check the installed package source before calling an API. The patterns here were arrived at painfully; match them.

**Say your assumptions out loud before implementing.** "I'm assuming the dendrite insertion list should also cover the attention output projections — tell me if you meant MLP only." Ten seconds of asking beats an hour of wrong results.

**Surgical diffs.** Change what was asked and nothing else. Don't reformat notebooks — the JSON diff is unreadable and it buries the real change. Don't reorder imports. Don't rename things you think are badly named. Don't refactor on the way past.

**Don't add dependencies without saying why.** The env is pinned in `requirements.txt` and shared with the Colab machine; a version drift between them makes cross-machine numbers meaningless.

**Flag it when the ask looks wrong.** If a requested change would break arm comparability, contaminate the control, or make a result unexplainable to Rorry — say so before writing the code, not after.

**When debugging, don't guess.** Read the whole traceback. Reproduce before fixing. Change one thing at a time. If a value is unexpectedly `None`, find out why rather than adding a `None` check and moving on.

**State uncertainty precisely.** "I don't know whether PAI restructures all 12 modules at once or one at a time — this affects how many restructure events to expect" is useful. "This should work" is not.