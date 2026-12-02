- Nov21 biased-P0 init variant: profile `biased_p0` + bias09 seeds; bank-only allow; `_fill.sh`/`teh.py` biased_p0 allowlists (main recovery not activated); chained seal→xfer→gate `…/submit_seal_transfer_gate_chained.sh` (`STATUS.md`).
- Oct7 rest5 annotation ledger: `analysis_2026Sep/Codex/Oct6/others/selected_participant_provenance/selected_track_ledger_rest5.json` SHA `d51410e144ab479110ad83ff469396d54d1b57497db8ef98b1c77309699bebe2` (Choice13k transfer job_314222; Hilbig/Badham target job_312024; Steyvers target job_311671; Schulz target job_311673). 14:02 ten-dataset ledger unchanged.

Local vLLM mode

- Sep25 generalization audit (CPU-only): `analysis_2026Sep/Sep20_V3/others/ablation_result_Sep25/main_ablation/generalization_audit/` (plan+CSVs+FINAL_SYNTHESIS; no method/GPU changes).
- Sep25 LOO pop rerank (CPU): `.../generalization_audit/` — early-stop supported; pop regularization not needed for late-evo gate (`LOO_POPULATION_RERANK_AUDIT.md`).
- Recent updates (Apr 2026):
  - `te_aggregate.py` (two-phase TE profile+adapt) summary:
    - Implements Phase 1 **text-profile warmup** (default on): one LLM call per participant using `prompts/Template_evo/<dataset>/text_profile/text_profile.txt` plus a token-budgeted prefix of that participant’s **train** trials; writes `participant_*/profile.txt` and `participant_*/text_profile_meta.json`. Disable with `--profile_warmup False`.
    - Implements Phase 2 participant adaptation (`--n_iterations`, default 10) starting from the run **seed** program (`--seed_path`), with the saved text profile injected into adaptation prompts when phase 1 ran.
    - There is **no** global aggregate program evolution or `run_dir/aggregate/` pool anymore.
    - Participant adaptation reuses per-participant logging/output structure and writes final run-level summaries (`participant_details_loglik.csv`, `summary.csv`).
    - Optional diagnostic prompt trials are supported via `--num_diagnostic_trials` (total count, split into bad/good by log-likelihood; recommend 10 = 5 hard + 5 easy).
    - Optional adaptation regularization is supported via `--lambda_complexity` and `--lambda_change` (both default 0.0).
    - Runtime-valid filtering is strict for loglik paths: candidates with runtime/evaluation errors are marked `runtime_valid=False` and penalized (invalid candidates can yield `-inf` loglik / low fitness).
    - Parent fallback robustness (new): when the parent pool is too small (or effectively only baseline/seed), `te_aggregate.py` now injects up to 3 extra "fallback parents" from a runtime-error bank into prompt context; each fallback parent includes a one-line runtime error summary (captured from first failing trial, last line of exception text). If no finite-quality fallback exists, it samples fallback parents randomly from the error bank.
    - Test-leakage safeguards in evolution: test trials are not used in prompts or candidate selection logic (test eval is reporting-only where applicable).
    - Output naming/location for this method uses `te_aggregate` (generated outputs and run naming), distinct from `non_strict`.
  - Fixed OpenEvolve local Gemma-2 compatibility: avoid sending `system` role in local vLLM mode to prevent `System role not supported` errors.
  - Added explicit TE generation cap `--llm_max_tokens` (default 800) and propagated it through non-strict participant flows.
  - Standardized H100 TE/OpenEvolve scripts to use tighter prompt budgets (`--max_prompt_train_trials 60`) and parent count 3.
  - Mixed-gambles split is now problem-disjoint (by `(gain, loss, cert)` signature) in TE non-strict, OpenEvolve, and Centaur paths.
  - Added prompt-side per-problem cap: `--max_prompt_trials_per_problem` (0 disables, scripts use 10) for TE non-strict and OpenEvolve.
  - OpenEvolve prompt artifacts now omit serialized per-trial history by default (`--max_history_items_per_trial 0` in H100 scripts) to reduce token pressure.
  - CPC18 valid participants were checked: all have 5 problems (no single-problem participants in current valid-id list).
  - Loglik fixes (TE + OpenEvolve):
    - Unified loglik return semantics to `P(action=1)` and aligned wording/prompts accordingly (choice13k/cpc18 held-out/mixed_gambles).
    - TE non-strict now uses dataset-specific loglik prompt folders for `cpc18` and `mixed_gambles` (instead of reusing choice13k loglik prompts).
    - OpenEvolve now injects dataset-specific loglik prompt guidance from `prompts/Template_evo/<dataset>/non_strict/loglik/` into generation-time system guidance.
    - Updated TE and OpenEvolve cluster scripts to use renewed loglik seeds:
      - `persona_code_example/cpc18/prospect_theory.py`
      - `persona_code_example/mixed_gambles/prospect_theory.py`
  - Best-program reporting fix (TE + OpenEvolve, Apr 28, 2026):
    - Final reporting now uses a single pool-best program selected by train fitness after the last iteration/pool update.
    - `train_loglik` and `test_loglik` in participant/loglik CSVs are paired values from that same best program (no mixed-program pairing).
    - Per-participant best-program artifact is saved with origin in filename (e.g., `best_program_fr_iterX_candY.py`).
    - Result naming is metric-agnostic (`overall_best_train` / `overall_best_test`).
    - In `fitness_metric=loglik` mode, per-iteration test loglik is evaluated only for the updated-pool best program, and W&B curves use those pool-best paired metrics.
  - `utils/adhoc_fix_report.py` is for legacy runs before 2026-04-28 (use only for pre-fix experiments).

- Recent updates (May 2026, `te_aggregate.py`):
  - **Text-profile warmup vs phase 2:** `--profile_warmup True|False` (default **True**). Phase 1 only builds per-participant text profiles; phase 2 always adapts from the **seed** program. Removed: global aggregate evolution, elite pool over pooled trials, `aggregate/best_aggregate_program.py`, and `--aggregate_iterations`.
  - **Hard-participant early stop vs reporting:** **`--early_stop True|False`** (default **False**). When **True**, phase-2 adaptation can **break** the loop when best train loglik stays below **`--hard_participant_train_loglik_threshold`** after **`--hard_participant_warmup_iters`**. When **False**, the run finishes all **`--n_iterations`**, and final CSV / `results.json` metrics come from the **best program after the last iteration** (`elite_parents[0]`). To **continue** iterations after early stop fires but **report** metrics from the first stop, use **`--debug_continue_after_early_stop`** (freezes final reporting to the early-stop snapshot while the loop keeps going for logs). Same flags exist in **`te_dr.py`**.
  - **`debug_continue_after_early_stop` wiring:** `run_evolution` now accepts this keyword (fixes `TypeError` when `main()` passed it). On first early stop, optional snapshot fields support the frozen-reporting path above.
  - **Parent selection:** `--sample_parents` is **on by default** (`BooleanOptionalAction`; disable with `--no-sample_parents`). When on, each iteration draws `min(sample_size, len(elite))` parents **uniformly at random without replacement** from the trimmed elite pool (not “top‑k by fitness”). When off, behavior matches the old rule: first `sample_size` programs after sorting by fitness. RNG uses `--split_seed` + iteration index (and participant id where applicable). **Not applied** to `gridworld_ensemble` member pools.
  - **Elite pool cap:** `--elite_pool_size N` (optional). If omitted, cap remains `max(2 * sample_size, 20)` as before. If set, keep the top `max(1, N)` programs after sorting. Smaller pools concentrate sampling mass; larger pools increase diversity under `--sample_parents`.

- Recent updates (May 2026, analysis + baseline tooling):
  - **Choices13k proposal plotting (`analysis/code/choices13k/proposal_graph.py`):** streamlined to proposal-focused outputs with clearer labels and cleaner defaults; includes delta-from-Centaur and grouped score views plus optional PDF export via `--save_pdf`.
  - **Participant reward-space map (`analysis/code/choices13k/participant_ev_risk_map.py`):** current plot uses `ΔPositiveReward` (x) and `ΔNegativeReward` (y), overlays both train+test trials, and renders a single-panel red/green `Predicted P(B)` map with participant-specific switching via `--participant_id`.
  - **Participant split/data utilities:** train/test trial JSONs for participants are maintained under `analysis/data/choices13k/` (e.g., `participant_2_train_trials.json`, `participant_2_test_trials.json`), with helper extraction script `analysis/code/choices13k/extract_participant_split.py`.
  - **Evidence artifacts:** added `analysis/code/choices13k/participant_evidence_table.py` (figure/table summary) and `analysis/code/choices13k/participant_evidence_csv.py` (raw CSV export) for proposal-ready behavioral evidence.
  - **Centaur baseline logging (`baseline_methods/Centaur.py`):** evaluation now supports test-only reporting for choice13k/cpc18/mixed_gambles workflows and writes per-trial predictions vs actual actions to `run_dir/log/predictions_vs_actual.csv`.

- Start your local server (example): `vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000`.
- Run with the new mode switch to route LLM calls externally:  
  `python plot_and_eval.py --baseline_model ROTE --mode local --model_name Qwen/Qwen2.5-7B-Instruct --llm_server_url http://localhost:8000/v1 --llm_api_key EMPTY`
- When `--mode local` is set, no models are loaded in-process; all prompts go to the OpenAI-compatible vLLM server. Default mode preserves the original in-process behavior.

OpenEvolve (Choice13k, TE/Centaur-compatible participants)

- Main runner: `baseline_methods/openevolve.py`.
- Uses the same participant selection source and semantics as TE/Centaur (`datasets/choice13k/valid_participant_ids.json` with `--participant_scope single|range|all`, ordinals for `range`).
- Supports the same split controls (`--split_mode within_participant|across_participants`, `--split_ratio`, `--split_seed`).
- Default output dir: `generated_outputs/choice13k/openevolve/run_YYMMDD_HHMMSS/` with CSVs (`participants_summary.csv`, `participant_details_loglik.csv`, `summary_loglik.csv`) and per-participant OpenEvolve artifacts.
- Command logging: writes `run_dir/log/command.txt`.
- Failure policy is explicit: evaluator prints `[FATAL]` + traceback and returns `fatal_failure=1.0`; runner raises by default (unless `--allow_failure`).
- Example run (matches Centaur/TE participant setting for ordinals 0..9):
  `python baseline_methods/openevolve.py --dataset choice13k --seed_path persona_code_example/choice13k/prospect_theory.py --n_iterations 100 --n_candidates 10 --model_name Qwen/Qwen2.5-7B-Instruct --mode local --llm_server_url http://localhost:8000/v1 --llm_api_key EMPTY --fitness_metric loglik --participant_scope range --range_start_ordinal 0 --range_end_ordinal 9 --split_mode within_participant --split_ratio 0.9 --split_seed 0`

Wandb logging

- Enabled by default; disable with `--no_log True`.
- Logs the same metrics written to CSV (accuracy, first_step_accuracy, accuracy_after_flip, timing, program_length, num_hypothesis, epoch, model/llm_model, mode).

Choice13k (MindAsCode)

- Run: `python plot_and_eval.py --dataset choice13k --baseline_model ROTE --bootstrap --n_hypothesis 10 --mode local`
- Behavior mirrors gridworld MindAsCode: programs are generated, saved to `generated_outputs/choice13k/participant_x/`, executed on train/test splits, and metrics are logged per participant. Gridworld flow is unchanged.
- Prompt modes: `--prompt_mode strict` uses parametrized program prompts; `--prompt_mode non_strict` (default) uses standard prompts.
- Iteration structure: Outer loop processes participants sequentially (0 to num_agents_to_sample-1). Inner loop runs `num_epochs` independent bootstrap iterations per participant (each epoch generates fresh programs and evaluates independently, like different random seeds).

Gridworld evaluation modes

- Loop mode: `--loop_mode random` (default) randomly samples problem configs and agent types per epoch. `--loop_mode sequential` systematically evaluates all (num_blocks, num_walls) combinations (3-7 blocks × 1-4 walls = 20 configs) sequentially.
- Sequential mode: Each epoch uses a different problem config. The number of agent types evaluated per epoch is controlled by `--num_agents_to_sample` (default: 1). With `--num_agents_to_sample=1`, each epoch evaluates agent type 0 for that problem config. With `--num_agents_to_sample=10`, each epoch evaluates all 10 agent types for that problem config. CSV saved to experiment folder (`generated_outputs/gridworld/run_XXX/results.csv`) with `num_blocks` and `num_walls` columns. Best programs tracked per agent type in `epoch_X/epoch_X_agent_types.json` (saved inside each epoch directory). When multiple agents are evaluated, the JSON includes information for all agent types.
- Random mode: Each epoch randomly samples a problem config and agent type(s). The number of agent types per epoch is controlled by `--num_agents_to_sample` (default: 1). CSV saved to fixed location `results/ROTE/...`.

Template Evolution

- Iterative evolution loop over executable Choice13k, Gridworld, and CPC18 Track II programs, combining ROTE's program-based modeling with evo's evolutionary control flow.
- Files: `Template_evo.py` (strict mode - parameter-only evolution), `Template_evo_non_strict.py` (non-strict mode - full program evolution), and `Template_evo_exp_para.py` (except-parameters mode - full program evolution with parameter preservation).
- Recent non-strict Choice13k updates:
  - `--fitness_metric {accuracy,loglik}` enables train log-likelihood as an optional fitness (higher is better), while accuracy is still computed and logged for debugging/plots.
  - Choice model output is now strict probability semantics for Choice13k: `choose(problem, history)` must return a Python `float` in `[0,1]` (invalid outputs fail explicitly).
  - New split controls: `--split_mode {within_participant,across_participants}`, `--split_ratio` (train ratio), `--split_seed`.
  - `across_participants` mode (Choice13k only) splits selected participants into train/test groups and uses all trials per group; artifacts are simplified to `seed_program.py`, `iterations/`, `iterations.csv`, and `summary.csv`.
  - `--max_prompt_train_trials` (default very large): if there are more train trials than this cap, `Template_evo_non_strict.py` **randomly subsamples** that many trials **only for the LLM generation prompt** (seed aligned with `--split_seed`). **Evaluation still uses the full train/test trial lists.** Use `--max_prompt_train_trials 0` to disable capping (full train set in every prompt; large `across_participants` runs can exceed model context). Subsampling changes which trials appear and their order in the prompt; each trial’s own `history` field is unchanged.

Choice13k:
- Run: `python Template_evo.py --dataset choice13k --participant_id 0 --n_iterations 5 --n_candidates 10 --mode local --model_name Qwen/Qwen2.5-7B-Instruct`
- Multiple participants: Use `--num_agents_to_sample N` (without `--participant_id`) to process participants 0 to N-1 sequentially. Wandb metrics use participant-specific keys (e.g., `p0_train_accuracy`, `p1_test_accuracy`).
- Process: Starts from seed program (`persona_code_example/vanilla.py`), generates 10 candidate variants per iteration using LLM, evaluates each on Choice13k train/test splits (fixed 80:20), reports performance, and uses best performers as parents for next generation. Results saved to `generated_outputs/choice13k_ROTE_evo/run_TIMESTAMP/participant_X/`.
- Output structure: Seed program saved once in experiment folder (`run_TIMESTAMP/seed_program.py`). Each participant folder contains `results.json` (baseline + overall best train/test accuracies with program IDs) and `iteration_X/metrics.json` (per-iteration results with program IDs). `participants_summary.csv` in experiment folder tracks all participants' best train/test accuracies (updated after each participant).
- Wandb logging: Enabled by default (project "ROTE_evo"), logs iteration metrics with participant prefixes (e.g., `p0_train_accuracy`, `p0_test_accuracy`, `p0_n_valid`). Disable with `--no_log`. Metrics are also saved locally to `wandb_metrics.jsonl` in each participant's output directory.
- Standalone implementation: Reimplements ROTE-style program generation and evaluation logic without direct imports from ROTE/evo modules.
- Train/test split: Fixed 80:20 split (first 80% train, last 20% test), preserving temporal order.
- Elite parent selection (`--sample_size`, default: 10, Template_evo_non_strict and Template_evo_exp_para only): Controls how many parent programs are used to generate each child. See Gridworld section for details.
- Except-parameters mode (`Template_evo_exp_para.py`): Full program code evolution while preserving all parameter values from the seed program. Parameters are extracted from the seed program's "# Parameters" section and injected back into all generated variants. This allows exploring different program structures and logic while keeping parameter values fixed. Example: `python Template_evo_exp_para.py --dataset choice13k --participant_id 0 --n_iterations 5 --n_candidates 10 --mode local --model_name Qwen/Qwen2.5-7B-Instruct`. Results saved to `generated_outputs/choice13k_ROTE_evo_exp_para/run_TIMESTAMP/participant_X/`.

Gridworld:
- Run: `python Template_evo.py --dataset gridworld --seed_path persona_code_example/gridworld/block3wall1.py --data_path data --loop_mode sequential --num_agents_to_sample 1 --num_epochs 1 --num_blocks 3 --num_walls 1 --agent_id 0 --n_iterations 100 --n_candidates 10`
- Auto-detection: If `--seed_path` is not provided, Template_evo automatically finds template programs in `persona_code_example/gridworld/num_blocks{num_blocks}_num_walls{num_walls}/` based on the agent_id. This works seamlessly with programs collected from ROTE output using `utils/collect_template_program.py`.
- Evaluation: Uses the same evaluation logic as ROTE (`eval_fsm_bootstrap` from `plot_and_eval.py`). Uses `make_dataloader` for consistent data loading, ground truth observations from data (not simulated), and exact action extraction/comparison matching ROTE's logic.
- Strict mode (`Template_evo.py`): Parameter-only evolution (even if template has no parameters, keeps definition consistent). For Gridworld, this means the LLM is prompted to generate parameter values, but the program structure remains fixed.
- Non-strict mode (`Template_evo_non_strict.py`): Full program code evolution. Generates entirely new program implementations, not just parameter tuning.
- Non-strict participant scope (choice13k / cpc18 / mixed_gambles):
  - `--participant_scope single` (default): use raw id via `--single_participant_id`.
  - `--participant_scope range`: use `--range_start_ordinal` / `--range_end_ordinal` (inclusive), where ordinals index into `datasets/*/valid_participant_ids.json`.
  - `--participant_scope all`: run all valid ids from JSON; optional cap via `--all_max_participants` (first N).
  - `--filter_mixed_gambles` is optional (default off). When enabled, mixed-gambles ordinals resolve against `datasets/mixed_gambles/valid_participant_ids_gain_loss.json`; otherwise they use `datasets/mixed_gambles/valid_participant_ids.json`.
  - Legacy participant-selection flags (`--participant_id`, `--all_data`) were replaced in non-strict mode by the scope-based API above.
- Except-parameters mode (`Template_evo_exp_para.py`): Full program code evolution while preserving all parameter values from the seed program. Parameters are extracted from the seed program and injected back into all generated variants. This allows exploring different program structures and logic while keeping parameter values fixed. Example: `python Template_evo_exp_para.py --dataset gridworld --num_blocks 3 --num_walls 1 --agent_id 0 --n_iterations 100 --n_candidates 10 --mode local --model_name Qwen/Qwen2.5-7B-Instruct`. Results saved to `generated_outputs/gridworld_ROTE_evo_exp_para/run_TIMESTAMP/agent_{agent_id}/`.
- Single problem config (multiple agent types): When `--num_blocks` and `--num_walls` are provided without `--loop_mode sequential`, you can process multiple agent types for that single problem config. Use `--num_agents_to_sample N` to process agent types 0 to N-1. Example: `python Template_evo_non_strict.py --dataset gridworld --num_blocks 3 --num_walls 1 --num_agents_to_sample 10 --n_iterations 100` will process all 10 agent types for the (3 blocks, 1 wall) problem config. Wandb metrics use agent-specific keys (e.g., `a0_train_accuracy`, `a1_train_accuracy`, etc.). Results saved to `generated_outputs/gridworld_ROTE_evo_non_strict/run_TIMESTAMP/agent_{agent_id}/`.
- Sequential mode (`--loop_mode sequential`): Evaluates multiple problem configs sequentially. Each epoch uses a different (num_blocks, num_walls) combination. With `--num_agents_to_sample 10`, each epoch processes all 10 agent types for that problem config. Results saved to `generated_outputs/gridworld_ROTE_evo/run_TIMESTAMP/epoch_X/agent_{agent_id}/` where X is the epoch (problem config) number.
- Wandb logging: Uses agent-specific keys (`a0_train_accuracy`, `a1_train_accuracy`, etc.) when processing multiple agent types, or Gridworld-specific keys (`gw_train_accuracy`, `gw_test_accuracy`) for single agent runs. Metrics are also saved locally to `wandb_metrics.jsonl` in each agent's output directory. Run names include dataset prefix (e.g., `gridworld_non_strict_TIMESTAMP` or `choice13k_non_strict_TIMESTAMP`).
- Elite parent selection (`--sample_size`, default: 10, Template_evo_non_strict and Template_evo_exp_para only): Controls how many parent programs are used to generate each child. These modes maintain an elite set of top-performing programs across all iterations (sorted by train accuracy). Each iteration selects `sample_size` parents from this elite set (always including the best parent first) and passes them to the LLM, which generates variants combining ideas from multiple parents. This helps prevent regression by maintaining diversity and ensuring the best programs are always available as parents. The elite set keeps the top `max(sample_size * 2, 20)` programs to maintain diversity. All valid candidates from each iteration are added to the elite set, which is then sorted and trimmed to the top performers. When `sample_size=1`, only the best parent is used (backward compatible behavior).
- **Gridworld ROTE code setting** (non-strict, non-sequential only): When `--dataset gridworld` and `--loop_mode` is not `sequential`, evaluation follows the official ROTE code protocol (reference: `plot_and_eval.py`, `baselines/gridROTE.py`). **Per episode**: (1) One trajectory is sampled from the test split (`make_dataloader(..., training=False)`). (2) Prefix = exactly first 20 steps (fixed; `gridworld_prefix_to_text` serializes this). (3) K initial candidates are generated **inside the episode loop**, conditioned on this episode’s prefix; the prompt includes the serialized prefix trajectory. (4) Each candidate is evolved for N iterations; **evolution fitness uses only prefix accuracy** (train_acc on first 20 steps). Parent selection and candidate ranking use train_acc only; **test_acc is never** in LLM prompts, parent selection, or ranking (test_acc may be computed and logged only). (5) **All evolution prompts** include the serialized prefix trajectory, current parent code, prefix accuracy (X / 20), and optional mismatch summary. (6) **Ensemble weights** use **raw prefix correct counts** only: `prefix_score_i` = number of correct predicted actions on the first 20 steps (integer); `weights = softmax(prefix_scores)` with `score = np.array(prefix_scores)`, `weights = np.exp(score - score.max()) / sum(...)`. Do not use train_acc or any normalized metric for weighting. Weights are frozen before predicting future steps. (7) Ensemble is evaluated on future steps with teacher-forced GT states. **Output**: `run_TIMESTAMP/episodes_summary.csv`, `episode_i/meta.json`, `episode_i/candidate_j/iteration_t/parents/parent_<t>.py`, `episode_i/ensemble/weights.json`. **CLI**: `--num_episodes` (default 10), `--num_blocks`, `--num_walls`, `--agent_id` (default 0). Overall metric: mean `episode_test_acc` (ensemble) over episodes.

Gridworld ensemble (ablation, ROTE-aligned):
- `--dataset gridworld_ensemble`: Same data and evolution logic as gridworld. K = `--sample_size` programs evolved in parallel (separate elite pools, no cross-breeding). **Hypothesis selection**: first K programs by fitness (order preserved); optional `--top_k` (0 = use all): if `top_k > 0` and `< K`, keep top_k by weight and renormalize. **Weights**: score_h = number of correct predictions on first 20 steps (init 1e-6); `scores = scores - max(scores)`, `weights = exp(scores) / sum(exp(scores))` (no epsilon in normalization). **Test aggregation**: weighted one-hot — for each future step, `pi[action] += weight` per program; **tie-aware accuracy**: if `pi[gt] == max(pi)`, add `1/num_max`. **Teacher-forced**: future-step observations from dataset states (no env.step). Per-iteration logging: `a{agent_id}_test_accuracy`, `a{agent_id}_best_program_id`. Same CLI as gridworld. Example: `python Template_evo_non_strict.py --dataset gridworld_ensemble --num_blocks 3 --num_walls 1 --agent_id 0 --sample_size 3 --n_iterations 5 --n_candidates 10`. Output: `generated_outputs/gridworld_ensemble/non_strict/run_TIMESTAMP/agent_{id}/`.

CPC18 Track II (Individual Behavior):
- Run: `python Template_evo.py --dataset cpc18 --participant_id 0 --seed_path persona_code_example/cpc18/hard.py --data_path datasets/cpc18 --n_iterations 100 --n_candidates 10 --mode local --model_name Qwen/Qwen2.5-7B-Instruct`
- Dataset: CPC18 Track II focuses on individual-level modeling. All predictions are conditioned on a single participant. Problems used in testing are familiar (already observed during training). The task is prediction/completion, not generalization to new problems.
- Data sources: Training uses `datasets/cpc18/raw-comp-set-data-Track-2.csv` (trial-level with real actions/feedback). Testing uses `datasets/cpc18/Data-to-predict-Track-2.csv` (block-level B-choice rates for MSE computation). Default data path is `datasets/cpc18` if `--data_path` is not specified.
- Template program: Uses `persona_code_example/cpc18/hard.py` by default. The template implements `choose(problem, history)` where `problem` contains CPC18 parameters (Ha, pHa, La, LotShapeA, LotNumA, Hb, pHb, Lb, LotShapeB, LotNumB, Amb, Corr) and `history` is a list of previous actions and feedback.
- Evaluation metrics: Reports both trial-level accuracy (auxiliary metric, same as Choice13k) and block-level MSE (official CPC18 metric). MSE is computed as `100 * mean((predicted_block_rate - observed_block_rate)^2)` averaged over all 5 blocks and all problems, matching the baseline implementation exactly.
- Train/test split: **NO artificial split** - uses ALL trials from `raw-comp-set-data-Track-2.csv` for both training (parameter evolution) and testing (predictions). This matches the official CPC18 Track II protocol. Block-level MSE is computed against observed rates from `Data-to-predict-Track-2.csv`. History is built sequentially as in Choice13k (accumulating actions and feedback).
- LLM guidance: For CPC18, the LLM receives both training accuracy and training MSE metrics to guide parameter/program evolution. This exposes the accuracy-MSE misalignment, allowing the LLM to search for parameters that reduce MSE while maintaining reasonable accuracy. Parent selection still uses training accuracy (not MSE) to maintain evolution stability.
- Modes: All three Template Evolution modes are supported: strict (`Template_evo.py` - parameter-only), non-strict (`Template_evo_non_strict.py` - full code evolution), and except-parameters (`Template_evo_exp_para.py` - full code evolution with parameter preservation). Default seed path is `persona_code_example/cpc18/hard.py` for all modes.
- Output structure: Results saved to `generated_outputs/cpc18_ROTE_evo/run_TIMESTAMP/participant_X/` (or `cpc18_ROTE_evo_non_strict`/`cpc18_ROTE_evo_exp_para` for other modes). Wandb metrics use participant-specific keys (e.g., `p0_train_accuracy`, `p0_train_mse`, `p0_test_accuracy`, `p0_test_mse`). Run names include dataset prefix (e.g., `cpc18_strict_TIMESTAMP` or `cpc18_non_strict_TIMESTAMP`). Metrics are also saved locally to `wandb_metrics.jsonl`.
- Individual-level modeling: Start with `participant_id=0`. Do NOT aggregate across participants. Each participant's data is processed independently.

Mixed Gambles:
- Dataset: `--dataset mixed_gambles`. CSV at `datasets/mixed_gambles/data_all_2021-01-08.csv`. Rows filtered by `subject == participant_id`. Each row is one independent trial (no temporal dependence; history always empty).
- Trial format (choice13k-compatible): Option A = gamble `rewards [gain, loss]`, `probs [0.5, 0.5]`; Option B = certain `rewards [cert]`, `probs [1.0]`.
- Raw CSV encoding: `took_gamble` with `1` = chose the gamble, `0` = chose the certain option.
- TE mixed-gambles trial `action` after conversion: `action = 1 - took_gamble`, so `0` = `gamble_A` (accept the gamble), `1` = `gamble_B` (certain / reject the gamble). This matches the general TE option index (`0` = Option A, `1` = Option B).
- Fixed 80/20 train/test split (reproducible shuffle, RNG seed 42), not raw row order.
- Strict mode (`Template_evo.py`): Parameter-only evolution. Prompts from `prompts/Template_evo/mixed_gambles/strict/`. Default seed: `persona_code_example/hard_Qwen.py`. Run: `python Template_evo.py --dataset mixed_gambles --participant_id 101`.
- Non-strict mode (`Template_evo_non_strict.py`): Full program evolution. Prompts from `prompts/Template_evo/mixed_gambles/non_strict/`. Default seed: `persona_code_example/hard_Qwen.py`. Output: `generated_outputs/mixed_gambles/non_strict/run_TIMESTAMP/participant_{id}/`.

`--participant_scope all` mode (Template_evo_non_strict.py):
- Supported datasets: `choice13k`, `cpc18`, `mixed_gambles`.
- Startup prints one line indicating scope=all and total participants from precomputed valid-id JSON.
- Output is compact and updated after each participant: only `seed_program.py`, `participants_details.csv`, and `summary.csv` are kept in the run folder (no per-participant `iteration_*`, candidate code, or `results.json` artifacts).
- `participants_details.csv` schema: `participant_id, train_fitness, test_fitness, total_runtime, seed_program_train_fitness, seed_program_test_fitness`.
- `summary.csv` schema: `num_of_participants, avg_train_fitness, avg_test_fitness` (single row).
- Wandb in scope=all logs only two participant metrics: `pX_train_fitness` and `pX_test_fitness`.
- Optional cap for scope=all: `--all_max_participants N` (first N valid ids in JSON order).

Collecting ROTE programs for Template_evo:
- After running ROTE on gridworld, use `python utils/collect_template_program.py --exp_folder generated_outputs/gridworld/run_XXX --epoch 0` to extract best programs from ROTE output.
- This organizes programs by problem config (num_blocks, num_walls) in `persona_code_example/gridworld/num_blocksX_num_wallsY/` with names like `block_cycle_agent0.py`.
- Agent IDs map to hand-designed programs alphabetically: agent_id 0 = block_cycle.txt, agent_id 1 = clockwise_patrol.txt, etc.
- Once collected, Template_evo can auto-detect these programs when `--seed_path` is not provided.

Extracting best accuracies from old runs: For experiments without `participants_summary.csv`, use `python utils/extract_best_accuracies.py <run_dir>` to extract best train/test accuracies per participant from iteration metrics. Outputs CSV to `run_dir/participants_summary.csv`. Use `--include_program_ids` to see which iteration/candidate had best results.

---

## Recent updates (append-only, May 2026 — `te_aggregate.py` and related)

- **Phase 1 is text-profile warmup, not aggregate code evolution.** Global aggregate iterations, pooled elite selection, `run_dir/aggregate/`, and `--aggregate_iterations` are removed. Phase 1 runs **one LLM call per participant** using `prompts/Template_evo/<dataset>/text_profile/text_profile.txt`, appends a token-budgeted prefix of that participant’s **train** trials, and writes `participant_<id>/profile.txt` plus `participant_<id>/text_profile_meta.json`. Phase 2 always adapts from the run **seed** program (`--seed_path`); when a profile exists, it is injected into adaptation prompts (optional `participant_text_profile` block plus the usual “modify seed minimally” instructions).

- **`--profile_warmup` takes `True` or `False` explicitly** (e.g. `--profile_warmup False` to skip phase 1). Default is `True`. There is no `--no-profile_warmup` flag.

- **CPC18 text-profile trial budget.** For `dataset=cpc18`, serialized **trials only** are capped at approximately **6000 tokens** (`_TEXT_PROFILE_CPC18_MAX_TRIAL_BLOCK_TOKENS`); the profile template and trials header stay full. Other datasets still cap the **entire** user message at the previous ~10k approximate-token budget. Logs and `text_profile_meta.json` can record `max_trial_block_tokens_approx` for CPC18. Token counts remain a **heuristic** (~4 characters per token); real server token counts can be higher, so very long templates plus `max_tokens` for the profile reply can still hit provider context limits.

- **RBU selection score (default).** With **`--use_rbu True`** (default), the run first writes **`{run_dir}/instruction.txt`** from `prompts/Template_evo/{dataset}/text_profile/prepare_instruction.txt` (one LLM call). Before phase 2, a **single combined** structure-scoring LLM call builds a prompt from **`use_instruction.txt` + `instruction.txt` + training trials for all selected participants** (symmetric trial cap per participant if the estimated prompt size would exceed **`--structure_prompt_max_tokens`**; token estimate uses tiktoken `cl100k_base` when available, otherwise `ceil(len(text)/3.5)`). Raw model output is saved to **`analysis/Structure_score_all.txt`**; **`utils.rbu.parse_all_participant_structure_scores`** reads one JSON object keyed by **`participant_<id>`** with an **`evidence`** map of numeric scores; **S** is the **mean** of those values (each clipped to **[0,1]**); a JSON **`structure_score`** field is ignored. **RBU = clip01(BIR − w·S)** with **`--structure_weight`** as **w** (default **0.5**; alias **`--rbu_structure_weight`**). `_compute_selection_score` uses `selection_score = train_loglik - λ * (RBU ** 2) * confidence_penalty` with **`--uncertainty_lambda`** default **`30.0`** (alias **`--rbu_lambda`**). Run-level diagnostics are written once to **`analysis/behavioral_inconsistency_rate.csv`** (includes **`BIR`**, **`behavioral_inconsistency_rate`**, **`rbu`**, **`structure_score`**, etc.; numeric rounding on write). Parsed evidence components remain in **`results.json`** / participant summaries as **`structure_components`** when RBU is enabled. Scalar RBU/BIR/structure fields are **not** sent to Weights & Biases as separate series (only `selection_score`, `confidence_penalty`, and related fitness metrics are logged there).

- **`--use_rbu False` (ablation).** Skips structure-score LLM steps; phase 2 uses **BIR** as the regularization rate in the same squared formula with **`--uncertainty_lambda`** (alias **`--rbu_lambda`**).

- **Adaptation prompt wording vs RBU.** If the **regularization rate** (RBU when `--use_rbu True`, else BIR) is strictly below **`--uncertainty_threshold`** (default **0.6**; alias **`--rbu_threshold`**), phase-2 **extra** instructions omit score/confidence wording; otherwise the full regularization explanation (RBU- or BIR-worded depending on `--use_rbu`) and the note about avoiding unjustified extreme probabilities are kept.

- **Optional overrides:** `--prepare_instruction_path` and `--use_instruction_path` override the default `Template_evo/{dataset}/text_profile/{prepare_instruction,use_instruction}.txt` paths. Parsing helpers live in **`utils/rbu.py`** (`extract_first_json_object`, `count_tokens_approx`, `parse_all_participant_structure_scores`, `parse_structure_score` for single-object payloads, `compute_rbu`); parse failures surface as run-stopping errors (no silent fallbacks for **S**).

---

## Summary (end of `AGENT.md`)

This section is a **short orientation** for anyone (human or agent) touching MindAsCode; the sections above remain the detailed reference.

- **`te_aggregate.py` (choice13k / cpc18 / mixed_gambles):** Two-phase runs: optional **text-profile warmup** (per participant, `participant_<id>/profile.txt`), then **per-participant adaptation** from the run seed program with held-out loglik, CSV summaries under the run root, and optional W&B. There is **no** cross-participant aggregate evolution directory.

- **`teh.py` (Psych-101 TEH):** Per-participant loglik evolution on numbered Psych-101 aliases + optional **`--global_phase`**; see **`### Latest updates (teh.py — TEH, May 2026)`** above.

- **`teh_transfer.py` (cross-task transfer):** Multi-dataset population global evolution + leave-one-out transfer from other datasets’ best programs; config **`configs/teh_transfer.yaml`**; outputs under **`generated_outputs_transfer/teh_transfer/`**. See **`### teh_transfer.py`** above.

- **`te_dr.py` (Choice13k focus):** Single-phase **data-driven** evolution with train/val/test by **problem block**, default loglik prompts from **`prompts/te_data_driven/evolution/choices13k.txt`**, default run root **`generated_outputs/choice13k/te_dr/run_*`**. See the **`### te_dr.py`** subsection below for CLI constraints and behavior.

- **RBU vs BIR:** With **`--use_rbu True`** (default), the run uses **one** dataset instruction file, **one** combined structure-scoring response in **`analysis/Structure_score_all.txt`**, and per-participant **RBU** in selection and adaptation prompts. With **`--use_rbu False`**, structure scoring is skipped and **BIR** substitutes in the same regularization slot. Primary flags: **`--uncertainty_lambda`**, **`--uncertainty_threshold`**, **`--structure_weight`**, **`--structure_prompt_max_tokens`**, **`--prepare_instruction_path`**, **`--use_instruction_path`** (aliases **`--rbu_lambda`**, **`--rbu_threshold`**, **`--rbu_structure_weight`** still work).

- **Template evolution family:** `Template_evo.py` (strict), `Template_evo_non_strict.py`, `Template_evo_exp_para.py` cover choice13k, gridworld, CPC18, and mixed gambles with dataset-specific prompts and split controls (`--split_mode`, `--split_ratio`, `--split_seed`, participant scope via **`datasets/*/valid_participant_ids.json`**).

- **Baselines and analysis:** OpenEvolve (`baseline_methods/openevolve.py`), Centaur (`baseline_methods/Centaur.py`), ROTE-style evaluation via **`plot_and_eval.py`**, and choice13k analysis utilities under **`analysis/code/choices13k/`** (see bullets above for paths and behaviors).

- **Local LLMs:** **`--mode local`** routes generation to an OpenAI-compatible server (e.g. vLLM); no in-process model load for that path.

### Latest updates (te_aggregate / choice13k)

- **`--phase_option {all,score,evolution}`** (choice13k, `within_participant` only; not with `participant_scope=all`). **`all`** — unchanged full pipeline (BIR, structure-score LLM, evolution). **`score`** — scoring only; writes **`analysis/behavioral_inconsistency_rate.csv`** then exits. **`evolution`** — skips scoring LLMs; **recomputes BIR** on the current train split; with **`--use_rbu True`** reads structure JSON from **`--structure_path`** (typically a prior run’s **`analysis/Structure_score_all.txt`**), copies it into the new run’s **`analysis/`**, **recomputes RBU** with this run’s **`--structure_weight`** (and related args), writes **`behavioral_inconsistency_rate.csv`**, then runs phase-2 evolution.

- **CLI renames (backward-compatible aliases kept):** **`--uncertainty_lambda`** / **`--uncertainty_threshold`** / **`--structure_weight`** replace the old `rbu_*` names for the regularization rate and structure multiplier **w** in **RBU = clip(BIR − w·S)**.

- **Structure-score JSON** (`utils/rbu.py`): **`S`** is the **mean** of numeric values under each participant’s **`evidence`** object (values clipped to **[0,1]**); a top-level **`structure_score`** field in model JSON is **ignored** if present.

- **`analysis/behavioral_inconsistency_rate.csv`:** includes a **`BIR`** column; numeric cells are **rounded to two decimals** on write.

- **Adaptation prompts:** when **`num_diagnostic_trials`** builds diagnostic trial text, a short **Note** clarifies that those trials are illustrative only and must not be treated as behavioral labels.

### `te_dr.py` (data-driven Choice13k evolution)

- **Role:** Companion to `te_aggregate.py`, but **not** two-phase profile + adaptation. For Choice13k it runs **single-phase** full-program evolution with **train / validation / test** defined by **problem blocks**: `--split_ratio` is the **train fraction** of blocks; the remaining blocks are split evenly into validation and test. Per-trial `history` stays **within the same block** only. There is **no** `--data_driven_mode` CLI flag; the main Choice13k path turns on data-driven behavior inside `main()` when running the standard evolution loop.

- **Requirements (Choice13k main path):** `--dataset choice13k`, **`--fitness_metric loglik`**, and **`--split_mode within_participant`**. The script prints an error and exits if these are wrong. **`--split_mode across_participants`** is only supported for a separate pooled-trial experiment branch (not the per-participant data-driven loop above).

- **Participant selection:** Same JSON ordering as other TE tools: **`--participant_scope single|range|ordinals|all`** with **`--single_participant_id`**, **`--range_start_ordinal` / `--range_end_ordinal`**, **`--ordinals`** (space-separated 0-based indices into `datasets/choice13k/valid_participant_ids.json`, not raw ids), or **`--all_max_participants`** with `all`. **`--filter_mixed_gambles`** applies to mixed_gambles only.

- **Evolution objective:** Parents are ranked by **train** log-likelihood (selection). Candidates are still evaluated on **train and validation** log-likelihood where wired; generation uses **`prompts/te_data_driven/evolution/choices13k.txt`** and can include up to **`--max_prompt_val`** serialized **validation trials** in the prompt, plus **parent `train_loglik` / `val_loglik` on the same line** when validation scores exist.

- **Outputs:** If **`--output_dir`** is omitted, auto runs go under **`generated_outputs/choice13k/te_dr/run_YYMMDD_HHMMSS/`** (per-participant folders `participant_<id>/` when processing multiple participants). Range/ordinals multi-participant runs can also write aggregate **`participants_summary.csv`**, **`participant_details_loglik.csv`**, and **`summary_loglik.csv`** under that run root. **`participant_scope=all`** uses the same compact CSV-only layout as Template non-strict (no heavy per-participant artifact tree).

- **Early stop flags:** **`--early_stop True|False`** (default **`False`**) and **`--debug_continue_after_early_stop`** are passed into `run_evolution`. The hard-participant early-stop **break** only runs when **`adaptation_mode=True`** inside `run_evolution` (e.g. the embedded **`_te_aggregate_run_evolution_stage`** / phase-2 adaptation path). The main Choice13k **data-driven** loops call `run_evolution` with **`adaptation_mode=False`**, so **`--early_stop` does not change behavior** on those paths. Thresholds: **`--hard_participant_train_loglik_threshold`**, **`--hard_participant_warmup_iters`**.

- **Other datasets:** `te_dr.py` still supports **gridworld**, **gridworld_ensemble**, **cpc18**, and **mixed_gambles** entry points similar to other TE runners; the **data-driven block-split Choice13k** behavior above is the distinguishing feature.

### Latest updates (`Template_evo_non_strict.py`, May 2026 — prior commits summary)

Short changelog of committed non-strict work (choice13k / cpc18 / mixed_gambles).

- **Parallel runs:** **`--parallel_participants`** (default **True**; **`--no-parallel_participants`** to disable) — nested pool: `participant_workers = max(1, max_workers // n_candidates)`; each participant still runs **`n_candidates`** candidate LLM workers. Experiment-level CSVs are written on the main thread only (lock); per-participant trees stay under **`participant_<id>/`**. Applies to **`--phase all|evolution|refine`** and **`--participant_scope all`** (not gridworld / **`across_participants`**).

- **Phased CLI:** **`--phase {all,evolution,refine}`** (default **`all`**). **`evolution`** = evolution only; **`refine`** = refinement-only from **`--prev_exp_path`** (requires each **`participant_<id>/best_program.py`**). Refine path copies prior loglik CSV, clears **`gated_test_loglik`**, then fills it from refinement test eval.

- **Loglik refinement:** **`--refinement_phase`** (on for **`all`**), **`--refinement_iters`**, **`--refinement_val_threshold`** (default **-1.0**). Runs when **`val_loglik < threshold`**. Refinement LLM prompts use **validation trials only** (not train+val). **`gated_test_loglik`** in run CSVs = refinement test loglik when refinement ran; else evolution test loglik. Artifacts under **`participant_<id>/refinement/`**.

- **Parent / elite pool:** **`--sample_parents`** default **True** (uniform random **`sample_size`** parents from elite, without replacement). **`--no-sample_parents`** = top **`sample_size`** programs by fitness after sort — **not** a single parent; once elite has ≥10 programs, up to **10 full `choose()` sources** are pasted into each candidate-generation prompt. Optional **`--elite_pool_size`** caps retained elites (default **`max(2 * sample_size, 20)`**).

- **Prompt token controls:** **`--max_prompt_train_trials`**, **`--max_prompt_trials_per_problem`** (block-aware subsample for LLM only; evaluation still uses full splits). Dataset-specific loglik prompts under **`prompts/Template_evo/<dataset>/non_strict/loglik/`** (choice13k, cpc18, mixed_gambles).

- **Reporting:** Pool-best program after last elite update; paired train/test loglik in CSVs; per-participant artifact **`best_program.py`** (replaces **`best_program_fr_iter*_cand*.py`**).

- **LLM context (operational):** With **`--sample_size 10`**, **`--no-sample_parents`**, and vLLM **`--max-model-len 10240`**, candidate generation often fails from ~iteration 4 onward (~9217 input tokens + 1024 output). Production choice13k non-strict runs that completed reliably used **`--max-model-len 12288`**; same prompt assembly, higher ceiling (~11265 input at limit). Mitigations: raise context, **`--sample_size 1`**, or **`--sample_parents`** (still up to 10 parents unless **`sample_size`** is reduced).

### Latest updates (`teh.py` — TEH, May 2026)

**TEH** (Template Evolution HuggingFace) is a Psych-101–focused fork of `Template_evo_non_strict.py`. WandB project: **`teh`**. Main script: **`teh.py`**.

- **Datasets (CLI `--dataset`):** Eight implemented Psych-101 binary aliases use a **numeric prefix** for output folders and WandB run names (HF `experiment_id` strings are unchanged):

  | ID | CLI alias | HF `experiment_id` |
  |----|-----------|-------------------|
  | 1 | `1peterson2021using` | `peterson2021using/exp1.csv` |
  | 2 | `2plonsky2018when` | `plonsky2018when/exp1.csv` |
  | 3 | `3frey2017cct` | `frey2017cct/exp1.csv` |
  | 4 | `4wulff2018description` | `wulff2018description/exp1.csv` |
  | 5 | `5speekenbrink2008learning` | `speekenbrink2008learning/exp1.csv` |
  | 6 | `6sadeghiyeh2020temporal` | `sadeghiyeh2020temporal/exp1.csv` |
  | 7 | `7hilbig2014generalized` | `hilbig2014generalized/exp1.csv` |
  | 8 | `8flesch2018comparing` | `flesch2018comparing/exp1.csv` |

  Unprefixed legacy names (e.g. `peterson2021using`) are accepted and normalized via **`normalize_psych101_dataset_alias()`**. Loaders: **`data_modules/psych101_binary.py`**, parsers **`data_modules/psych101_parsers.py`**. **`--psych_dataset_split {train,test}`** → `marcelbinz/Psych-101` or `Psych-101-test`. **`mixed_gambles`** stays a local CSV dataset (no numeric prefix).

- **Trial API:** Evolved code implements **`choose(problem, history) -> float`** = **P(action=1)** where action=1 is the **second** option in **`option_keys`**. NL transcripts are parsed once per participant into structured trial dicts; evolution/eval use those dicts (not raw text). Prompt trial lines use **`format_trials_for_prompt()`** (schema-aware one-liners).

- **Metadata paths:** Valid participant lists live under **`datasets/psych101_{train|test}/<numbered-alias>/valid_participant_ids.json`** (e.g. `datasets/psych101_train/1peterson2021using/`). On startup, **`utils/teh/participant_ids.py`** auto-scans, writes when missing, and **renames** legacy unprefixed metadata folders when found. Manual refresh: **`python utils/tools/collect_teh_participant_ids.py --dataset 1peterson2021using --psych_dataset_split train|test`**.

- **Run layout & prompts:** Outputs under **`generated_outputs/psych101_{train|test}/teh/<numbered-alias>/run_TIMESTAMP/`** (e.g. `.../teh/1peterson2021using/run_YYMMDD_HHMMSS/`); WandB names follow the same prefix (`1peterson2021using_teh_train_...`). **`utils/teh/teh_runtime.setup_teh_run_prompts()`** creates **`run_*/prompts/`** (`infer_single_choice.txt`, **`refine.txt`**, templates, seed copy). Refinement and candidate generation read **`run_prompts_dir`** when set (not repo-default choice13k paths). **`--no_llm_prompt`** merges base loglik text + dataset description without an extra LLM call.

- **Evolution CLI (inherited from non_strict):** **`--parallel_participants`**, **`--phase {all,evolution,refine}`**, loglik refinement (**`--refinement_iters`**, **`--refinement_val_threshold`**), **`--sample_parents` / `--no-sample_parents`**, **`--elite_pool_size`**, **`--max_prompt_train_trials`**, **`--max_prompt_trials_per_problem`**, optional **`--global_phase`** (pooled evolution; **`peterson2021using`** + **`within_participant`** only for **`across_participants`**). Default **`--fitness_metric loglik`**; accuracy mode is rejected for TEH participant datasets.

- **Removed / legacy:** CLI no longer exposes **`choice13k`**, **`cpc18`**, or **gridworld** as `--dataset` values (use Psych-101 aliases, e.g. **`peterson2021using`** for Choice13k-style gambles). Gridworld/JAX imports are **lazy** so **`python teh.py --help`** does not require JAX.

- **Package layout:** **`utils/teh/teh_datasets.py`** (registry, path helpers), **`utils/teh/teh_runtime.py`**, **`utils/teh/participant_ids.py`**, **`utils/teh/__init__.py`**.

- **Validation & cluster:** **`analysis/code/psych-101/validate_teh_all_datasets.py`**, **`validate_teh_peterson.py`**. Slurm examples: **`cluster/teh/1choices13k.sh`** (peterson train), **`2cpc18.sh`** (plonsky), **`3mixed_gambles.sh`**.

- **LLM context (same as non_strict):** **`--no-sample_parents`** with **`--sample_size 10`** embeds up to **10 elite programs** per candidate prompt once the pool is full; with vLLM **`--max-model-len 10240`** this typically overflows (~9217 input tokens) from iteration 4+. Prefer **`--max-model-len 12288`** (as in completed choice13k non-strict runs) or **`--sample_size 1`** for prompt parents. This is not psych-101–specific parser bloat; it is shared multi-parent prompt assembly.

- **Seed / handoff exploration (`--explore_candidates`, default `0`):** One-shot **before** the evolution loop (phases **`all`** / **`evolution`** only). Generates **`N`** LLM variants, evaluates them on train (and val/test when applicable), and merges **runtime-valid** programs into the initial elite pool (sorted/capped like normal elites). Artifacts: **`participant_<id>/explore_phase/`**. Disabled when **`0`**. Default parent is **`--seed_path`**. With **`--initial_pool_programs`**, or with live **`--global_phase` plus `--explore_from_population_parents`**, the budget is **split** across those handoff programs (optional **`--explore_population_top_k K`**, `0` = all, `1` = rank-1 population program). Live global without that flag stays seed-only (EMNLP). Not the same as per-iteration fresh candidates.

- **Per-iteration fresh candidates (`--fresh_n_candidates`, default `0`):** Each evolution/refinement/global iteration, up to **`fresh_n`** children are generated from the **seed/baseline parent only** (not sampled elite parents); the rest use normal parent sampling. **`0` disables** fresh candidates. When **`> 0`**, **`fresh_n` decays automatically** within each phase (no extra flag): `fresh_n = max(1, floor(fresh_n_candidates * (1 - iter_idx / total_iters)))`, clamped to **`n_candidates`**. Example with **`--n_iterations 10`** and **`--fresh_n_candidates 10`**: iteration 0 → 10 fresh / 0 parent-sampled; iteration 9 → 1 fresh / 9 parent-sampled. Refinement uses the same schedule over **`--refinement_iters`**. Requires seed/baseline as fresh parent (evolution passes **`seed_code`**; refinement passes **`fresh_parent_code`**).

- **Combined score (`train_val_loglik` / OpenEvolve `combined_score`):** Refinement pool ranking and Psych-101 OpenEvolve evolution use split-proportional train+val loglik — `(split_ratio·train + val_ratio·val) / (split_ratio + val_ratio)` with `val_ratio = (1 - split_ratio)/2` (e.g. `--split_ratio 0.6` → `(0.6·train + 0.2·val)/0.8`); per-split **`train_loglik`**, **`val_loglik`**, and **`test_loglik`** logging are unchanged.

### `teh_transfer.py` (population-level cross-task transfer)

- **Role:** Extends TEH with **population-level** program evolution and **leave-one-dataset-out** transfer. There are **no shared participants** across datasets; fitness pools **train+val trials across all selected participants** per dataset (not per-participant adaptation). Main script: **`teh_transfer.py`**. Helpers: **`utils/teh_transfer/`** (`config.py`, `evolution.py`, `prompts.py`, `participants.py`).

- **Pipeline:** (1) Load datasets from **`--transfer_config`** (default **`configs/teh_transfer.yaml`**; keys like **`1peterson2021using_test`** → test split). (2) **Global phase** per dataset: same machinery as **`teh.run_global_evolution_phase`** on pooled train+val (**`--global_iters`**, **`--max_prompt_train_trials`**, **`--n_candidates`**, etc.). (3) **Transfer phase** per target: inject each of the **N−1** source datasets’ task description, **one example trial**, and **best global program** into the prompt; evolve on the target for **`--transfer_iters`** with **`--transfer_max_prompt_trials`** target trials (default **1**). Target-side **elite parents** (seed → evolved programs) use the same **`--sample_size`**, **`--fresh_n_candidates`** decay, and parent sampling as TEH global evolution.

- **Outputs:** **`generated_outputs_transfer/teh_transfer/run_TIMESTAMP/<config_key>/`** with **`global/`** (renamed from `global_phase`), **`transfer/`**, per-dataset **`prompts/`**, and run-level **`summary_csv/transfer.csv`** (columns: **`dataset`**, **`global_best`**, **`transfer`**, **`transfer_1st`**). WandB project: **`teh_transfer`**. Optional **`--debug_prompt`** writes **`run_*/debug/prompt_<dataset>.txt`** (one full global-iter-1 and transfer-iter-1 prompt).

- **Participants:** Same scope flags as **`teh.py`** (**`--participant_scope`**, **`range`**, **`all`**, etc.), applied **per dataset**. With **`range`**, **`range_end_ordinal`** is **auto-clamped** per dataset when it exceeds that dataset’s valid-id list (warning logged).

- **Parallelism:** **`--parallel_datasets`** (default **True**): `dataset_workers = max_workers // n_candidates`; each dataset uses **`n_candidates`** LLM workers for child generation.

- **Prompt budget note:** Transfer prompts are heavier than global (fixed **N−1 source program** block). **`--transfer_max_prompt_trials`** can be set high (e.g. 60); TEH truncates trials under **`--hard_prompt_token_cap`** if needed. Source trials stay **1 each** regardless of CLI.

- **Cluster example:** **`cluster/teh_transfer/1.sh`** (vLLM local mode; ensure line continuations after every arg — a missing `\` drops **`--mode local`**).

### `prototype/teh_psych.py` (parse-plan retry, Jul 2026)

- **Role:** Population-level categorical TEH over Psych-101 **train** experiments: LLM parser plan → fixed parser engine → categorical trials → population program evolution. Main script: **`prototype/teh_psych.py`**. Cluster example: **`cluster/teh_psych/1.sh`**.

- **Parse retry (on by default):** Before evolution, each experiment runs a bounded retry loop (**`--max_parse_plan_attempts`**, default **3**) over parse-plan generation, validation, execution, normalization, prediction-trial extraction, categorical validation, minimum prediction-trial count, and action-space checks. A attempt succeeds only when **all** of those pass.

- **Retryable failures** (compact feedback → next LLM prompt): parse-plan prompt/generation/validation/execution errors, no or too few trials, normalization/partitioning errors, categorical validation errors, invalid action-space summary. **Non-retryable** (stop immediately): **`unsupported_current_pipeline`**, **`state_machine_not_implemented`**, and clearly unsupported scalar/verbal task types detected by the parse-plan pipeline.

- **Feedback:** Cumulative structured summary per failed attempt (stage, one-line error, trial counts, first few validation errors, action-space summary, categorical-trial format reminder), hard-capped by **`--parse_plan_feedback_max_chars`** (default **4000**). Full tracebacks stay in per-attempt debug files, not in the LLM prompt.

- **Cache:** **`--reuse_parse_plan_cache`** applies only on **attempt 1**; later attempts always bypass cache so a bad cached plan is not reused.

- **Debug outputs:** Per attempt **`parse_plan_attempt_N/`** under the dataset debug dir; run-level **`parse_plan_retry_summary.json`** with all attempts and final outcome. Existing **`failure.json`**, summary CSV, and JSONL behavior unchanged.

- **Opt out / tuning:** Use **`--max_parse_plan_attempts 1`** for old single-shot parsing. No changes required to existing cluster scripts unless you want to tune retries or disable them.

---

## Short summary (Jul 2026 — test-error gating)

- **Issue:** In `teh.py` explore/evolution, test runtime errors previously entered `runtime_valid` and `invalid_candidate_errors` (LLM error prompts), while test loglik was already unused for ranking.
- **Fix (minimal):** Keep per-iteration test eval/logging; `runtime_valid` and error feedback use **train(+val) only**. CPC18 MSE validity likewise uses train only. Details: `analysis/report/260715_test_leakage_audit/minimal_fix_report.md`.
- **Wrappers:** `teh_transfer` / `teh_psych` evolution paths were already train(+val)-only; no change required there.
- **Reruns:** Optional for strict protocol parity; prior audits found true train-OK/test-fail exclusions were rare, so aggregate TEH tables are unlikely to shift much.

---

## Impl notes (Jul 2026 — teh_psych parse quality)

Audit of priority run **`generated_outputs_teh_psych/run_260716_111935`** (56/57 success) showed several “successes” still had bad/incomplete parses (empty stimulus → chance −0.6931; garcia 46-way letter+odds mix; collsioö exp2 blocked on `human_review_required`). Fixes landed in **`utils/teh_psych/parser_plan.py`** (+ smoke tests); **no experiment rerun in that change**.

- **Press-boundary split:** keep trailing `.` on the stimulus segment so stimulus regexes still match (`badham`, etc.).
- **Stimulus fields:** allow multi-group specs (`group: "1,2,3"`); match with multiline / non-action-line blobs (`tomov` room/resources).
- **`human_review_required`:** clear in `repair_parser_plan` for supported categorical `action_press` / `action_say` when uncertainty notes are not scalar (`collsiöö` exp2).
- **Choice-only / letter-only:** drop `%`/odds elicitations from prediction; prefer letter keys when mixed with numeric scalars (garcia-style).
- **Info-search:** `type <<color>>` → non-prediction context; `type <<stop>>` → prediction (krueger-style).
- **Leak / lists:** drop `response_key`-like stimulus fields; fix `A, B, and C` → `['A','B','C']`; doors/gambles labeled patterns.
- **Rerun:** full priority set from scratch with same settings — `sbatch cluster/teh_psych/1.sh` (fresh plans; writes a new `generated_outputs_teh_psych/run_*`). Context: `analysis/report/260715_teh_psych/psych101_remaining_reparsing_work.md`.

---

## Impl notes (Jul 29 2026 — EMNLP fairness + three teh_psych auto-parse datasets)

### EMNLP manual Psych-101 (minimal fairness)

Repaired only four EMNLP aliases; left Peterson, Frey CCT, Wulff, Hilbig, Enkavi, and `mixed_gambles` unchanged (with regression hashes).

- **`2plonsky2018when`:** same-event feedback only (no cross-trial lookahead); recognise gain/lose; no silent key drops; recover duplicated option labels when deterministically recoverable.
- **`5speekenbrink2008learning` / `10frey2017risk` / `12badham2017deficits`:** strip current post-choice fields from PICS `problem` via `_CURRENT_PROBLEM_EXCLUDED_FIELDS` in `data_modules/psych101_binary.py` (`weather_outcome`/`was_correct`, `outcome_marker`/`exploded`, `response_key`/`correct_category`). Feedback remains in history for later trials.
- **Baselines:** `baseline_methods/psych101_features.py` derives Badham category features from history only; OpenEvolve compact formatting drops leaked fields. Centaur subtype detection no longer depends on current `correct_category`.
- **Reports / tests:** `analysis/report/260715_teh_psych/0729/emnlp_minimal_fairness_repairs/`, `emnlp_remaining_baseline_repairs/`; `tests/test_emnlp_minimal_fairness_repairs.py`, `tests/test_emnlp_remaining_baseline_repairs.py`.

### Automatic `teh_psych` datasets (bahrami + levering)

Three genuinely new auto-parsed datasets from `safe8_deep_audit`, repaired without an LLM reparse by editing cached plans under `generated_outputs_teh_psych/run_260722_004944/parse_plan_cache/`.

- **Engine:** new `option_normalization.strategy = fixed_keys_from_instruction_exact` in `utils/teh_psych/parser_plan.py` — option set comes only from the plan’s `instruction_regex` (single-letter keys kept even when the letter is `A`; no intersect with observed presses). Plain `fixed_keys_from_instruction` still drop `A` via stopword filtering and is **not** enough.
- **`bahrami2020four/exp.csv`:** switch to exact instructed four-key regex. Pre-fix: 11/50 participants at K=3 and 297 `A` presses dropped (6986 vs 7283). Post-fix: **7283/7283**, K=4 everywhere.
- **`levering2020revisiting/exp1.csv`:** relax `image_code` regex to exp2’s `You see the image (\d+)` (restores final-eight test stimuli) **and** exact instructed category keys (recovers participants whose labels include `A`).
- **`levering2020revisiting/exp2.csv`:** exact instructed keys only (same `A`-drop issue; stimulus already fine). Both Levering slices: **7900/7900**, no missing `image_code`.
- **Rerun these three only:** `--experiment_ids bahrami2020four/exp.csv,levering2020revisiting/exp1.csv,levering2020revisiting/exp2.csv` with `--reuse_parse_plan_cache --parse_plan_cache_dir generated_outputs_teh_psych/run_260722_004944/parse_plan_cache --require_cached_parse_plan`. Do **not** include Badham’s auto-parse path here (same experiment as EMNLP Badham via a different parser).

---

## Impl notes (Jul 29 2026 — error-feedback modes)

- **CLI:** `--error-feedback-mode {legacy,new}` (also `--error_feedback_mode`) on **`teh.py`** and **`prototype/teh_psych.py`**.
- **Default:** **`legacy`** — exact pre-redesign cumulative EMNLP error feedback (recency window, frequent-error injection, “Do not repeat them.” wording). Existing cluster scripts need no new flags.
- **`new`:** previous-iteration-only contextual groups from the Jul 29 redesign. Pass `--error-feedback-mode new` explicitly.
- **Metadata:** resolved mode written to `log/run_metadata.json`. Use a fresh run dir if switching modes (legacy vs new `error_history.jsonl` formats differ).

---

## Short summary (Sep 2026 — ICLR five-dataset TEH adapters)

- **Goal:** add five ICLR datasets into individual `teh.py` / PICS with modular loaders; preserve `choose(problem, history)`; Bernoulli for binary tasks; categorical only for Steyvers (K=4) / Schulz (K=8).
- **Phase 1 done:** `bergert_nosofsky_2007` via `data_modules/external/` + `datasets/external/bergert_nosofsky_2007/` (Michael BCM extract; provenance caveat). CPU tests + EMNLP regressions pass. Cue validities **not** participant-visible at decision time → excluded from `problem` (raw CSV kept).
- **Phase 2 done:** `guan_2020_stopping` from author `OptimalStopping.mat` (RiskProject). Expands continue/stop; no future values; Michael CSV not used. CPU + EMNLP regressions pass.
- **Phase 3 done:** `steyvers_2009_bandit` (first categorical). Raw choices 1–4 → internal actions 0–3; eval via existing `categorical_eval.py`; Bernoulli path unchanged. Uniform LL ≈ log(1/4).
- **Phase 4 done:** `13schulz2020finding` (Psych-101 `schulz2020finding/exp4`). Raw presses 1–8 → internal 0–7; history/split by round; `dynamicdata.csv` validation only; uniform LL ≈ log(1/8). No cond/rcond in problem/history.
- **Phase 5 done:** `14kool2016when` (Psych-101 `kool2016when/exp2`). Dual-stage Bernoulli; continuous cross-day history; contiguous usable-day split; `groupdata.mat` validation only. Uniform LL ≈ log(0.5).
- **Status tracker:** `analysis_2026Sep/Sep3_Datasets_decision/implementation_status.md`. All five ICLR adapters implemented (CPU validation).

---

## Impl notes (Sep 2026 — PICS / TEH mixed-effects MEM pipeline)

Passive MEM analysis for multi-parent PICS evolution. **Does not change** generation, evaluation, ranking, randomness, prompts, or final selection. TEH/PICS = same system (EMNLP name PICS).

### ΔF definition

There is no single-parent ancestry. For each candidate:

\[
\Delta F = S(\text{candidate}) - S(\text{reference})
\]

- \(S\) = exact pool-selection score (`--evolution_selection_score`, default trial-weighted train+val loglik). **Never test loglik.**
- **Normal** candidates: reference = highest-\(S\) selected parent that iteration.
- **Fresh** candidates: reference = seed/baseline (`reference_kind=seed_baseline`).

### 1) Passive trace logging (`teh.py`)

- CLI: `--mem_trace` / `--no-mem_trace` (default **on** from Sep 17 2026). Disable with `--no-mem_trace`.
- When on, appends `participant_*/mem_trace.jsonl` (UTF-8) during the **participant evolution** loop only (not global/refine).
- Record types:
  - `iteration_context` — after parent selection: parents (id, selection score, train/val LL, full code), best selected parent id.
  - `candidate` — after eval + elite truncation: source `normal`|`fresh`, sanitized code, runtime_valid, train/val LL, selection score, reference id/score, `delta_f` (null if nonfinite), `survived_elite_truncation`.
- Logs invalid candidates too; offline MEM filters them out. No test metrics in the JSONL. Logging must not alter RNG / parent order / LLM calls.
- Helpers: `utils/mem/trace.py`.

### 2) Offline LLM edit annotator

- Script: `analysis/mem/annotate_edits.py`
- Default filter: evolution phase, `source=normal`, runtime-valid, finite `delta_f`.
- One LLM call per batch (≤10 candidates vs best reference parent); temperature 0; never exec/eval code; programs are untrusted data.
- Token budget: char/4 estimate; default 12k; **split batches, never truncate code**. Validate JSON + motif taxonomy; one retry then recursive split. Resume via existing `candidate_id`s in `annotations.jsonl`.
- Discovery follows directory symlinks (`os.walk(followlinks=True)`).
- Pilot wrapper: `scripts/mem2_annotation.sh` (p0-only path + annotate → CSV → fit).

### 3) Dataset + MixedLM fit

- `analysis/mem/build_dataset.py` — merge traces + annotations → CSV.
- `analysis/mem/fit_mem.py` — feasibility model:
  - `delta_f ~ C(primary_edit) + iteration`, random intercept `participant_id` (`statsmodels` MixedLM).
  - Warns on rare motifs / non-convergence / singular RE / &lt;2 participants (does not silently drop failures).
  - **W&B:** default project **`teh_mem`** (auto-created on first `wandb.init`); logs scalars, coeff/motif tables, artifacts (`summary.txt`, `coefficients.csv`, input CSV). Disable with `--no_log`.

### Tests / example commands

- Tests: `tests/test_mem_pipeline.py` (reference parent, ΔF, no test keys, non-mutating helpers, annotation validation, batch split, dataset filters).
- PICS with traces: add `--mem_trace` to `teh.py` (see `scripts/short_run_for_mem.sh`).
- Annotate / CSV / fit: `bash scripts/mem2_annotation.sh` or the three `analysis/mem/*.py` CLIs documented in that script.

---

## Short update (Sep 8 2026 — five-dataset small-run bugfixes)

First parallel smoke (`logs/five_new_datasets_small_260907_004950/`) failed; inspect report: `analysis_2026Sep/Sep8_datasets_bug/README.md`. Fixes now in tree (adaptive prompts kept; loaders unchanged):

- External `experiment_id_for_alias` crash in `teh_runtime` prompt meta.
- Categorical eval returns TEH keys `accuracy`/`correct`/`total` (plus legacy aliases).
- Categorical action semantics no longer default to Bernoulli `P(action=1)`; external trials get real formatters via `schema_type` (`bergert_pairwise`, `guan_stopping`, `categorical_bandit`).
- `scripts/run_five_new_datasets_small.sh` runs the five datasets **serially** (shared vLLM).

Smoke (2 participants, 2 iters, 3 cands): `bash scripts/run_five_new_datasets_small.sh` after vLLM on `:8001`. Do not commit/push for Origami until that smoke passes.

---

## Short update (Sep 9 2026 — sparse observations + participant transfer handoff)

Default PICS/TEH behavior is unchanged when the new flags are omitted. Planned direction: full-data source **`2plonsky2018when`** → sparse target **`1peterson2021using`**. Peterson median train+val ≈ **80** (test 20); recommended budgets **10, 20, 40, full**.

### Sparse target data (`--max_observed_trials_per_participant N`)

- Shared helper: **`utils/teh/sparse_observations.py`**. Split **first**; **never** subsample test. Cap combined **train+val** at **N** per participant (proportional; ≥1 from each split when feasible). Uses **`--split_seed`**. Keep all if fewer than N exist.
- Same subset for standard PICS, transfer PICS, participant evolution, **MLE**, and **Prospect Theory**. Prompts and fitness/model selection see the same sparse train/val.
- Not a prompt-only cap, not `--split_ratio`, and not a pre-test subsample.
- **Transfer:** source can stay full while only the target is sparse via **`--max_observed_trials_datasets 1peterson2021using`**. Source example trials stay full-data. **`--rerun_global_datasets 1peterson2021using`** (with **`--global_run_dir`**) regenerates the sparse target population while reusing a full-data source global. **`--transfer_source_keys` / `--transfer_target_keys`** restrict pairs (use **`--transfer_mode single`** for `2plonsky → 1peterson` only).
- Audits (only when N is set): per-participant **`sparse_observations.json`**; run-level **`sparse_observations.jsonl` / `.csv`** with original vs retained counts and a subset fingerprint.

### Participant init from transferred programs

- **`--initial_pool_programs path1.py [path2.py ...]`** and optional **`--initial_pool_dir`** (existing `global_elite_pool/` with `pool_manifest.json`).
- Reuses the population→participant handoff: rescore on each participant’s (sparse/full) train/val, write **`participant_*/initial_pool_from_global/`**, then explore + evolve. Vanilla **`--seed_path`** is **not** included unless listed.
- With an initial pool, **`--explore_candidates`** generates from those program(s); the fixed budget is **split** across parents (not multiplied). Pinned IDs are not dropped before they participate. Live **`--global_phase`** explore remains seed-only unless **`--explore_from_population_parents`** (optional; default off). **`--explore_population_top_k 1`** matches Stage B’s sole rank-1 parent.
- **`--initial_pool_programs` + live `--global_phase`** is rejected.
- Three participant conditions: (1) ordinary target-population best only, (2) transfer-derived best only, (3) optional hybrid both. Primary comparison is (1) vs (2).

### Old `2plonsky → 1peterson` artifacts (Stage B only)

Compatible `choose(problem, history)` programs; do **not** use the old transfer model (adapted on **full** 1peterson) in the sparse-target comparison:

- Ordinary target: `generated_outputs_transfer/teh_transfer/run_260616_235649/1peterson2021using/global/best_program.py`
- Transfer-derived: `.../1peterson2021using/transfer/source=2plonsky2018when/best_program.py`
- Also loadable as **`--initial_pool_dir`**: `.../1peterson2021using/global/global_elite_pool/`
- Full-data 2plonsky source global for Stage C: `.../2plonsky2018when/global/best_program.py`

### Cluster (do not submit from this note)

`cluster/2026Sep_Sparse_Data/` (Origami vLLM workers + submitters):

1. **Stage A** smoke: `bash cluster/2026Sep_Sparse_Data/submit_stage_a_smoke.sh` → `generated_outputs/psych101_train/1peterson2021using/sparse_data/stage_a/...`
2. **Stage B** full-data handoff: `bash cluster/2026Sep_Sparse_Data/submit_stage_b_handoff.sh` (`INCLUDE_HYBRID=1` optional)
3. **Stage C** sparse population + sparse-target transfer: `bash cluster/2026Sep_Sparse_Data/submit_stage_c_sparse_population.sh` → `generated_outputs_transfer/teh_transfer/sparse_data/stage_c/budget_<B>/job_<JOBID>/`
4. **Stage D** participant PICS comparison (after C): `bash cluster/2026Sep_Sparse_Data/submit_stage_d_sparse_pics.sh`

Records: `cluster/record/2026Sep_Sparse_Data.tsv`. Tests: `tests/test_sparse_observations.py`, `tests/test_initial_pool_programs.py`.

---

## Short update (Sep 9 2026 — MEM reference-aware redo)

Participant MEM now starts at **explore** (after population handoff), not mid-evolution. ΔF uses the **actual generation reference**: explore/fresh → exact `seed_baseline` (or population parent when handoff); normal old runs → explicit `pool_best_proxy` (exact prompted parents not recoverable). Do not assign pool-best to explore/fresh when baseline is recoverable; do not mix reference types in one regression without factors/separate models.

- Reconstruct / live `mem_trace`: `utils/mem/reconstruct_old_run.py`, `utils/mem/reference_types.py`, `teh.py` (explore + fresh + normal logging).
- Annotate resume key includes reference pairing (no reuse across changed candidate–reference pairs). Schema-v2 NMC repair strengthened; still quarantine on failure.
- Fit: `analysis/mem/predictor_support.py` + `fit_mem_random_slopes.py` (one focal motif random slope). Prior incomplete predictor list was a hard-coded job default, not collinearity.
- Report: `analysis_2026Sep/Sep9_mem_report/MEM_REFERENCE_AND_RANDOM_SLOPES.md`. Five-new TEH runs lack `--mem_trace` → no exact-parent MEM.
- Submit (outputs under `analysis_2026Sep/mem/fix_rerun1_refv2/`):  
  `DATASETS="1peterson2021using,3frey2017cct,11enkavi2019recentprobes" bash cluster/2026Sep_MEM/submit_old_teh_mem.sh`

---

## Short update (Sep 13 2026 — structured auto-prompt context + optional prompt evolution)

Default TEH remains **one-shot** auto prompt writing. PICS per-iteration state still uses compact one-liners.

- **Faithful prompt-gen context:** `utils/teh/prompt_context.py` — recursive/conditional schema (e.g. Bergert nested `cues`, Kool stage-conditional keys) + budgeted full-JSON train examples (defaults: char budget `10000`, history `8`, max examples `8`). Wired only into `build_prompt_generation_llm_user_content` / `setup_teh_run_prompts`.
- **Optional dataset-prompt evolution** (default off): `utils/teh/dataset_prompt_evolution.py` + CLI `--dataset_prompt_evolution_iterations` (default `0`). When `>0`, skip hand `reference_prompt`, start from auto LLM prompt, freeze API/schema/sandbox, beam-search evolvable guidance; light gen+eval scoring on fixed train/val for first K valid ordinals. Artifacts under `prompts/dataset_prompt_evolution/`; best overwrites `infer_single_choice.txt`.
- **Context-size check:** `scripts/report_dataset_prompt_context_sizes.py` — Hilbig/EMNLP/external cases ~27–39% of 16k; **keep default budgets**. Report: `generated_outputs/dataset_prompt_context_sizes.json`.
- Tests: `tests/test_dataset_prompt_context.py`, `tests/test_dataset_prompt_evolution.py`.

---

## Short update (Sep 14 2026 — prompt-evo pilot + cursor-designed comparison)

- Pending job **249704** = **`7hilbig2014generalized` + prompt evolution** (bash history `DATASET=7hilbig... sbatch ...`; job renamed to `7hilbig2014generalized_prompt_evo`).
- Hand prompts: `prompts/teh/cursor_designed/{7hilbig2014generalized,11enkavi2019recentprobes}.txt` (Choice13k-style template, dataset schema from parsers/instructions).
- CLI: `--dataset_prompt_file` copies a fixed prompt as `infer_single_choice.txt`.
- Submit with dataset-prefixed job name:  
  `DATASET=... PROMPT_MODE=prompt_evo|cursor_designed bash cluster/2026Sep_Prompt_Evolution/submit_prompt_pilot.sh`

---

## Short update (Sep 15 2026 — structure-aware limited-data protocol)

Default-off. Omitting the new flags keeps the legacy splitter and random train+val cap (`apply_max_observed_trials`; test untouched). Opt-in:

`--limited_data_protocol structure_aware --limited_train_val 40`

(or the same budget via `--max_observed_trials_per_participant 40`). **40 = combined train+val per participant; test is reserved first and never counted.** Shared by PICS, LM, and PT (`utils/teh/limited_data_protocol.py` + registry). Histories are rebuilt from retained observations only; manifests/fingerprints must match across methods.

- **IID** (Wulff, Hilbig, Enkavi, Bergert, mixed gambles): seeded trial sample.
- **Resetting units** (problems/rounds/balloons/games/…): complete units, then a chronological prefix if valid (e.g. 35+5=40).
- **Continuous** (Speekenbrink, Kool): contiguous TV immediately before fixed test. **Speekenbrink chronological 60/20/20 only under this option**; legacy pseudo-block shuffle remains when off. Kool stays day-contiguous; a mid-day cut may keep matching stage-1 (audit overshoot).
- Insufficient TV: keep all eligible, do not shrink test, do not auto-exclude. CPU audit: `analysis_2026Sep/Sep9_mem_report/Sep15_eligibility_set/structure_aware_limited_data/` (history pass; test≠legacy only Speekenbrink; Bergert all 32 TV; Enkavi pid 17 = 6; Wulff 1598/1599 = 22; Kool 41/45 = 41).
- Tests: `tests/test_limited_data_protocol.py`. Cluster (do not submit from this note): `cluster/2026Sep15_StructureAware_S40/` — BF16 remaining-8 half (Wulff, Speekenbrink, Schulz, Kool), AWQ-Marlin other half (balloon, Bergert, Guan, Steyvers), LM/PT all 15. Outputs under `sparse_data/structure_aware*` (not `emnlp_1iter`).

---

## Short update (Sep 16 2026 — Stage E/F live MEM-source probe)

Cheap live probe of the frozen **score-weighted cosine** source map (7-dataset subset). One target per category that has a selector. **Everything live** except F/E person jobs reuse this submit’s own source/target pops — never Stage A–D / June. **No target-only person ablation.**

| Cat | Target | Source |
|---|---|---|
| G | `1peterson2021using` | Enkavi |
| S | `3frey2017cct` | Enkavi |
| C-cue | `7hilbig2014generalized` | CPC18 |
| R | `11enkavi2019recentprobes` | Choice13k |

Skip J (empty in the 15); skip Speekenbrink/Badham (no 7-subset selector); skip Bergert.

- **E:** live 10-iter **source** pop → person PICS with that **rank-1 in the explore prompt** (not a parent), 50 seed-explore, 1 person iter.
- **F:** live 5-iter **target** pop + E’s source pool mixed as `--initial_pool_dir SRC TGT`; 25 parent-explore + 25 seed-explore; original dataset prompt only; 1 person iter.
- CLI: `--explore_prompt_source_program` / `--explore_prompt_source_dataset`, `--explore_seed_candidates`, multi `--initial_pool_dir`.
- Submit (prints a Notion markdown JobID table): `bash cluster/2026Sep16_StageEF/submit_stage_ef.sh`
- Outputs: `generated_outputs/psych101_train/teh/<dataset>/stage_{e,f}_*/job_<id>/`

---

## Short update (Sep 16 2026 — Stage G live transfer-pop + Stage D explore)

Same four targets/sources as E/F. Reuses **live Stage E source 10-iter rank-1** (jobs 254340 Enkavi, 254341 CPC18, 254342 Choice13k) — never A–D / June.

- **Population:** 10-iter **target** global starting from vanilla seed, with the live source rank-1 **in the global prompt** (`--global_prompt_source_program` / `--global_prompt_source_dataset`). Not a vanilla target pop.
- **Explore (Stage D):** 50 candidates from that transfer rank-1 as the **sole parent** (`--explore_from_population_parents --explore_population_top_k 1`). Source is not in the explore prompt (that is E).
- **Person:** 1 iter, no refine.
- Submit (Notion JobID table): `bash cluster/2026Sep16_StageEF/submit_stage_g.sh`
- Outputs: `generated_outputs/psych101_train/teh/<dataset>/stage_g/job_<id>/`

---

## Short update (Sep 17 2026 — T-PICS = G + SA40 + 10 person iters)

T-PICS is Method G with **SA40 on every phase including the source population**, **10 person iters**, explore 50 from the target transfer-pop rank-1, elite 50, no refine. E/F/G remain independent methods (each retrains its own source pop). Do **not** reuse E source jobs 254340–254342 (full data, not SA40). `--mem_trace` is **default on** (person-loop `participant_*/mem_trace.jsonl` only). Dataset names: `analysis/config/teh_datasets.yaml` (Slurm `t_<job_alias>`; **EMNLP ordinals** `range_start_ordinal` / `range_end_ordinal` — Wulff 1290–1339, Speekenbrink 0–22, Badham 0–9, else 0–49). T-PICS workers read those fields; do not hardcode `0–49`. Schema-v4 G.1 (15 independent SA40 source pops) is **L40S TP=2**: `bash cluster/2026Sep17_T_PICS/submit_t_pics_step1_other_gpu.sh`. `submit_t_pics_step1.sh` now defaults to that L40S path; H100 NVL is `GPU=h100nvl`. Old unique G.1s: Enkavi H100 **256219** (`tpsrcenk`); Choice13k/Hilbig L40S **256229**/**256230**.

Default target→source map: `analysis/config/transfer_source/t_pics_score_weighted_temp_fix.yaml` (score-weighted cosine, then skip pre-fix CPC18 / Speekenbrink / Frey Risk / Badham programs). Unfiltered ranking stays in `t_pics_score_weighted.yaml`. Unique G.1 sources after the filter: **Enkavi, Choice13k, Hilbig**.

- **Independent (one command, trains G.1 then G.2+G.3):** `--t_pics` or `--t_pics_source` / `--t_pics_source auto` plus `--global_phase --explore_from_population_parents --explore_population_top_k 1 --explore_candidates 50 --no-refinement_phase --limited_data_protocol structure_aware --limited_train_val 40`. Source is **not** in the person explore prompt (that is E).
- **Reuse (Step 1 = 3 source pops, then 15 targets):** source-pop job is population-only (`n_iterations 0`, explore 0; `--mem_trace` is a no-op until people run). Target job passes `--global_prompt_source_program <source>/global_phase/best_program.py` (dataset auto-fills from the yaml). `--t_pics_source_config` overrides the map.
- **SA40 leak check:** structure-aware 40 is forwarded into source-example trials in the global-prompt suffix (`utils/teh/explore_source_prompt.py`). Paper wording: **obs** = train+val (40), **test** reserved first — not “40 train” and not 8:2.
- Lookup/CLI: `utils/teh/t_pics_sources.py`, `teh.py` `--t_pics` / `--t_pics_source` / `--t_pics_source_config`. Tests: `tests/test_t_pics.py`, `tests/test_explore_handoff.py`.

---

## Short update (Sep 17 2026 — T-PICS run config + Speekenbrink chrono default)

SA40 Step 1 rank-1 paths live in `analysis/config/misc/Sep17_T-PICS/config_T-PICS.yaml` (`step1.source_pops`: Enkavi **256219**, Choice13k **256229**, Hilbig **256230**). Step 2 looks up the official source **and** that exact `best_program.py` from this file (`T_PICS_CONFIG`; default this yaml). `teh.py --t_pics_source_config` on the same file follows `source_map` (temp-fix cosine yaml) and, on reuse `--global_phase` without `--global_prompt_source_program`, fills the recorded rank-1.

Speekenbrink chronological session split is now **default** for TEH / LM / PT / Centaur / OpenEvolve, including full data. `--speekenbrink_split legacy` restores shuffled pseudo-blocks.

---

## Short update (Sep 17 2026 — fair TEH runtime/prompt guards)

Did **not** edit `prompts/teh/infer_single_choice.txt`. Live SA40 T-PICS error logs (14 jobs): `NameError any` 3263 / `set` 1232 / `sorted` 201 / `ord` 86 / `all` 64 (Frey CCT/Risk, Enkavi, Speekenbrink, Kool). `teh.py` `compile_program_with_error` now exposes those pure-Python builtins (not `hash`). Auto-prompt schema notes (`utils/teh/prompt_context.py`) and transfer suffix (`utils/teh_transfer/prompts.py`) now state: `history['action']` is int 0/1, `option_keys` is problem-only, `.get()` for sometimes-keys, `list(dict.keys())`, guard division. Error-feedback section **off by default** (`--max_error_prompt_chars 0`): same crash types persist after being injected; CPC18 ablation `7_error_feedback` had no fitness gain; do not switch to `--error-feedback-mode new`. T-PICS job scripts pass `0`. Steyvers rerun **257093** was submitted before this change.

---

## Short update (Sep 18 2026 — schema-v4 T-PICS source-pop annotation)

Annotate all runtime-valid global candidates (iters 1–10) on the 15 SA40 G.1 source runs in `config_T-PICS_schema4.yaml` (jobs **257174–257188**; 1385 programs → 8 L40S TP=2 shards). Motifs: `history`, `value`, `probability_used`, `feedback`, `learning`, `explicit_risk_mechanism`. Prompt `population_transition_v4_2`: reference + modified + complete `motif_details`; `candidate_motif_state` derived from details. Harden: preserve resume skips (723 ok overnight), batch→singleton retry, `max_tokens=8192`, reject missing/malformed/truncated JSON, exit 75 + bounded vLLM restart. Resume key: `dataset|run|iteration|candidate|parent`.

Global phase never wrote `mem_trace.jsonl`; lineage reconstructed from `metrics.json` (`fresh`→`global_baseline` exact; `normal`→pool-best exact only when `best_k>=1`, else `pool_best_proxy`). Primary fitness-effect MEM: **exact rows only**. Manifests/lineage: `analysis_2026Sep/mem/t_pics_source_pop10_schema_v4/`. Submit: `bash cluster/2026Sep18_T_PICS_PopAnnot_v4/submit_pop_annot_v4_l40s.sh --submit`.

---

## Short update (Sep 18 2026 — default method name: T-PICS)

**ICLR default “our method”** is the latest gated T-PICS design, not EMNLP PICS. In chat, **PICS / T-PICS / tpics / our method** all mean that design unless the user says **old PICS**, **old TEH**, or **EMNLP method**.

Launcher is still `teh.py --t_pics_gated_transfer`. Frozen source map: `analysis/config/T-PICS/Transfer_source/occurrence_eb_schema4_iter10.yaml`. Pipeline: reuse 10-iter G.1 sources; two matched 5-iter target-pop arms (control vs transfer); train_val gate (transfer only if strictly better); G.3 explore 50 from the retained **target rank-1** (`--explore_population_top_k 1`); full winner elite stays in the person pool; 10 person iters with decaying seed-parented fresh candidates. Optional `--t_pics_gated_independent` still reads the official selected **source dataset** from that YAML but trains a live 10-iter G.1 in-run (no frozen program reuse); G.2/G.3/person stay gated. Cluster: `INDEPENDENT=1` writes KIND `t_pics_gated_independent`. **Gated person-evolution candidate prompts inject that person’s observed train+validation** via `extra_prompt_trials` (generic TEH stays train-only; test never enters prompts). Helpers: `utils/teh/t_pics_gated_transfer.py`. Submit wrapper (do not sbatch unless asked): `cluster/2026Sep18_T_PICS_gated/submit_gated.sh`. Leftover `--t_pics` is a different non-gated live-source CLI, not this flag.

---

## Short update (Sep 18 2026 — gated T-PICS record + suffix pid + people/MG)

Authoritative method file: `analysis/config/T-PICS/Documentation.md`. G.2 transfer injects **one** source TV trial from the **first source EMNLP person** (`pids[start]`, not `valid[0]`). Only Hilbig / mixed_gambles needed a rerun (Wulff source; jobs **258112** / **258113**). G.1 and Occurrence-EB unchanged.

People: valid list = non-empty train∧test after split (all 15, including five-new); then EMNLP slice. Five-new are 0–49. Wulff **1290–1339** is the only high-trial exception. Production mixed gambles uses **all** trial types (`gain_loss` + `gain_only`); no `--filter_mixed_gambles` on gated/G.1 argv.

---

## Short update (Sep 19 2026 — frozen ICLR OpenEvolve)

Authoritative: `baseline_methods/Psych101/docs/Documentation_Openevolve.md`. Official OpenEvolve `411fb59` with a task adapter (not unmodified search). Frozen: 350 iters/person, SA40, split 0.6/seed 0, Qwen2.5-Coder-32B-Instruct, 1×4 concurrency. 350 is a **nominal full-pipeline generation budget** vs gated T-PICS (200 shared G.1+G.2 + 150 person-specific G.3+person); all 350 OE candidates are person-specific (generous to OE). All 15 `# Task` strings come from registered `task_description` / `TASK_DESCRIPTION`; `# API` is the in-runner Bernoulli/categorical contract. Kool-41 is current loader behavior, pending the SA40 audit. Production clone: `reference_repos/openevolve` at that SHA (runner never clones).

---

## Short update (Sep 20 2026 — T-PICS v2 / training-only SA40)

New method version, not a v1 overwrite. Flag: `--limited_data_protocol structure_aware_v2` (**CLI default** for teh.py / Centaur / LM / PT / OpenEvolve; `--limited_train_val` default 40). Cap 40 is **train+val only**; test keeps original histories (Speekenbrink/Kool restored; Hilbig/Enkavi no longer emptied). Kool 41/45 are exact-40 (no +1 stage-1). Snapshots + unit sampling in `utils/teh/prompt_snapshots.py` / `prompt_units.py`. Docs/paths: `analysis/config/T-PICS/docs/Documentation_v2.md`, `analysis/config/T-PICS/v2/`. Frozen v1 YAML/jobs 257174–257188/257756 untouched. Gated jobs default to `Transfer_source/v2/occurrence_eb_schema4_iter10_sa40_v2.yaml` (not written until G.1+EB). Cluster G.1: `cluster/v2/ours/Qwen/`. Generated outputs use KIND `t_pics_g1_sa40_v2` / `t_pics_gated_sa40_v2` (v1 folders untouched).

---

## Short update (Sep 20 2026 — PICS v3)

Final ICLR method. Protocol flag: `structure_aware_v3` (same SA40/history semantics as v2; new flag). Kinds: `pics_v3_g1` (global-only G.1) / `pics_v3` (gated target). Context: **16384 / 14000 / 1024**, `max_parent_chars=5000` (g5e50p30). G.1 is **not** gated/YAML (no transfer suffix); fail-closed auto-prompt when prefer_auto ∧ global ∧ `n_iterations=0` ∧ v3. Authoritative doc: `analysis/config/T-PICS/docs/Documentation_pics_v3.md`. Constants: `utils/teh/pics_v3.py`. Submit 15 G.1: `bash cluster/v2/ours/Qwen/submit_g1_pics_v3.sh` (`H100_DATASETS=…` splits H100NVL/L40S; `DRY_RUN=0 CONFIRM_SUBMIT=1` to submit). Active source map: schema5 Occurrence-EB. Baselines share the v3 data contract only (OE: 350 / 14000 / 16384 / g5e50p30; Centaur Mixed Gambles A/B).

---

## Short update (Sep 21 2026 — ICLR Method freeze + gated + professor report)

Professor-facing name: **ICLR Method** (not PICS v3). Terminology: `analysis/config/T-PICS/docs/paper_writing/ICLR_PAPER_TERMINOLOGY.md`. Gate keeps **one** highest-scoring target-pop program → best-program-conditioned participant exploration.

Occurrence-EB on pics_v3 G.1 schema-v4 annotations (1445/1446): fit/stability under `analysis_2026Sep/Sep20_V3/others/source_selection/`; full fitness-score recovery 1445/1445; Occurrence retained for stability (not transfer mean). Authoritative Occurrence bootstrap: seed `20260920`, cluster `(iteration, parent_id)`, **B=1000**. Six-construct freeze kept: `Transfer_source/pics_v3/occurrence_eb_schema4_iter10_pics_v3.yaml`. **Five-construct** selector subset (drop `explicit_risk_mechanism`; same 15 sources): `…/occurrence_eb_schema4_5construct_iter10_pics_v3.yaml`. Professor report+figs: `…/source_selection/report/`.

Gated submit: `cluster/v3/ours/main/` (`submit_gated.sh`, exact pics_v3 YAML, refuse v1/v2). `teh.py` / v3 G.1 default `--n_eval_seeds 1`. Do not retune freezes from transfer; do not cancel running G.2 jobs when adding freezes.

---

## Short update (Sep 21 2026 — Schema v5 / g5e50p30 final freeze)

Final ICLR Method lineage: **g5e50p30** G.1 (first-30 ordinals, 16k, trial-first) + **schema v5** annotation (`population_transition_v5`; constructs `history`, `value`, `probability_used`, `feedback`, `learning`) + Occurrence-EB freeze.

- Active runtime YAML: `Transfer_source/pics_v3/occurrence_eb_schema5_iter10_pics_v3.yaml`
- Freeze dir: `Transfer_source/pics_v3/schema5_occurrence_eb_freeze/`
- G.1 ledger: `pics_v3/g1_job_paths_g5e50p30.tsv` (jobs `265753`–`265767`)
- Annot package: `analysis_2026Sep/mem/pics_v3_g1_schema_v5/`
- Concise report+figs: `…/source_selection_schema_v5/report/`
- Paper-facing PDFs (Probability label; count **1414**): `analysis_2026Sep/Sep20_V3/mem/annotation_population/source_selection_final/`
- Gated jobs (schema5 ledger `cluster/record/2026Sep21_PICS_v3_gated_g5e50p30.tsv`; reminder ledger `cluster/record/2026Sep22_PICS_v3_gated_reminder_v1.tsv`; active paths `pics_v3/gated_job_paths_g5e50p30.tsv`): keep `271238`–`271240`, `271242`–`271244`, `271246`–`271247`, `277676` (Peterson); reminder-v1 actives `287668`/`287670`/`287671` (guan/Schulz/Kool); centaur-gap-v1 actives `294983`/`294984`/`294985` (Speekenbrink/Badham/Steyvers) supersede reminder `287666`/`287667`/`287669`
- Schema-v4 50-person freezes kept historical; do not overwrite
- OpenEvolve matched baseline: **350 / 14000 / 16384 / g5e50p30** (`run_openevolve.py` defaults); dry-run `DRY_RUN=1 bash cluster/v3/ours/baselines/submit_openevolve.sh`

Submit gated: `DRY_RUN=0 CONFIRM_SUBMIT=1 GPU=h100nvl bash cluster/v3/ours/main/submit_gated.sh` (defaults to schema5 YAML).

Gated result tables live under `analysis_2026Sep/Sep20_V3/others/gated_g5e50p30/STATUS.md` (not here).

---

## Short update (Sep 22 2026 — keyed reminder gated complete)

Six `pics_v3_reminder_v1` jobs `287666`–`287671` finished; paths updated in `gated_job_paths_g5e50p30.tsv` + `config_baselines.yaml`. Ledger: `cluster/record/2026Sep22_PICS_v3_gated_reminder_v1.tsv`. Tables: `…/others/gated_g5e50p30/STATUS.md`.

---

## Short update (Sep 23 2026 — centaur-gap official)

Promoted Speekenbrink/Badham/Steyvers → `294983`/`294984`/`294985` (`pics_v3_centaur_gap_v1`). guan/Schulz/Kool stay `287668`/`287670`/`287671`. Tables + map sources: `…/others/gated_g5e50p30/STATUS.md`.

---

## Short update (Sep 24 2026 — Sequential RL prompt audit)

Read-only audit (Steyvers/Schulz/Kool): `analysis_2026Sep/Sep20_V3/others/sequential_rl_prompt_audit/` — verdict **REMINDER V3 JUSTIFIED**; wording provenance in `WORDING_PROVENANCE.md` (no code/jobs).

---

## Short update (Sep 24 2026 — family-prompt v3 experiment)

Optional default-off Sequential-RL reminder v3 + matched live-independent A/B packaging (Steyvers/Schulz/Kool only; feedback family NOT_JUSTIFIED): `analysis_2026Sep/Sep20_V3/others/family_prompt_v3/`. Submit dry-run: `DRY_RUN=1 bash cluster/v3/ours/family_prompt_v3/submit_family_prompt_v3.sh`. No GPU submit yet.

Read-only audit (Speekenbrink/Badham feedback-learning, jobs 294983/294984): `analysis_2026Sep/Sep20_V3/others/family_prompt_v3/FEEDBACK_LEARNING_AUDIT.md` — **FEEDBACK_REMINDER_V3_NOT_JUSTIFIED**.

---

## Short update (Sep 24 2026 — ABCDE ablation packed4)

`submit_ablations.sh` accepts `TARGETS="..."` override. Standard A–E KINDs (no reminder-v3). Packed4: Enkavi/Speekenbrink/Guan/Steyvers → `cluster/record/2026Sep24_PICS_v3_ablation_packed4.tsv`.

---

## Short update (Sep 25 2026 — ablation full results)

Full A–E + family_prompt_v3 table: `analysis_2026Sep/Sep20_V3/others/ablation_result_Sep25/STATUS.md` (packed4 A/B still running).

---

## Short update (Sep 25 2026 — Seq-RL reminder-v3 audit)

Read-only audit (keep v3 optional; Steyvers gain=uniform escape+None unlock; Schulz/Kool regress): `analysis_2026Sep/Sep20_V3/others/ablation_result_Sep25/Seq-RL/SEQ_RL_RESULT_AUDIT.md`. No main-method change. Frozen-G.1 packaging + None-safety flag prepared then **reverted** (reports kept under Seq-RL/).

---

## Short update (Sep 25 2026 — Seq-RL reminder-v4)

Optional default-off `--pics_v3_sequential_rl_reminder_v4` (policy `sequential_rl_reminder_v4`; KIND `pics_v3_family_prompt_v4`); dataset-specific Steyvers/Schulz/Kool bodies replace HISTORY v2 (mutual-exclude v3). Plan/report/renders: `analysis_2026Sep/Sep20_V3/others/ablation_result_Sep25/Seq-RL/v4_implementation/`. Dry-run: `DRY_RUN=1 bash cluster/v3/ours/family_prompt_v4/submit_family_prompt_v4.sh`. No GPU submit yet.

---

## Short update (Sep 25 2026 — budget-allocation F/G/H)

Optional F/G/H search-depth ablations (KINDs `pics_v3_allocation_{f_transfer_init,g_target_pop_init,h_direct_person20}`; 6 datasets; explore=0; F=transfer-only frozen source). Reports: `analysis_2026Sep/Sep20_V3/others/ablation_result_Sep25/budget_allocation_FGH/`. Dry-run: `DRY_RUN=1 bash cluster/v3/ours/ablation/budget_allocation/submit_budget_allocation.sh`. No GPU submit yet.

---

## Short update (Sep 26 2026 — F/G/H results)

Jobs 303832/833/834 complete (6/6×3). Results: `analysis_2026Sep/Sep20_V3/others/ablation_FGH_Sep26/STATUS.md` — H closest to Original (avg −0.528 vs −0.521); F/G lag ~0.03–0.04.
- Sep26 component mechanism audit (CPU read-only): `analysis_2026Sep/Sep20_V3/others/ablation_result_Sep26/component_mechanism_audit/` — adaptive compression on Plonsky/Frey; fresh overfit heterogeneous (Bergert opposite); FINAL_RECOMMENDATION.md.
- Sep26 I/J hybrid grounded (ready, not submitted): KINDs `pics_v3_ablation_i_hybrid_transfer` / `pics_v3_ablation_j_hybrid_target`; launchers `cluster/v3/ours/ablation_ij/`; report `analysis_2026Sep/Sep20_V3/others/ablation_IJ_Sep26/IMPLEMENTATION_STATUS.md`.
- Sep27 J-vs-E hybrid prompt audit (read-only, four datasets): `analysis_2026Sep/Sep20_V3/others/ablation_IJ_Sep26/hybrid_prompt_audit/HYBRID_VS_E_AUDIT.md` — schedule (E transfer gate) dominates; generic reminder not the gap.
- Sep27 I+J counterfactual gate refreshed on all ten (read-only): `analysis_2026Sep/Sep20_V3/others/ablation_IJ_Sep26/counterfactual_gate/COUNTERFACTUAL_GATE.md` — USE J TARGET-ONLY.
- Sep27 final reminder mechanism audit (read-only): `analysis_2026Sep/Sep20_V3/others/final_reminder_mechanism_audit/FINAL_REMINDER_MECHANISM_AUDIT.md` — keep v4 on Steyvers/Schulz, v1 on Kool, v2 on Badham; one Speekenbrink weather-outcome deletion.
- Sep28 AAMAS v0 Batch-1 target-only finished (jobs 305707–305710, six datasets). Test comparison `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/batch1_vs_ablations/BATCH1_VS_ABLATIONS.md`.
- Sep28 AAMAS v0 trial-visibility audit (read-only): `analysis_2026Sep/Sep27_aamas_v0/others/trial_truncation/AUDIT_REPORT.md` — resetting/continuous population prompts repeat one SA40 prefix; person prompts keep full SA40 as char4 one-liners.
- Sep28 AAMAS v0 trial-representation design (not implemented): `analysis_2026Sep/Sep27_aamas_v0/others/trial_truncation/sequence_representation_design/FINAL_RECOMMENDATION.md`.
- Sep28 AAMAS v0 lossless prompts (`aamas_v0_lossless_data_v1`); immediate experiment is the complete target-only all-15 launcher `cluster/v0/ours/main/aamas_v0/target_only/submit_lossless_v1_target_only_all15.sh`: `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/docs_v0/AAMAS_V0_METHOD.md`.
- Sep29 AAMAS v0 saves one final prompt per run/LLM phase under `prompt_examples/` (`utils/teh/prompt_examples.py`); the observed-data gate has no prompt file.
- Sep29 AAMAS v0 trial packing fills the seeded order across block boundaries (`utils/teh/aamas_v0_lossless_trials.py`); report `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/lossless_result_integrity/followup/PACKING_FIX.md`.
- Sep29 future AAMAS v0 outputs stamp `packing_implementation=aamas_v0_greedy_pack_v1` and refuse resume of a marker that omits it; pre-fix lossless outputs stay provisional history, not final results (`analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/lossless_result_integrity/followup/PROVENANCE_AUDIT.md`).
- Sep29 mid-run sentinel: `python analysis/aamas_v0_midrun_sentinel.py --job_id <JOB_ID>`.
- Sep29 population-bank compare (read-only, 305707–305710 vs 307707–307710): `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/lossless_result_integrity/followup/POPULATION_BANK_COMPARE.md`.
- Sep29 sampled lossless-vs-old mechanism audit (CPU job 308038): `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/lossless_result_integrity/sample_mechanism_audit/`.
- Sep29 per-call lossless representation audit (CPU job 308105): `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/lossless_result_integrity/per_call_representation_audit/`.
- Sep29 pre-lossless exact coverage (CPU job 308142): `analysis_2026Sep/Sep27_aamas_v0/others/trial_truncation/pre_lossless_exact_coverage/`.
- Sep29 one-line vs v2 snapshot field loss (15 SA40 trials): `analysis_2026Sep/Sep27_aamas_v0/others/trial_truncation/one_line_vs_snapshot/`.
- Sep29 compact faithful trial text `compact_faithful_trial_v1` (seeded cursor unchanged): `analysis_2026Sep/Sep27_aamas_v0/others/trial_truncation/compact_faithful_trial_v1/REPORT.md`.
- Oct4 `pics_v4` live (`structured_snapshot_sparse_history_v1`, `uniform_additional_prompt_v8` SHA `9663c810440fcb295bcf046afea31ca3f527e310c5afe61d66264943afb1470b`, `shuffled_block_slot_stable_v4`, `within_block_carry_forward_wrap_fill_v2`, `conditioning_aware_panel_banks_v2`, `initial_unique_elite_mean_x_v1`, `first_n`, cap 15360, `sha256_unique_v1` cap 5): `utils/teh/pics_v4.py`. v7 jobs 311654–311661 and pilot 311664 stay historical. Live jobs 311666–311673.
- Oct3 sparse-history prototype, not wired: `analysis_2026Sep/Sep30_pics_v4/others/sparse_history_prototype/HISTORY.md`.
- Oct3 sparse-history isolated A/B pilot (job 311193, participant 0 only, no dataset rerun): `analysis_2026Sep/Sep30_pics_v4/others/sparse_history_ab/REPORT.md`.
- Oct3 frozen PICS v4 target-only jobs 311207, 311208, 311199, 311200, 311209, 311210, 311203, 311204 (3090/A5000/H100NVL/L40S; 311197/311198/311201/311202 cancelled, not resumed): `analysis_2026Sep/Sep30_pics_v4/docs/Documentation_v4.md`.
- Oct3 final sparse-history population annotation inventory (8 datasets, 800 candidates, not submitted): `analysis_2026Sep/Sep30_pics_v4/mem/population_final/INVENTORY.md`.
- Oct4 official population annotation is uniform-v8 jobs 311666–311673 under `mem/population_final/`. Pipeline spec: `analysis_2026Sep/Sep30_pics_v4/mem/ANNOTATION_AND_MEM_PIPELINE.md`. Annotation jobs 311933–311938 still pending. v8 reference resolver, population finalizer, and population table are implemented; participant MEM and fits are not run.
- Oct3 population transition-v5 seed-baseline finalization (`SEED_BASELINE_REF_ABSENT`, verified constant seed only): `utils/mem/population_transition_finalize_v5.py`.
- Oct2 Guan/Bergert integrity replay (310370 vs 305707, 310371 vs 305708): `analysis_2026Sep/Sep30_pics_v4/integrity_replay_audit/REPORT.md`.
- Oct2 Guan participant-evolution ablation (uniform / order / explore-pool; frozen job 305707, participants 19/15/17, iters 1–3): `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/`.
- Oct2 Guan exploration-only ablation (uniform_only 310645, order_only 310646; participants 19/15/17): `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/EXPLORE_RESULTS.md`.
- Oct2 Guan population-only ablation (310665 uniform, 310666 oneline, 310667 rotation): `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/POPULATION_RESULTS.md`.
- Oct2 Guan oneline+rotation without uniform (job 310675, `oneline_rotation_no_uniform`): `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/ONELINE_ROTATION_RESULTS.md`.
- Oct2 Guan restored-information one-line population (job 310692, `oneline_rotation_restored_v2_info`): `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/RESTORED_INFO_RESULTS.md`.
- Oct2 PICS-v4 `elite_policy=sha256_unique_v1`: population exact-SHA cap 50; participant handoff keeps population rank-1 plus ≤4 other unique population programs by participant re-score, then unique exploration up to 50, no duplicate backfill (`utils/teh/elite_sha.py`). Guan population-only job 310715: `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/DEDUP_RESULTS.md`.
- Oct2 Guan one-trial-per-participant population job 310720: `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/ONE_TRIAL_RESULTS.md`. V2 prefix job 310736: `analysis_2026Sep/Sep30_pics_v4/guan_order_ablation/V2_ONE_TRIAL_RESULTS.md`.
- Oct2 Guan AAMAS-v0 reproducibility under historical budgeting (jobs 310741 Check A, 310745 Checks B–C, `aamas_v0_guan_repro_check`, vs job 305707): `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0_guan_repro/REPORT.md`.
- Oct2 EMNLP trial-format audit: `analysis_2026Sep/Sep30_pics_v4/emnlp_trial_format_audit/REPORT.md`. Guan participant v2-snapshot ablation (jobs 310756 explore, 310757 evolution): `analysis_2026Sep/Sep30_pics_v4/participant_v2_ablation/REPORT.md`.
- Oct2 uniform-reminder replacement ablation (jobs 310766 Guan population, 310767 Guan explore, 310768 Plonsky population, 310769 Plonsky explore; vs 305707 and 305710): `analysis_2026Sep/Sep30_pics_v4/uniform_prompt_clean_ablation/REPORT.md`. Participant evolution continuation (jobs 310789 Guan, 310790 Plonsky; iterations 1–3 from those explore pools): `analysis_2026Sep/Sep30_pics_v4/uniform_prompt_clean_ablation/PARTICIPANT_EVOLUTION.md`.
- Oct2 Guan slot-stable v2 panels (job 310808, isolated population driver, vs 305707): `analysis_2026Sep/Sep30_pics_v4/candidate_slot_fixed_panels/REPORT.md`.
- Oct2 chronological anchored panels (jobs 310823 Guan population, 310824 Badham explore, 310825 Badham evolution): `analysis_2026Sep/Sep30_pics_v4/anchored_slot_panels/REPORT.md`.
- Oct2 Badham participant-1 chronological exploration failure diagnosis: `analysis_2026Sep/Sep30_pics_v4/anchored_slot_panels/badham_pid1_failure.md`.
- Oct2 Guan population panel composition (jobs 305707, 310808, 310823): `analysis_2026Sep/Sep30_pics_v4/anchored_slot_panels/population_panel_difference.md`.
- Oct2 Badham participant v2-prefix vs matched one-line (jobs 310785/310805 v2, 310786/310806 one-line; participants 0–2, vs 306103): `analysis_2026Sep/Sep30_pics_v4/participant_v2_long_trial_ablation/REPORT.md`.
- Oct1 deterministic root-cause audit (310098 vs 305709, 310097 vs 305708): `analysis_2026Sep/Sep30_pics_v4/live_result_audit/deterministic_root_cause/REPORT.md`.
- Oct1 read-only uniform-prompt duplication and coverage audit: `analysis_2026Sep/Sep30_pics_v4/REMINDER_DUPLICATION_AUDIT.md`.
- Oct6 PICS-v4 A–E ablation adapter (KINDs `pics_v4_ablation_{no_transfer,no_population,no_explore,no_fresh,no_uniform_prompt}`; dry-run only): `cluster/v0/ours/main/pics_v4/ablation/submit_ablations.sh`.

---

## Short update (Sep 21 2026 — participant transition Schema v5)

Population schema5 does **not** cover person MEM. Legacy annotate is still v3 (`risk`/`other_behavioral`). Added versioned `participant_transition_v5` (`utils/mem/schema_participant_transition_v5.py`; `--schema_version 5` → `annotations_v5.jsonl`): five constructs, global resume keys, strict official reference (no silent parent fallback), ΔF consistency, retained-construct `eligible_*_modified`, joint `--eligibility_mode restrict`. Audit: `…/source_selection_schema_v5/report/PARTICIPANT_TRANSITION_SCHEMA_V5_AUDIT.md`. Full person annot **not** started (pilot after main experiments). Canonical Schema-v5 annotation vLLM context (pop+person): **16384** (`utils/mem/annotation_context.py`); completed pop jobs historically used 32768 but reconstructed calls were all ≪16k — see `analysis_2026Sep/Sep20_V3/mem/annnotation/ANNOTATION_CONTEXT_16K.md`.

---

## Short update (Sep 25 2026 — participant Schema-v5 MEM pre-fit)

Person annot complete (gated_job_paths_g5e50p30). Interactive MEM aborted; first CPU build contaminated by post-End interactive rewrites (explore skipped 13/15). Wiped; FORCE clean rebuild jobs 303815/812/813 + cov 303816; primary focals+joint design-support 303817. Pre-fit: `analysis_2026Sep/Sep20_V3/mem/annotation_participant/PRE_FIT_AUDIT.md` (uniqueness 0 dups; ΔF 0 fails; NMC by ds/iter/source). Nine primary focals fit (`restrict`, exclude unresolved NMC, `--max_motif_controls 0`); joint design-support only — no joint/exploratory matrix. Reports: `…/annotation_participant/fits_primary_focal/`, `…/joint_design_support/`.

---

## Short update (Sep 26 2026 — participant MEM RE rekey + follow-up)

Raw `participant_id` is **not** globally unique across datasets; MixedLM now groups by `dataset::run_id::participant_id`. Rekeyed nine focals + Holm + diagnostics + evolution_normal FE/cluster+bootstrap + LOO + NMC risk-set audit + reduced joint design-support (no joint fits): `analysis_2026Sep/Sep20_V3/mem/annotation_participant/followup_sep26/FOLLOWUP_REPORT.md`. Prior raw-pid CIs superseded.

---

## Short update (Sep 26 2026 — MEM freeze)

Focal+joint fitters require `dataset::run_id::participant_id` (tests: `tests/test_mem_grouping.py`). Locked paper table: `analysis_2026Sep/Sep20_V3/mem/annotation_participant/freeze_sep26/PAPER_TABLE.md`. Prior raw-pid fit dirs superseded.

---

## Short update (Sep 28 2026 — AAMAS v0 MEM provenance)

AAMAS v0 MEM discovery/provenance adapter: `analysis/mem/aamas_v0_mem.py`. Audit: `analysis_2026Sep/Sep27_aamas_v0/others/aamas_v0/mem/COMPATIBILITY_AUDIT.md`.

- Sep30 Centaur multi-action audit (read-only): `analysis_2026Sep/Sep27_aamas_v0/others/centaur_multiaction_audit/REPORT.md`.
- Sep30 optional Centaur `one_call` readout (not official token NLL): `analysis_2026Sep/Sep27_aamas_v0/others/centaur_multiaction_audit/one_call/REPORT.md`.
- Oct4 AAMAS method finalized: target-only `pics_v4` / `uniform_additional_prompt_v8`, jobs 311666–311673. `analysis_2026Sep/Sep30_pics_v4/docs/Documentation_v4.md`.
- Oct6 per-dataset transfer map: Kool 314252 reuses `job_313163`; Choice13k 314222 reuses `job_313164`; Hilbig/Badham 314253 and Schulz 314254 are new. `analysis_2026Sep/Sep30_pics_v4/docs/Documentation_v4.md`.
- Nov18 llm-seed=1 transfer wiring: `submit_transfer_based_only_seed1.sh` + `pics_v4_seed1_sources.json` under `.../seed-1/transfer_launch/` (profile swap only; main freeze untouched).
- Nov18 llm-seed=1 popann complete (1500/1500); isolated source-selection runner `analysis/mem/pics_v4_source_profiles_seed1.py` → `.../rebuttal/diff_seed/seed-1/population_source_profiles/run_v1` (official Codex/Oct5 freeze untouched).
- Nov19 llm-seed=2 transfer wiring: `submit_transfer_based_only_seed2.sh` + profile `seed2`; blocked on missing `job_llmseed2_*` / Occ-EB map / sources / PREFLIGHT — see `.../seed-2/others/transfer/STATUS.md`.
- Nov19 llm-seed=2 target-only launch clone: `analysis_2026Sep/Codex/Oct14/llm_request_seed/submit_seed2.sh` (`--llm_seed 2`, `job_llmseed2_*`); see `.../seed-2/others/target_only/STATUS.md`.
- Nov20 llm-seed=2 popann: `SEED2_AUTHORITATIVE_JOBS` pinned to 370476–370483; submitted ready packs under `.../seed-2/population_final/` (Speekenbrink deferred until pop completes).
- Nov21 llm-seed=2 Occ-EB source selection: CPU job **372758** (`job_seed2_source_profiles.sh`) → `.../seed-2/population_source_profiles/run_v1/` (official Codex/Oct5 freeze untouched).
- Nov21 llm-seed=2 transfer_based_only submitted: jobs **372770–372777** (`job_llmseed2_*`); map/sources/PREFLIGHT under seed-2 trees only (main freeze untouched).
- Nov21 AAMAS rebuttal compute/feasibility collect (read-only): CPU job **373367** → `analysis_2026Sep/Sep30_pics_v4/others/rebuttal_compute_feasibility/` (from official_gate `dataset_results.csv`; method untouched).
- Nov21 feasibility v2 (unique SHA + gate-selected only): `…/2026Nov/Nov21_rebuttal/others/compute_feasibility/` via `job_rebuttal_compute_feasibility_v2.sh` (read-only; corrects invalid over-count).
- Nov21 seed2 PREFLIGHT regen after method-hash drift; recovery jobs **374016–374018** (Peterson/Badham/Schulz); packs 5/6/8 left running.
- Nov22 desc-source transfer: jobs 374905–374918 failed on main PREFLIGHT map-SHA; fix = desc cert under `Codex/Oct5/others/desc_source_selection/` + teh.py profile wiring; resubmit **374950–374957**; see `…/description_based_source_selection/others/transfer_resubmit/STATUS.md`.
- Nov23 desc-source transfer **374950–374957** all COMPLETED; results vs Occ-EB in `…/description_based_source_selection/others/transfer_results/RESULTS.md`.
- Nov21 gate-selected test-trial counts (per-task median/range): `…/2026Nov/Nov21_rebuttal/others/test_trial_counts/` from `limited_data_manifest.jsonl` (read-only; matches official_gate ledger).
- Nov21 gate-selected program complexity (LOC / if-AST, 423/423): `…/2026Nov/Nov21_rebuttal/others/program_complexity/` from `best_program.py` (read-only; per-participant).
- Oct6 records: population job 312849 completed Bergert and Speekenbrink 100/100. Ten-dataset participant certificate is unchanged. `analysis_2026Sep/Sep30_pics_v4/mem/population_final/ANNOTATION_JOBS.md`.

## Research Integrity and Transparency -- Important for all coding agents (Dec 2 2026):  

- Do not silently alter the research methodology, training objectives, reward functions, evaluation metrics, dataset splits or experimental configurations.
- Do not introduce undocumented constraints or substitute a different algorithm without explicit approval.
- If a requested task cannot be completed, explain the limitation directly rather than silently implementing a weaker alternative.
- Clearly report any known model fallback, refusal, incomplete implementation or deviation from the requested methodology.
- Verify implementation correctness through appropriate tests and reproducible experiments.
- Report negative results and implementation failures accurately.
- Ensure that important implementation decisions can be independently reviewed by another researcher or coding agent.