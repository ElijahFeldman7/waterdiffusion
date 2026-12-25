import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from scripts.benchmark import stable_seed
from scripts.experiments.robustness.attacks import (
    DIPPER_MODEL, DIPPER_TOKENIZER, INSTRUCTION_MODEL, LOCAL_ATTACKS, MLM_MODEL, PARAPHRASES,
    PARAPHRASE_PROMPT, SEVERITIES, TRANSLATION_MODELS, edit_vocabulary, load_editor, local_edit,
)
from scripts.experiments.common import (
    Detectors, add_options, calibration_dir, checkpoint_revision, dgmark, directory, load_frame, read_jsonl,
    save_config, score_column, settings, splits, threshold,
)
from scripts.experiments.quality import locked

LENGTHS = (50, 100, 200)


def sources(args, prompts, temp):
    lock = locked(args, temp)
    point = next(p for p in lock["points"] if p["label"] == args.point)
    names = ["none", point["zurich"], dgmark(), dgmark(3), point["joint"]]
    test = load_frame(directory(args, "quality", "test", temp), prompts["test"], names)
    null = load_frame(calibration_dir(args, temp), prompts["calibration"], ["none"])
    test["split"] = "test"
    null["split"] = "calibration"
    return pd.concat([test, null], ignore_index=True), names


def score_record(row, attack, severity, edited, budget, achieved, tokenizer, detectors, kind):
    from rapidfuzz.distance import Levenshtein
    text = row["completion"]
    original = tokenizer.encode(text, add_special_tokens=False)
    transformed = tokenizer.encode(edited, add_special_tokens=False)
    n = len(original)
    word_n = len(text.split())
    prompt_len = row["prompt_len"]

    def score(ids):
        return detectors.score(ids, prompt_len, robust=True)

    out = {key: row[key] for key in ("pid", "method", "family", "split", "prompt_len")}
    out.update(attack=attack, severity=severity, completion=edited, original_tokens=n,
               observed_tokens=len(transformed), original_words=word_n, observed_words=len(edited.split()),
               token_edit_fraction=Levenshtein.distance(original, transformed) / n if n else None,
               word_edit_fraction=Levenshtein.distance(text.split(), edited.split()) / word_n if word_n else None,
               budget_words=budget, achieved_words=achieved)
    scores = {"full": score(transformed)}
    clean = {"full": score(original)}
    if kind == "local" and attack in ("deletion", "insertion"):
        length = min(n, len(transformed))
        scores["matched"] = score(transformed[:length])
        clean["matched"] = score(original[:length])
        out["matched_tokens"] = length
    elif kind == "paraphrase":
        for length in LENGTHS:
            if len(transformed) >= length:
                scores[str(length)] = score(transformed[:length])
            if n >= length:
                clean[str(length)] = score(original[:length])
    out["scores"], out["clean_scores"] = scores, clean
    return out


def transform(args, path, source, attacks, kind, vocabulary):
    from transformers import AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=checkpoint_revision(args), trust_remote_code=True)
    detectors = Detectors(tokenizer, device)
    prompt_ids = sorted(set(source.pid))
    assigned = set(prompt_ids[args.shard::args.num_shards])
    source = source[source.pid.isin(assigned)].sort_values(["split", "pid", "method"])
    for attack in attacks:
        file = path / f"{attack}_shard_{args.shard}_of_{args.num_shards}.jsonl"
        done = {(r["split"], r["pid"], r["method"], r["severity"]) for r in read_jsonl(file)} if file.exists() else set()
        editor = None
        severities = SEVERITIES if kind == "local" else (None,)
        with file.open("a") as handle:
            for i, row in enumerate(source.to_dict("records")):
                text = row["completion"]
                for severity in severities:
                    key = (row["split"], row["pid"], row["method"], severity)
                    if key in done:
                        continue
                    seed = stable_seed(args.seed, row["pid"], attack, severity)
                    if attack not in ("deletion", "insertion", "substitution") and text.strip() and severity != 0 and editor is None:
                        editor = load_editor(attack, device)
                    if kind == "local":
                        edited, budget, achieved = local_edit(text, attack, severity, np.random.default_rng(seed), vocabulary, editor)
                    else:
                        torch.manual_seed(seed)
                        edited = editor(text) if text.strip() else text
                        budget, achieved = None, None
                    result = score_record(row, attack, severity, edited, budget, achieved, tokenizer, detectors, kind)
                    handle.write(json.dumps(result) + "\n")
                    handle.flush()
                if (i + 1) % 25 == 0:
                    print(f"{attack}, shard {args.shard}: {i + 1}/{len(source)}", flush=True)
        del editor
        if device == "cuda":
            torch.cuda.empty_cache()


def load_results(path, source, attacks, kind):
    records = []
    source_keys = set(zip(source.split, source.pid, source.method))
    for attack in attacks:
        unique = {}
        for file in sorted(path.glob(f"{attack}_shard_*.jsonl")):
            for row in read_jsonl(file):
                key = (row["split"], row["pid"], row["method"], row["severity"])
                unique[key] = row
        severities = SEVERITIES if kind == "local" else (None,)
        expected = {(*key, severity) for key in source_keys for severity in severities}
        if set(unique) != expected:
            raise ValueError(f"Incomplete attack {attack}: {len(unique)}/{len(expected)} rows in {path}")
        records.extend(unique.values())
    return pd.DataFrame(records)


def score_series(group, column, length, detector):
    return group[column].map(lambda scores: scores.get(length, {}).get(detector, np.nan)).astype(float)


def auc(positive, negative):
    p, n = len(positive), len(negative)
    if not p or not n:
        return np.nan
    ranks = rankdata(np.concatenate([positive, negative]))
    return float((ranks[:p].sum() - p * (p + 1) / 2) / (p * n))


def fraction(values, cutoff):
    return float((values > cutoff).mean()) if len(values) and np.isfinite(cutoff) else np.nan


def summarize_condition(group, length):
    calibration = group[group.split == "calibration"]
    test = group[(group.split == "test") & (group.method == "none")]
    records = []
    for name, rows in group[group.split == "test"].groupby("method"):
        if name == "none":
            continue
        detector = score_column(rows.family.iloc[0], robust=True)
        null = score_series(calibration, "scores", length, detector).dropna()
        heldout_null = score_series(test, "scores", length, detector).dropna()
        clean_null = score_series(calibration, "clean_scores", length, detector).dropna()
        clean_heldout_null = score_series(test, "clean_scores", length, detector).dropna()
        cutoff, clean_cutoff = threshold(null), threshold(clean_null)
        watermarked = score_series(rows, "scores", length, detector)
        clean = score_series(rows, "clean_scores", length, detector)
        eligible = watermarked.notna()
        paired = eligible & clean.notna()
        if length in ("full", "matched"):
            lengths = rows.loc[eligible, "observed_tokens" if length == "full" else "matched_tokens"]
        else:
            lengths = np.full(int(eligible.sum()), int(length))
        records.append({"method": name, "family": rows.family.iloc[0], "length": length,
            "n_total": len(rows), "n_reaching": int(eligible.sum()), "n_clean_reaching": int(clean.notna().sum()),
            "n_paired_reaching": int(paired.sum()), "n_calibration": len(null), "n_negative": len(heldout_null),
            "n_clean_calibration": len(clean_null), "n_clean_negative": len(clean_heldout_null),
            "mean_observed_tokens": float(np.mean(lengths)) if len(lengths) else np.nan,
            "mean_clean_tokens": rows.original_tokens.mean() if length == "full" else (
                rows.matched_tokens.mean() if length == "matched" else int(length)),
            "token_edit_fraction": rows.loc[eligible, "token_edit_fraction"].mean(),
            "word_edit_fraction": rows.loc[eligible, "word_edit_fraction"].mean(),
            "target_words": rows.budget_words.sum(min_count=1), "achieved_words": rows.achieved_words.sum(min_count=1),
            "threshold": cutoff, "calibration_fpr": fraction(null, cutoff), "heldout_fpr": fraction(heldout_null, cutoff),
            "tpr": fraction(watermarked[eligible], cutoff),
            "tpr_all_outputs": fraction(watermarked.fillna(-np.inf), cutoff),
            "clean_tpr": fraction(clean.dropna(), clean_cutoff), "clean_threshold": clean_cutoff,
            "clean_fpr": fraction(clean_heldout_null, clean_cutoff),
            "clean_calibration_fpr": fraction(clean_null, clean_cutoff),
            "paired_tpr": fraction(watermarked[paired], cutoff), "paired_clean_tpr": fraction(clean[paired], clean_cutoff),
            "roc_auc": auc(watermarked[eligible], heldout_null), "clean_roc_auc": auc(clean.dropna(), clean_heldout_null)})
    return records


def summarize(results, kind):
    records = []
    for (attack, severity), group in results.groupby(["attack", "severity"], dropna=False):
        lengths = ["full"]
        if kind == "paraphrase":
            lengths += list(map(str, LENGTHS))
        elif attack in ("deletion", "insertion"):
            lengths.append("matched")
        for length in lengths:
            records.extend({"attack": attack, "severity": severity, **r} for r in summarize_condition(group, length))
    return pd.DataFrame(records)


def plot_local(summary, path):
    import matplotlib.pyplot as plt
    for matched, attacks in [(False, LOCAL_ATTACKS), (True, ("deletion", "insertion"))]:
        fig, axes = plt.subplots(1, len(attacks), figsize=(4.5 * len(attacks), 4), sharey=True)
        for ax, attack in zip(axes, attacks):
            data = summary[(summary.attack == attack) & (summary.length == ("matched" if matched else "full"))]
            for name, group in data.groupby("method"):
                group = group.sort_values("severity")
                line, = ax.plot(group.token_edit_fraction, group.tpr, "o-", label=name)
                if matched:
                    ax.plot(group.token_edit_fraction, group.clean_tpr, "--", color=line.get_color())
            ax.set(title=attack.replace("_", " "), xlabel="Realized token edit fraction", ylim=(0, 1.05))
        axes[0].set_ylabel("TPR at calibrated 1% FPR")
        axes[0].legend(fontsize=7)
        if matched:
            fig.suptitle("Equal observed lengths (dashed: clean prefix)")
        fig.tight_layout()
        fig.savefig(path / ("matched_length.png" if matched else "local_edits.png"), dpi=200)
        plt.close(fig)


def plot_paraphrases(summary, path, metric="tpr"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for ax, attack in zip(axes.flat, PARAPHRASES):
        for name, group in summary[summary.attack == attack].groupby("method"):
            fixed = group[group.length != "full"].sort_values("mean_observed_tokens")
            full = group[group.length == "full"]
            line, = ax.plot(fixed.mean_observed_tokens, fixed[metric], "o-", label=name)
            ax.plot(fixed.mean_clean_tokens, fixed[f"clean_{metric}"], "--", color=line.get_color())
            ax.plot(full.mean_observed_tokens, full[metric], "s", color=line.get_color())
            ax.plot(full.mean_clean_tokens, full[f"clean_{metric}"], "s", mfc="none", color=line.get_color())
        ax.set(title=attack.replace("_", " "), xlabel="Observed LLaDA tokens", ylim=(0, 1.05))
    ylabel = "TPR at calibrated 1% FPR" if metric == "tpr" else "ROC-AUC"
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Dashed: clean text. Squares: full-text scores at mean observed length.")
    fig.tight_layout()
    fig.savefig(path / ("paraphrase_length.png" if metric == "tpr" else "roc_auc.png"), dpi=200)
    plt.close(fig)


def blind_fidelity(args, path, result, source):
    original = source[source.split == "test"].set_index(["pid", "method"])
    selected = []
    for (attack, name), group in result[result.split == "test"].groupby(["attack", "method"]):
        group = group.sort_values("pid")
        selected.extend(group.sample(n=min(args.blind_size, len(group)), random_state=stable_seed(args.seed, attack, name)).to_dict("records"))
    rng = np.random.default_rng(stable_seed(args.seed, "blind-fidelity"))
    items, keys = [], []
    for i, idx in enumerate(rng.permutation(len(selected))):
        row = selected[idx]
        src = original.loc[(row["pid"], row["method"])]
        items.append({"id": i, "prompt": src.prompt, "original": src.completion, "edited": row["completion"],
                      "fidelity_1_to_5": "", "notes": ""})
        keys.append({"id": i, "pid": row["pid"], "method": row["method"], "attack": row["attack"]})
    for filename, rows in [("blind_fidelity.csv", items), ("blind_fidelity_key.csv", keys)]:
        if not (path / filename).exists():
            pd.DataFrame(rows).to_csv(path / filename, index=False)
    if args.ratings:
        ratings = pd.read_csv(args.ratings).merge(pd.read_csv(path / "blind_fidelity_key.csv"), on="id", validate="one_to_one")
        ratings["fidelity_1_to_5"] = pd.to_numeric(ratings.fidelity_1_to_5, errors="coerce")
        rated = ratings[ratings.fidelity_1_to_5.between(1, 5)]
        rated.groupby(["method", "attack"]).fidelity_1_to_5.agg(["count", "mean", "median"]).reset_index().to_csv(path / "fidelity_summary.csv", index=False)


def main(kind):
    parser = argparse.ArgumentParser(description=f"Experiment 4: {kind} robustness")
    parser.add_argument("stage", choices=["transform", "report"])
    add_options(parser)
    parser.add_argument("--point", choices=["low", "middle", "high"], default="middle")
    possible = LOCAL_ATTACKS if kind == "local" else PARAPHRASES
    parser.add_argument("--attack", nargs="+", choices=possible)
    parser.add_argument("--blind-size", type=int, default=20, help="Fidelity ratings per method and paraphraser")
    parser.add_argument("--ratings")
    args = parser.parse_args()
    settings(args)
    prompts = splits(args)
    if args.ratings and args.temperature and len(args.temperature) != 1:
        parser.error("Use one temperature when importing blinded ratings")
    for temp in args.temperature or [0.5]:
        source, names = sources(args, prompts, temp)
        path = directory(args, "robustness", args.point, temp) / kind
        cfg = {"methods": names, "temperature": temp, "point": args.point, "attacks": list(possible),
               "word_budgets": list(SEVERITIES) if kind == "local" else None, "dg_window": 8,
               "observed_lengths": list(LENGTHS) if kind == "paraphrase" else None,
               "mlm": MLM_MODEL, "dipper": DIPPER_MODEL, "dipper_tokenizer": DIPPER_TOKENIZER,
               "instruction_model": INSTRUCTION_MODEL, "instruction_prompt": PARAPHRASE_PROMPT,
               "translation_models": list(TRANSLATION_MODELS)}
        save_config(path / "config.json", cfg)
        if args.stage == "transform":
            vocabulary = []
            if kind == "local":
                dev = load_frame(directory(args, "quality", "dev", temp), prompts["dev"], ["none"])
                vocabulary = edit_vocabulary(dev.completion)
            transform(args, path, source, args.attack or possible, kind, vocabulary)
        else:
            result = load_results(path, source, possible, kind)
            summary = summarize(result, kind)
            summary.to_csv(path / "summary.csv", index=False)
            if kind == "local":
                plot_local(summary, path)
            else:
                summary[["attack", "method", "length", "n_reaching", "n_negative", "roc_auc", "clean_roc_auc"]].to_csv(path / "roc_auc.csv", index=False)
                plot_paraphrases(summary, path)
                plot_paraphrases(summary, path, "roc_auc")
                blind_fidelity(args, path, result, source)
