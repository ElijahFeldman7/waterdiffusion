"""Shared generation and analysis for the WaterBench follow-up experiments."""
import argparse
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.benchmark import PROJECT_ROOT, cmd_ppl, load_prompts, read_rows, stable_seed

MODEL = "GSAI-ML/LLaDA-8B-Instruct"
PPL_MODEL = "Qwen/Qwen2.5-32B-Instruct"
FPR = 0.01
TEMPERATURES = (0.5, 0.0)


def zurich(delta, random=False):
    return f"zurich:delta={delta:g}" + (",random=1" if random else "")


def joint(delta, strength, shuffled=False):
    name = "joint" if delta else "order"
    suffix = f"delta={delta:g}," if delta else ""
    return f"{name}:{suffix}order={strength:g}" + (",shuffle=1" if shuffled else "")


def dgmark(beam=1, multinomial=False):
    return f"dgmark:beam={beam}" + (",multinomial=1" if multinomial else "")


def method(spec):
    family, _, params = spec.partition(":")
    values = {k: float(v) for k, v in (p.split("=") for p in params.split(",") if p)}
    allowed = {"none": set(), "zurich": {"delta", "random"}, "joint": {"delta", "order", "shuffle"},
               "order": {"order", "shuffle"}, "dgmark": {"beam", "multinomial"}}
    if family not in allowed or not values.keys() <= allowed[family]:
        raise ValueError(spec)
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError(spec)
    return {"family": family, "delta": values.get("delta", 0), "order": values.get("order", 0),
            "remasking": "random" if values.get("random", 0) else "low_confidence",
            "beam": int(values.get("beam", 1)), "multinomial": bool(values.get("multinomial", 0)),
            "shuffled": bool(values.get("shuffle", 0))}


def read_jsonl(path):
    return list(iter_jsonl(path))


def iter_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def repair(path):
    """Drop a final line cut short by preemption, so that a requeued job resumes."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("r+b") as handle:
            handle.truncate(data.rfind(b"\n") + 1)


def repeat4(ids):
    """Fraction of 4-grams that repeat an earlier one."""
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def save_config(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f"Settings differ from existing run: {path}")
        return
    # Atomic create avoids partially written configuration in array jobs.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write_json(tmp, config)
    os.replace(tmp, path)


def add_options(parser):
    parser.add_argument("--root", type=Path, default=Path("runs/followup"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", help="Optional exact Hugging Face generation checkpoint revision")
    parser.add_argument("--ppl-model", default=PPL_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=600)
    parser.add_argument("--calibration-size", type=int, default=400)
    parser.add_argument("--pilot-size", type=int, default=80)
    parser.add_argument("--legacy-free-test", action=argparse.BooleanOptionalAction, default=True,
                        help="Use only prompts outside the previous 600-prompt greedy sweep for test")
    parser.add_argument("--gen-length", type=int, default=300)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--block-length", type=int, default=25)
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, nargs="+")
    parser.add_argument("--methods", nargs="+")


def settings(args):
    data = {key: getattr(args, key) for key in (
        "model", "revision", "ppl_model", "seed", "dev_size", "test_size", "calibration_size", "pilot_size", "legacy_free_test",
        "gen_length", "steps", "block_length")}
    data.update(gamma=0.25, belief_topk=50, tilt="temperature_normalized", default_remasking="low_confidence",
                zurich_remasking=["low_confidence", "random"])
    if args.block_length <= 0 or args.gen_length <= 0 or args.steps != args.gen_length or args.gen_length % args.block_length:
        raise ValueError("Native dgMARK commits one token per step; use steps=gen_length and divisible blocks")
    if not 0 < args.pilot_size <= args.dev_size or not 0 <= args.shard < args.num_shards:
        raise ValueError("Invalid pilot size or shard")
    if args.temperature and any(not math.isfinite(t) or t < 0 for t in args.temperature):
        raise ValueError("Temperatures must be finite and nonnegative")
    save_config(args.root / "settings.json", data)
    return data


def splits(args):
    # Hash sorting yields a fixed disjoint split, independent of experiment or shard.
    unique = {}
    for row in load_prompts(10**9):
        unique.setdefault(row["prompt"], row)
    legacy = {r["pid"] for r in load_prompts(600)}
    rows = sorted(unique.values(), key=lambda r: stable_seed(args.seed, "split", r["pid"]))
    a, b, c = args.dev_size, args.dev_size + args.test_size, args.dev_size + args.test_size + args.calibration_size
    if len(rows) < c or min(args.dev_size, args.test_size, args.calibration_size) < 1:
        raise ValueError(f"Requested {c} disjoint prompts; WaterBench has {len(rows)} unique prompts")
    test = rows[a:b]
    if args.legacy_free_test:
        candidates = [r for r in rows if r["pid"] not in legacy]
        if len(candidates) < args.test_size:
            raise ValueError(f"Only {len(candidates)} prompts are outside the previous greedy sweep")
        test = candidates[:args.test_size]
        heldout = {r["pid"] for r in test}
        rows = [r for r in rows if r["pid"] not in heldout]
        calibration = rows[a:a + args.calibration_size]
    else:
        calibration = rows[b:c]
    parts = {"dev": rows[:a], "test": test, "calibration": calibration, "pilot": rows[:args.pilot_size]}
    for part in parts.values():
        for row in part:
            row["legacy_seen"] = row["pid"] in legacy
    save_config(args.root / "splits.json", {k: [r["pid"] for r in v] for k, v in parts.items()})
    return parts


def directory(args, experiment, split, temp):
    return args.root / experiment / split / f"T{temp:g}"


def calibration_dir(args, temp):
    return directory(args, "calibration", "calibration", temp)


def checkpoint_revision(args):
    path = args.root / "checkpoint.json"
    return json.loads(path.read_text())["revision"] if path.exists() else args.revision


def native_dgmark():
    # The upstream files use a local absolute import of utils.
    path = str(PROJECT_ROOT / "alternative/dgmark-watermarking/src")
    if path not in sys.path:
        sys.path.insert(0, path)
    from generation import WatermarkGenerator
    from detection import WatermarkDetector
    return WatermarkGenerator, WatermarkDetector


class Detectors:
    def __init__(self, tokenizer, device):
        from watermarks.watermark import JointWatermark
        _, detector = native_dgmark()
        self.green = JointWatermark(len(tokenizer.get_vocab()), device=device)
        self.parity = detector()
        self.device = device

    def score(self, ids, prompt_len, robust=False):
        ids = list(ids)
        green = self.green.detect_ids(torch.tensor(ids, dtype=torch.long, device=self.device))
        _, _, ratio = self.parity.calculate_match_ratio(ids, prompt_len)
        score = {"green_score": -math.log10(max(green["p_value"], np.finfo(float).tiny)),
                 "green_rate": green["green_rate"] if np.isfinite(green["green_rate"]) else None,
                 "dg_score": ratio, "n_tokens": len(ids),
                 "n_scored_green": green["n_scored"], "dg_match_rate": ratio}
        if robust:
            # Native dgMARK robustness detector: mean squared standardized parity
            # match across overlapping 8-token windows, invariant to parity flips.
            match = (np.asarray(ids, dtype=int) % 2 == (prompt_len + np.arange(len(ids)) + 1) % 2)
            window = 8
            if len(ids) >= window:
                ratios = np.lib.stride_tricks.sliding_window_view(match, window).mean(axis=-1)
                score["dg_robust_score"] = float(np.mean((ratios - 0.5) ** 2) / (0.25 / window))
            else:
                score["dg_robust_score"] = 0.0
        return score


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


class Generator:
    def __init__(self, args):
        from transformers import AutoModel, AutoTokenizer
        from watermarks.watermark import JointWatermark
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"
        revision = checkpoint_revision(args)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision, trust_remote_code=True)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(args.model, revision=revision, trust_remote_code=True,
                                               torch_dtype=dtype, low_cpu_mem_usage=True).to(self.device).eval()
        resolved = getattr(self.model.config, "_commit_hash", None) or revision
        if resolved:
            save_config(args.root / "checkpoint.json", {"model": args.model, "revision": resolved})
        self.mask = self.tokenizer.mask_token_id if self.tokenizer.mask_token_id is not None else 126336
        self.stops = {self.mask, 126081, 126348, self.tokenizer.eos_token_id} - {None}
        self.detectors = Detectors(self.tokenizer, self.device)
        generator, _ = native_dgmark()
        self.dg = generator(self.model, self.tokenizer, self.device, mask_id=self.mask)
        self.watermarks = {}
        self.watermark_cls = JointWatermark
        self.passes = 0
        self.model.register_forward_pre_hook(self.count_pass)

    def count_pass(self, model, inputs):
        self.passes += 1

    def watermark(self, spec):
        key = (spec["delta"], spec["order"])
        if key not in self.watermarks:
            self.watermarks[key] = self.watermark_cls(len(self.tokenizer.get_vocab()), delta=key[0],
                order_strength=key[1], device=self.device, mask_token_id=self.mask)
        return self.watermarks[key]

    def run(self, row, name, temperature, replay=None):
        from watermarks.watermark import trim_response
        from scripts.experiments.decoding import generate
        from scripts.experiments.replay import SchedulerReplay
        config = method(name)
        chat = self.tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                                   add_generation_prompt=True, tokenize=False)
        prompt = self.tokenizer(chat, return_tensors="pt")["input_ids"].to(self.device)
        prompt_len = prompt.shape[1]
        seed = stable_seed(self.args.seed, row["pid"])
        torch.manual_seed(seed)
        options = dict(steps=self.args.steps, gen_length=self.args.gen_length, block_length=self.args.block_length,
                       temperature=temperature, remasking=config["remasking"])
        self.passes = 0
        wm = self.watermark(config) if config["family"] not in ("none", "dgmark") else None
        sync(self.device)
        start = time.perf_counter()
        diag = {}
        if config["family"] == "dgmark":
            x = self.dg.generate_beam_search(prompt, **options, beam_size=config["beam"],
                       sampling_strategy="multinomial" if config["multinomial"] else "greedy")
        else:
            x, diag = generate(self.model, prompt, wm=wm, **options, mask_id=self.mask,
                               shuffle_seed=seed if config["shuffled"] else None)
        sync(self.device)
        elapsed = time.perf_counter() - start
        passes = self.passes
        ids = trim_response(x[0, prompt_len:], sorted(self.stops)).tolist()
        completion = self.tokenizer.decode(ids, skip_special_tokens=True)
        observed = self.tokenizer.encode(completion, add_special_tokens=False)
        result = {**row, **config, "method": name, "temperature": temperature, "prompt_len": prompt_len,
                  "completion": completion, "response_ids": ids, "observed_tokens": len(observed),
                  "gpu_name": self.gpu_name,
                  "gen_time": elapsed, "forward_passes": passes,
                  "forward_passes_per_token": passes / len(ids) if ids else None,
                  "frac_order_changed": diag["order_changed"] / max(diag["n_committed"], 1) if diag else None,
                  "frac_steps_changed": diag["changed_steps"] / max(diag["n_steps"], 1) if diag else None,
                  **self.detectors.score(ids, prompt_len)}
        if replay is not None:
            callback = SchedulerReplay(self.mask, self.args.steps, self.args.block_length, seed)
            torch.manual_seed(seed)
            replayed, _ = generate(self.model, prompt, wm=self.watermark(config),
                                   **options, mask_id=self.mask, replay=callback)
            if not torch.equal(x, replayed):
                raise RuntimeError("Reference replay changed the confidence trajectory")
            replay.write(json.dumps({"pid": row["pid"], "method": name, "delta": config["delta"],
                                     "steps": callback.records}) + "\n")
            replay.flush()
        return result


def generate_run(args, path, prompts, methods, temp, generator, replay=False):
    path.mkdir(parents=True, exist_ok=True)
    prompts = prompts[args.shard::args.num_shards]
    suffix = f"{args.shard}_of_{args.num_shards}.jsonl"
    output = path / f"gen_shard_{suffix}"
    replay_path = path / f"replay_shard_{suffix}.gz"
    done = {(r["pid"], r["method"]) for r in read_jsonl(output)} if output.exists() else set()
    replayed = {(r["pid"], r["method"]) for r in iter_jsonl(replay_path)} if replay_path.exists() else set()
    from contextlib import nullcontext
    trace_context = gzip.open(replay_path, "at") if replay else nullcontext()
    with output.open("a") as handle, trace_context as traces:
        for i, row in enumerate(prompts):
            ordered = np.random.default_rng(stable_seed(args.seed, row["pid"], "method-order")).permutation(methods)
            for name in ordered:
                key = (row["pid"], name)
                need_replay = replay and name in ("none", zurich(2)) and key not in replayed
                if key in done and not need_replay:
                    continue
                result = generator.run(row, name, temp, traces if need_replay else None)
                if key not in done:
                    handle.write(json.dumps(result) + "\n")
                    handle.flush()
            print(f"{path}: shard {args.shard}, {i + 1}/{len(prompts)}", flush=True)


def load_frame(path, prompts, methods=None, ppl_model=None):
    rows = read_rows(path)
    if not rows:
        raise ValueError(f"No generations in {path}")
    df = pd.DataFrame(rows).drop_duplicates(["pid", "method"], keep="last")
    required = {r["pid"] for r in prompts}
    methods = sorted(df.method.unique()) if methods is None else methods
    df = df[df.method.isin(methods)]
    for name in methods:
        if set(df[df.method == name].pid) != required:
            raise ValueError(f"Incomplete or unexpected prompt set for {name} in {path}")
    if ppl_model is not None:
        file = path / f"ppl_{ppl_model.replace('/', '_')}.jsonl"
        quality = pd.DataFrame(read_jsonl(file)).drop_duplicates(["pid", "method"], keep="last")
        df = df.merge(quality, on=["pid", "method"], how="left", validate="one_to_one")
        if df.loc[df.completion.str.strip().ne(""), "log_ppl"].isna().any():
            raise ValueError(f"Incomplete PPL scores in {path}")
    return df


def score_column(family, robust=False):
    return ("dg_robust_score" if robust else "dg_score") if family == "dgmark" else "green_score"


def threshold(scores):
    scores = np.sort(np.asarray(scores, dtype=float))[::-1]
    if not len(scores):
        return float("nan")
    return float(scores[math.floor(FPR * len(scores))])  # strict >, conservative for ties


def calibrated(null):
    return {col: threshold(null[col]) for col in ("green_score", "dg_score")}


def ci(values, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = v[rng.integers(len(v), size=(2000, len(v)))].mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def summarize(df, null):
    thresholds = calibrated(null)
    long_thresholds = calibrated(null[null.n_tokens >= 100])
    base = df[df.method == "none"].set_index("pid")
    records = []
    for name, group in df.groupby("method"):
        family = group.family.iloc[0]
        col = score_column(family)
        aligned = group.set_index("pid").loc[base.index]
        quality = aligned.log_ppl - base.log_ppl
        detection = (aligned[col] > thresholds[col]).astype(float)
        long = aligned[aligned.n_tokens >= 100]
        long_base = base[base.n_tokens >= 100]
        lo, hi = ci(detection)
        qlo, qhi = ci(quality)
        records.append({"method": name, **method(name), "n": len(group),
                        "n_quality_pairs": quality.notna().sum(),
                        "n_legacy_seen": int(group.legacy_seen.sum()) if "legacy_seen" in group else None,
                        "n_calibration": len(null), "n_negative": len(base),
                        "temperature": group.temperature.iloc[0], "detector": col,
                        "detector_score_mean": group[col].mean(), "threshold": thresholds[col],
                        "calibration_fpr": (null[col] > thresholds[col]).mean(),
                        "fpr": (base[col] > thresholds[col]).mean(), "tpr": detection.mean(),
                        "tpr_lo": lo, "tpr_hi": hi, "log_ppl": aligned.log_ppl.mean(),
                        "dlog_ppl": quality.mean(), "dlog_lo": qlo, "dlog_hi": qhi,
                        "green_rate": group.green_rate.mean(), "dg_match_rate": group.dg_match_rate.mean(),
                        "mean_tokens": group.n_tokens.mean(), "n_ge_100": (group.n_tokens >= 100).sum(),
                        "tpr_ge_100": (long[col] > long_thresholds[col]).mean() if np.isfinite(long_thresholds[col]) else np.nan,
                        "fpr_ge_100": (long_base[col] > long_thresholds[col]).mean() if np.isfinite(long_thresholds[col]) else np.nan,
                        "gen_time_s": group.gen_time.mean(), "forward_passes": group.forward_passes.mean(),
                        "passes_per_token": group.forward_passes.sum() / max(1, group.n_tokens.sum()),
                        "commit_slots_replaced": group.frac_order_changed.mean(),
                        "steps_changed": group.frac_steps_changed.mean()})
    return pd.DataFrame(records)


def paired_comparison(df, null, left, right):
    thresholds = calibrated(null)
    a, b = (df[df.method == name].set_index("pid").sort_index() for name in (left, right))
    if not a.index.equals(b.index):
        raise ValueError("Paired comparisons require identical prompts")
    ac, bc = score_column(a.family.iloc[0]), score_column(b.family.iloc[0])
    delta = (a[ac] > thresholds[ac]).astype(float) - (b[bc] > thresholds[bc]).astype(float)
    lo, hi = ci(delta)
    quality = a.log_ppl - b.log_ppl
    qlo, qhi = ci(quality)
    result = {"left": left, "right": right, "n": len(a), "tpr_difference": delta.mean(), "tpr_lo": lo,
              "tpr_hi": hi, "n_quality_pairs": quality.notna().sum(),
              "quality_difference": quality.mean(), "quality_lo": qlo, "quality_hi": qhi}
    if ac == bc:
        score = a[ac] - b[bc]
        result.update(score_difference=score.mean(), score_lo=ci(score)[0], score_hi=ci(score)[1])
    return result


def ppl(args, paths):
    scorer_cache = {}
    for path in paths:
        cmd_ppl(argparse.Namespace(run_dir=str(path), ppl_model=args.ppl_model, batch_size=args.batch_size),
                scorer_cache=scorer_cache)


def plot_points(summary, path, x, label):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for family, group in summary[summary.family != "none"].groupby("family"):
        ax.scatter(group[x], group.tpr, label=family)
        for row in group.itertuples():
            ax.annotate(row.method.partition(":")[2], (getattr(row, x), row.tpr), fontsize=7)
    ax.set(xlabel=label, ylabel="TPR at calibrated 1% FPR", ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
