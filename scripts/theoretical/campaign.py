"""Amarel replication of the completed WaterBench development experiments."""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.benchmark import stable_seed
from scripts.experiments import common, quality, scheduler, temperature
from scripts.experiments.common import joint
from scripts.experiments.decoding import shuffled_selection
from scripts.theoretical.decoding import generate
from watermarks.watermark import trim_response

TOKEN = joint(2, 0)
REFERENCES = ["none", TOKEN]
SUPPORT = 50


class TheoryGenerator(common.Generator):
    def run(self, row, name, temperature, replay=None):
        config = common.method(name)
        if config["family"] in ("dgmark", "zurich"):
            return super().run(row, name, temperature)
        chat = self.tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                                   add_generation_prompt=True, tokenize=False)
        prompt = self.tokenizer(chat, return_tensors="pt")["input_ids"].to(self.device)
        length = prompt.shape[1]
        seed = stable_seed(self.args.seed, row["pid"])
        torch.manual_seed(seed)
        self.passes = 0
        wm = self.watermark(config)
        common.sync(self.device)
        start = time.perf_counter()
        x, diag = generate(self.model, prompt, wm=wm, gen_length=self.args.gen_length,
                           block_length=self.args.block_length, temperature=temperature,
                           mask_id=self.mask, shuffle_seed=seed if config["shuffled"] else None,
                           support=SUPPORT, replay=replay)
        common.sync(self.device)
        elapsed = time.perf_counter() - start
        ids = trim_response(x[0, length:], sorted(self.stops)).tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        fraction = diag["order_changed"] / diag["n_steps"]
        return {**row, **config, **diag, "method": name, "temperature": temperature,
                "prompt_len": length, "completion": text, "response_ids": ids,
                "observed_tokens": len(self.tokenizer.encode(text, add_special_tokens=False)),
                "gpu_name": self.gpu_name, "gen_time": elapsed, "forward_passes": self.passes,
                "forward_passes_per_token": self.passes / len(ids) if ids else None,
                "frac_order_changed": fraction, "frac_steps_changed": fraction,
                **self.detectors.score(ids, length)}


def trace(engine, path, rows, args):
    # Atomic per-trajectory files allow interrupted replays to resume independently.
    folder = path / "traces"
    folder.mkdir(parents=True, exist_ok=True)
    for row in rows[args.shard::args.num_shards]:
        for name in REFERENCES:
            delta = common.method(name)["delta"]
            target = folder / f"{row['pid']}-{delta:g}.json.gz"
            if target.exists():
                continue
            records = []
            seed = stable_seed(args.seed, row["pid"])

            def record(cand, tokens, confidence, gain, noise, step):
                rng = torch.Generator(device=cand.device).manual_seed(seed + step)
                arms = {}
                for strength in (1, 2):
                    tau = strength / delta if delta else 0.5
                    base = confidence + tau * noise
                    ref = base.argmax()
                    real = (base + strength * gain).argmax()
                    shuffled = shuffled_selection(base, gain, 1, strength, rng)[0]
                    for label, choice in (("order", real), ("shuffled", shuffled)):
                        arms[f"{label}_{strength}"] = dict(
                            tau=tau, reference=int(cand[ref]), selected=int(cand[choice]),
                            replaced=int(choice != ref), confidence_regret=float(confidence[ref] - confidence[choice]),
                            energy_gain=float(gain[choice]), energy_vs_confidence=float(gain[choice] - gain[ref]))
                records.append(dict(step=step, candidates=cand.tolist(), proposals=tokens.tolist(),
                                    confidence=confidence.tolist(), gain=gain.tolist(), noise=noise.tolist(), arms=arms))

            result = engine.run(row, name, 0.5, record)
            temporary = target.with_suffix(".tmp")
            with gzip.open(temporary, "wt") as handle:
                json.dump(dict(pid=row["pid"], method=name, delta=delta, steps=records,
                               response_ids=result["response_ids"]), handle)
            os.replace(temporary, target)


def jobs(args, prompts):
    for temp in temperature.TEMPS:
        yield "pilot", temp, common.calibration_dir(args, temp), prompts["calibration"], ["none"]
        yield "pilot", temp, common.directory(args, "temperature", "pilot", temp), prompts["pilot"], temperature.methods(temp) + [TOKEN]
    for temp in (0.5, 0):
        tokens = [joint(d, 0) for d in (1, 2, 2.5, 3, 3.5, 4, 5, 6)]
        yield "dev", temp, common.directory(args, "quality", "dev", temp), prompts["dev"], quality.GRID + tokens
    yield "scheduler", 0.5, common.directory(args, "scheduler", "pilot", 0.5), prompts["pilot"], scheduler.ARMS + [TOKEN]


def replay_report(path, df, args):
    records = []
    expected = {(r.pid, r.method): r.response_ids for r in df.itertuples() if r.method in REFERENCES}
    for file in (path / "traces").glob("*.json.gz"):
        with gzip.open(file, "rt") as handle:
            data = json.load(handle)
        if expected.pop((data["pid"], data["method"])) != data["response_ids"] or len(data["steps"]) != args.steps:
            raise ValueError(f"Replay mismatch in {file}")
        for step in data["steps"]:
            for arm, metrics in step["arms"].items():
                records.append(dict(pid=data["pid"], delta=data["delta"], arm=arm,
                                    phase=step["step"] * 3 // args.steps,
                                    block_phase=(step["step"] % args.block_length) * 3 // args.block_length, **metrics))
    if expected:
        raise ValueError(f"Missing {len(expected)} replay trajectories")
    frame = pd.DataFrame(records)
    for scope in ("phase", "block_phase", "pid"):
        frame.groupby(["delta", "arm", scope])[["replaced", "confidence_regret", "energy_gain",
            "energy_vs_confidence"]].mean().to_csv(path / f"replay_{scope}.csv")


def main():
    parser = argparse.ArgumentParser()
    common.add_options(parser)
    parser.set_defaults(root=Path("runs/theoretical"))
    parser.add_argument("stage", choices=["all", "pilot", "dev", "scheduler", "score", "report"])
    args = parser.parse_args()
    if args.steps != args.gen_length or args.gen_length % args.block_length:
        parser.error("Use one commit per step and whole blocks")
    common.save_config(args.root / "theory.json", dict(support=SUPPORT, control_tau=0.5,
                       joint_tau="order/delta", confidence="log_p", greedy_belief_temperature=1))
    common.settings(args)
    prompts = common.splits(args)
    tasks = [job for job in jobs(args, prompts) if args.temperature is None or job[1] in args.temperature]
    if args.stage in ("all", "pilot", "dev", "scheduler"):
        engine = TheoryGenerator(args)
        for stage, temp, path, rows, methods in tasks:
            if args.stage in ("all", stage):
                common.generate_run(args, path, rows, methods, temp, engine)
                if stage == "scheduler":
                    trace(engine, path, rows, args)
        return
    paths = []
    summaries = []
    for stage, temp, path, rows, methods in tasks:
        if path == common.calibration_dir(args, temp):
            common.load_frame(path, rows, methods)
            continue
        if args.stage == "score":
            common.load_frame(path, rows, methods)
            paths.append(path)
            continue
        df = common.load_frame(path, rows, methods, args.ppl_model)
        null = common.load_frame(common.calibration_dir(args, temp), prompts["calibration"], ["none"])
        summary = common.summarize(df, null)
        summary = summary.merge(df.groupby("method")[["tau", "token_kl", "order_kl"]].mean(), on="method")
        summary.to_csv(path / "summary.csv", index=False)
        summaries.append(summary.assign(experiment=stage))
        comparisons = [(joint(2, 1), baseline) for baseline in (TOKEN, common.zurich(2), common.dgmark())]
        if stage == "scheduler":
            replay_report(path, df, args)
            comparisons.extend((joint(d, s), joint(d, s, True)) for d in (0, 2) for s in (1, 2))
        pd.DataFrame([common.paired_comparison(df, null, a, b) for a, b in comparisons]).to_csv(path / "paired.csv", index=False)
    if args.stage == "score":
        common.ppl(args, paths)
    else:
        pd.concat(summaries).to_csv(args.root / "summary.csv", index=False)


if __name__ == "__main__":
    main()
