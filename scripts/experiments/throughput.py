"""Short GPU probe for full decoding times and batched forward throughput."""
import argparse
import json
import time

import numpy as np
import torch

from scripts.benchmark import load_prompts
from scripts.experiments.common import Generator, add_options, dgmark, joint, sync, zurich, write_json


@torch.no_grad()
def probe_batches(engine, prompt, gen_length, batches, repeats):
    chat = engine.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                 add_generation_prompt=True, tokenize=False)
    ids = engine.tokenizer(chat, return_tensors="pt")["input_ids"].to(engine.device)
    state = torch.full((1, ids.shape[1] + gen_length), engine.mask, dtype=torch.long, device=engine.device)
    state[:, :ids.shape[1]] = ids
    for batch in batches:
        inputs = state.repeat(batch, 1)
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(2):
                engine.model(inputs)
            sync(engine.device)
            start = time.perf_counter()
            for _ in range(repeats):
                engine.model(inputs)
            sync(engine.device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            yield {"batch": batch, "status": "out_of_memory"}
            break
        seconds = (time.perf_counter() - start) / repeats
        yield {"batch": batch, "status": "ok", "sequence_tokens": inputs.shape[1],
               "seconds_per_forward": seconds, "sequences_per_second": batch / seconds,
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run the throughput probe on a Slurm GPU allocation")
    args.root.mkdir(parents=True, exist_ok=True)
    prompts = sorted(load_prompts(10**9), key=lambda p: len(p["prompt"]))
    positions = np.linspace(0.5, 0.9, args.samples)
    selected = [prompts[int(q * (len(prompts) - 1))] for q in positions]
    methods = args.methods or ["none", zurich(2), zurich(2, random=True), joint(0, 1), joint(2, 1),
                               dgmark(), dgmark(3), dgmark(5)]
    gpu = torch.cuda.get_device_properties(0)
    write_json(args.root / "gpu.json", {"name": gpu.name, "memory_gib": gpu.total_memory / 2**30,
                                       "torch": torch.__version__, "cuda": torch.version.cuda})
    engine = Generator(args)
    with (args.root / "forward_batches.jsonl").open("w") as f:
        for record in probe_batches(engine, selected[-1]["prompt"], args.gen_length, args.batches, args.repeats):
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(record, flush=True)
    with (args.root / "decode_timing.jsonl").open("w") as f:
        for temperature in args.temperature or [0.5]:
            for row in selected:
                for name in methods:
                    torch.cuda.reset_peak_memory_stats()
                    result = engine.run(row, name, temperature)
                    record = {k: result[k] for k in ("pid", "method", "temperature", "prompt_len", "n_tokens",
                                                      "gen_time", "forward_passes", "forward_passes_per_token")}
                    record["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                    print(record, flush=True)


if __name__ == "__main__":
    main()
