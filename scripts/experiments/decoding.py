"""One-token-per-step LLaDA decoding used by the follow-up experiments."""
import torch

from watermarks.watermark import _gumbel


def tilted_logits(wm, x, logits, temperature):
    # Zurich adds delta * alpha / (|C| + 1) to raw logits. Scale delta by T
    # before sampling so the coefficient in the temperature-scaled logits is fixed.
    wm.core.delta = wm.delta * (temperature if temperature > 0 else 1.0)
    return wm.token_logits(x, logits, temperature)


def shuffled_selection(base, gain, k, strength, generator):
    """Permute gains, conditioning on the scheduler's replacement count."""
    reference = base.topk(k).indices
    selected = (base + strength * gain).topk(k).indices
    inside = torch.zeros_like(base, dtype=torch.bool)
    inside[reference] = True
    replacements = int((~inside[selected]).sum())
    shuffled = base + strength * gain[torch.randperm(len(gain), device=base.device, generator=generator)]
    keep = reference[shuffled[reference].topk(k - replacements).indices]
    outside = (~inside).nonzero(as_tuple=True)[0]
    replace = outside[shuffled[outside].topk(replacements).indices]
    return torch.cat([keep, replace])


@torch.no_grad()
def generate(model, prompt, *, wm, steps, gen_length, block_length, temperature,
             remasking, mask_id, shuffle_seed=None, replay=None):
    if steps != gen_length or gen_length % block_length:
        raise ValueError("Follow-up decoding requires one commit per step and divisible blocks")
    device = prompt.device
    start = prompt.shape[1]
    end = start + gen_length
    x = torch.full((1, end), mask_id, dtype=torch.long, device=device)
    x[:, :start] = prompt
    belief_temp = temperature if temperature > 0 else 1.0
    use_token = wm is not None and wm.delta > 0
    use_order = wm is not None and wm.order_strength > 0
    rng = torch.Generator(device=device).manual_seed(shuffle_seed) if shuffle_seed is not None else None
    diag = dict(n_committed=0, n_steps=0, order_changed=0, changed_steps=0)

    for block_start in range(start, end, block_length):
        for step in range(block_length):
            mask = x[0] == mask_id
            cand = mask[block_start:block_start + block_length].nonzero(as_tuple=True)[0] + block_start
            if not len(cand):
                break
            logits = model(x).logits.float()
            if use_token:
                logits = tilted_logits(wm, x, logits, temperature)
            logits = logits[0]
            candidate_logits = logits[cand].double()
            noisy = candidate_logits
            if temperature > 0:
                noisy = noisy + temperature * _gumbel(noisy.shape, device)
            proposals = noisy.argmax(-1)
            if remasking == "low_confidence":
                base = candidate_logits.log_softmax(-1).gather(-1, proposals[:, None]).squeeze(-1)
            elif remasking == "random":
                base = torch.rand(len(cand), device=device, dtype=torch.float64).log()
            else:
                raise ValueError(f"Unknown remasking policy: {remasking}")

            reference = base.topk(1).indices
            selected = reference
            if use_order or replay is not None:
                gain = wm.order_gain(cand, proposals, x[0], mask, logits, start, end, belief_temp).double()
                if use_order:
                    selected = (base + wm.order_strength * gain).topk(1).indices
                    if rng is not None:
                        selected = shuffled_selection(base, gain, 1, wm.order_strength, rng)
                if replay is not None:
                    replay(wm, x[0], cand, proposals, base, gain, logits, start, end,
                           belief_temp, 1, block_start - start + step)
            changed = int(use_order and not torch.equal(selected, reference))
            diag["order_changed"] += changed
            diag["changed_steps"] += changed
            diag["n_committed"] += 1
            diag["n_steps"] += 1
            x[0, cand[selected]] = proposals[selected]
    return x, diag
