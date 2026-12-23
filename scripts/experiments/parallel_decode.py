"""Deterministic JOLT with native Dream or blockwise LLaDA commit budgets."""
import torch

from scripts.experiments.decoding import tilted_logits
from watermarks.watermark import _gumbel


def choose(wm, x, logits, candidates, proposals, confidence, count, start, end,
           mask_id, temperature, policy):
    """Select commitments using the original log-confidence and order reward."""
    reference = confidence.topk(count).indices
    if wm is None or wm.order_strength == 0:
        return reference, 0
    mask = x == mask_id
    gain = wm.order_gain(candidates, proposals, x, mask, logits, start, end, temperature or 1.0)
    scores = confidence + wm.order_strength * gain
    if policy == "topk" or count == 1:
        chosen = scores.topk(count).indices
    else:
        # After a provisional commit, only the immediate neighbors have a
        # different factorized energy gain. Keep proposals and logits fixed.
        state = x.clone()
        chosen_list = []
        for _ in range(count):
            index = scores.argmax()
            chosen_list.append(index)
            position = candidates[index]
            state[position] = proposals[index]
            scores[index] = -torch.inf
            neighbors = ((candidates - position).abs() == 1) & (state[candidates] == mask_id)
            if neighbors.any():
                updated = wm.order_gain(candidates[neighbors], proposals[neighbors], state,
                                        state == mask_id, logits, start, end, temperature or 1.0)
                scores[neighbors] = confidence[neighbors] + wm.order_strength * updated
        chosen = torch.stack(chosen_list)
    return chosen, int((~torch.isin(chosen, reference)).sum())


@torch.no_grad()
def generate(model, prompt, *, wm, gen_length, steps, block_length, temperature,
             mask_id, dream=False, policy="topk", remasking="low_confidence", vocab_size=None,
             min_tokens=0, stop_ids=(), parity=False, block_dream=False):
    start = prompt.size(1)
    end = start + gen_length
    x = prompt.new_full((1, end), mask_id)
    x[:, :start] = prompt
    changed = changed_steps = calls = committed = 0
    if dream and not block_dream:
        # Native Dream maskgit_plus uses this linear time grid and counts the
        # current masks when deriving each step's transfer budget.
        times = torch.linspace(1, 1e-3, steps + 1, device=x.device)
        blocks = [(start, end, steps)]
    else:
        nblocks = gen_length // block_length
        blocks = [(start + i * block_length, start + (i + 1) * block_length,
                   steps // nblocks + int(i < steps % nblocks)) for i in range(nblocks)]
    for left, right, budget in blocks:
        for step in range(budget):
            candidates = (x[0, left:right] == mask_id).nonzero(as_tuple=True)[0] + left
            if not len(candidates):
                break
            if dream:
                raw = model(x, "full", None).logits.float()
                logits = torch.cat((raw[:, :1], raw[:, :-1]), dim=1)
            if dream and not block_dream:
                count = int(len(candidates) * (1 - times[step + 1] / times[step])) if step < budget - 1 else len(candidates)
            else:
                if not dream:
                    logits = model(x).logits.float()
                count = (right - left) // budget + int(step < (right - left) % budget)
            calls += 1
            if vocab_size is not None:
                logits[..., vocab_size:] = -torch.inf
            logits[..., mask_id] = -torch.inf
            if min_tokens:
                logits[:, start:start + min_tokens, list(stop_ids)] = -torch.inf
            if wm is not None and wm.delta > 0:
                logits = tilted_logits(wm, x, logits, temperature)
            if count == 0:
                continue
            candidate_logits = logits[0, candidates].double()
            noisy = candidate_logits + temperature * _gumbel(candidate_logits.shape, x.device) if temperature else candidate_logits
            proposals = noisy.argmax(-1)
            # Match the original LLaDA confidence convention. Dream's native
            # confidence is the sampled-token probability at sampling temperature.
            scale = (temperature or 1.0) if dream else 1.0
            confidence = (candidate_logits / scale).log_softmax(-1).gather(-1, proposals[:, None]).squeeze(-1)
            if remasking == "random":
                confidence = torch.rand_like(confidence).log()
            if parity:
                # Parallel dgMARK base: prefer compliant proposals, then confidence.
                matches = proposals % 2 == (candidates + 1) % 2
                confidence = confidence.exp() + 2 * matches.float()
            selected, replacements = choose(wm, x[0], logits[0], candidates, proposals, confidence,
                                             count, start, end, mask_id, temperature, policy)
            x[0, candidates[selected]] = proposals[selected]
            changed += replacements
            changed_steps += int(replacements > 0)
            committed += count
    if committed != gen_length or (x[0, start:] == mask_id).any():
        raise RuntimeError(f"Incomplete generation: {committed}/{gen_length}")
    return x, dict(order_changed=changed, changed_steps=changed_steps, n_committed=committed, n_steps=calls)
