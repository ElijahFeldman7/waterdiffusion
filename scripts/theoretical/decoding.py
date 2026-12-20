"""Section 3 tilts on a normalized finite support, one commit per model call."""
import torch

from scripts.experiments.decoding import shuffled_selection
from watermarks.watermark import _gumbel


def gradient(edges, beliefs):
    # Each adjacent edge contributes to both endpoints, in opposite directions.
    reward = torch.zeros_like(beliefs)
    reward[1:] += (edges * beliefs[:-1, :, None]).sum(1)
    reward[:-1] += (edges * beliefs[1:, None, :]).sum(2)
    return reward


def distributions(wm, tokens, logits, mask_id, temperature, support=50):
    """Use the full vocabulary for support=None. Committed rows are point masses."""
    size = wm.vocab_size
    scores = logits[:, :size].float().clone()
    if 0 <= mask_id < size:
        scores[:, mask_id] = -torch.inf
    values, ids = scores.topk(min(support or size, size), dim=-1)
    fixed = tokens != mask_id
    ids[:, 0] = torch.where(fixed, tokens, ids[:, 0])
    values[fixed] = -torch.inf
    values[:, 0].masked_fill_(fixed, 0)
    log_p = (values / (temperature or 1.0)).log_softmax(-1)
    edges = wm._G(ids[:-1, :, None], ids[1:, None, :])
    reward = gradient(edges, log_p.exp())
    log_q = (log_p + wm.delta * reward).log_softmax(-1)
    tilted_reward = gradient(edges, log_q.exp())
    gain = tilted_reward - (log_q.exp() * tilted_reward).sum(-1, keepdim=True)
    return ids, log_p, log_q, gain


def kl(log_q, log_p):
    return (log_q.exp() * (log_q - log_p).masked_fill(log_q.isneginf(), 0)).sum()


@torch.no_grad()
def generate(model, prompt, *, wm, gen_length, block_length, temperature, mask_id,
             shuffle_seed=None, replay=None, support=50):
    device = prompt.device
    start = prompt.size(1)
    end = start + gen_length
    x = prompt.new_full((1, end), mask_id)
    x[:, :start] = prompt
    # The old grid specifies lambda. Recover tau so lambda = tau * delta.
    # Single-channel controls use the pilot scheduler temperature.
    tau = wm.order_strength / wm.delta if wm.delta and wm.order_strength else 0.5
    rng = torch.Generator(device=device).manual_seed(shuffle_seed) if shuffle_seed is not None else None
    diagnostics = torch.zeros(3, device=device, dtype=torch.float64)
    for left in range(start, end, block_length):
        right = left + block_length
        # Two extra rows give the boundary neighbor its own complete token tilt.
        lo, hi = max(start, left - 2), min(end, right + 2)
        candidates = torch.arange(left, right, device=device)
        for step in range(block_length):
            logits = model(x).logits[0, lo:hi]
            ids, log_p, log_q, gains = distributions(wm, x[0, lo:hi], logits, mask_id, temperature, support)
            rows = candidates - lo
            proposals = log_q[rows].double()
            if temperature:
                proposals += _gumbel(proposals.shape, device)
            indices = proposals.argmax(-1)
            tokens = ids[rows, indices]
            confidence = log_p[rows, indices].double()
            gain = gains[rows, indices].double()
            noise = _gumbel(confidence.shape, device)
            base = confidence + tau * noise
            reference = base.argmax()
            score = confidence + wm.order_strength * gain
            selected = (score + tau * noise).argmax()
            if rng is not None:
                selected = shuffled_selection(base, gain, 1, wm.order_strength, rng)[0]
            diagnostics[0] += (selected != reference)
            diagnostics[1] += kl(log_q[rows], log_p[rows])
            diagnostics[2] += kl((score / tau).log_softmax(0), (confidence / tau).log_softmax(0))
            if replay is not None:
                replay(candidates, tokens, confidence, gain, noise, left - start + step)
            x[0, candidates[selected]] = tokens[selected]
            candidates = candidates[torch.arange(len(candidates), device=device) != selected]
    changed, token_kl, order_kl = diagnostics.tolist()
    return x, dict(n_steps=gen_length, n_committed=gen_length, changed_steps=changed,
                   order_changed=changed, tau=tau, token_kl=token_kl, order_kl=order_kl)
