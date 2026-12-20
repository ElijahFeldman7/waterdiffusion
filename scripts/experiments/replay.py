import torch

from scripts.experiments.decoding import shuffled_selection


class SchedulerReplay:
    def __init__(self, mask_id, steps, block_steps, seed):
        self.mask_id = mask_id
        self.steps = steps
        self.block_steps = block_steps
        self.seed = seed
        self.records = []

    def __call__(self, wm, x, cand, proposals, base, gain, logits, start, end, temp, k, step):
        reference = base.topk(k).indices
        rng = torch.Generator(device=x.device).manual_seed(self.seed + step)
        selections = {"confidence": reference}
        for strength in (1, 2):
            selections[f"order_{strength}"] = (base + strength * gain).topk(k).indices
            selections[f"shuffled_{strength}"] = shuffled_selection(base, gain, k, strength, rng)

        offset = wm.offset
        targets = torch.cat([cand, cand - offset]).unique()
        targets = targets[(targets >= start) & (targets < end) &
                          (targets + offset >= start) & (targets + offset < end)]
        positions = torch.cat([targets, targets + offset]).unique()
        ids, probs = wm._belief(positions, x, x == self.mask_id, logits, temp)
        left = torch.searchsorted(positions, targets + offset)
        right = torch.searchsorted(positions, targets)

        tokens, weights = ids.clone(), probs.clone()
        present = torch.isin(cand, positions)
        idx = torch.searchsorted(positions, cand[present])
        tokens[idx, 0] = proposals[present]
        weights[idx] = 0
        weights[idx, 0] = 1
        edge_energies = []
        for left_committed, right_committed in ((False, False), (False, True), (True, False), (True, True)):
            li, lp = (tokens, weights) if left_committed else (ids, probs)
            ri, rp = (tokens, weights) if right_committed else (ids, probs)
            colors = wm._G(li[left, :, None], ri[right, None, :])
            edge_energies.append((colors * lp[left, :, None] * rp[right, None, :]).sum((1, 2)))
        energies = torch.stack(edge_energies, dim=1)

        def energy(selected):
            chosen = cand[selected]
            status = 2 * torch.isin(positions[left], chosen).long() + torch.isin(positions[right], chosen).long()
            return float(energies.gather(1, status[:, None]).sum())

        initial_energy = energy(reference[:0])
        baseline_energy = energy(reference)
        cutoff = base.topk(k + 1).values[-2:] if k < len(base) else None
        log_gap = float(cutoff[0] - cutoff[1]) if cutoff is not None else None
        confidence_gap = float(cutoff[0].exp() - cutoff[1].exp()) if cutoff is not None else None
        arms = {}
        for name, selected in selections.items():
            committed_energy = energy(selected)
            arms[name] = {
                "selected": cand[selected].tolist(),
                "replaced": int((~torch.isin(selected, reference)).sum()),
                "confidence_regret": float(base[reference].sum() - base[selected].sum()),
                "energy_gain": committed_energy - initial_energy,
                "energy_vs_confidence": committed_energy - baseline_energy,
            }
        self.records.append({
            "step": step, "phase": ("early", "middle", "late")[min(2, step * 3 // self.steps)],
            "block_phase": ("early", "middle", "late")[min(2, (step % self.block_steps) * 3 // self.block_steps)],
            "state": x.tolist(), "candidates": cand.tolist(), "proposals": proposals.tolist(),
            "log_confidence": base.tolist(), "order_gain": gain.tolist(), "commit_slots": k,
            "cutoff_log_confidence_gap": log_gap, "cutoff_confidence_gap": confidence_gap, "arms": arms,
            "edge_targets": targets.tolist(), "edge_energies": energies.tolist(),
        })
