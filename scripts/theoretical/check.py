"""Dense reference and short end-to-end check on CPU or CUDA."""
import torch
from types import SimpleNamespace

from scripts.theoretical.decoding import distributions, generate
from watermarks.watermark import JointWatermark


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(12)
    wm = JointWatermark(7, delta=2, order_strength=1, device=device, mask_token_id=7)
    x = torch.tensor([7, 2, 7, 7], device=device)
    logits = torch.randn(4, 7, device=device)
    vocab = torch.arange(7, device=device)
    green = wm._G(vocab[:, None], vocab[None, :])
    for temp in (0.0, 0.5, 1.0):
        ids, lp, lq, gain = distributions(wm, x, logits, 7, temp, None)
        p = (logits / (temp or 1)).softmax(-1)
        p[1] = (vocab == 2).float()
        reward = torch.zeros_like(p)
        reward[1:] += p[:-1] @ green
        reward[:-1] += p[1:] @ green.T
        q = (p.log() + wm.delta * reward).softmax(-1)
        torch.testing.assert_close(torch.zeros_like(p).scatter_add_(1, ids, lp.exp()), p)
        torch.testing.assert_close(torch.zeros_like(q).scatter_add_(1, ids, lq.exp()), q)

        def energy(b):
            return ((b[:-1] @ green) * b[1:]).sum()

        for i in (0, 2, 3):
            for j in range(7):
                b = q.clone()
                b[i] = (vocab == ids[i, j]).float()
                torch.testing.assert_close(gain[i, j], energy(b) - energy(q), atol=1e-6, rtol=1e-5)

    def model(seq):
        return SimpleNamespace(logits=torch.randn(1, seq.size(1), 9, device=device))

    for seed in (None, 123):
        result, stats = generate(model, x[None, 1:2], wm=wm, gen_length=8, block_length=4,
                                 temperature=0.5, mask_id=7, shuffle_seed=seed, support=3)
        assert result.max() < 7 and result[0, 0] == 2 and stats["tau"] == 0.5
    print("Dense tilt, gain and decoding checks passed on", device)


if __name__ == "__main__":
    main()
