"""Compare the exact stochastic order tilt with its small-tilt expansion."""

import gzip
import json

from paper_style import BLUE, ORANGE, ROOT, np, plt, save


def load_states(trace_dir):
    confidence, gain = [], []
    for path in sorted(trace_dir.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            for step in json.load(handle)["steps"]:
                confidence.append(step["confidence"])
                gain.append(step["gain"])
    if not confidence:
        raise ValueError(f"No scheduler traces found in {trace_dir}")

    shape = (len(confidence), max(map(len, confidence)))
    scores = np.full(shape, -np.inf)
    rewards = np.zeros(shape)
    for row, (log_confidence, gains) in enumerate(zip(confidence, gain)):
        scores[row, :len(log_confidence)] = log_confidence
        rewards[row, :len(gains)] = gains
    return scores, rewards


def main():
    trace_dir = ROOT / "runs/theoretical/scheduler/pilot/T0.5/traces"
    scores, rewards = load_states(trace_dir)
    weights = np.exp((scores - scores.max(axis=1, keepdims=True)) / 0.5)
    reference = weights / weights.sum(axis=1, keepdims=True)
    mean_reward = (reference * rewards).sum(axis=1, keepdims=True)
    centered = rewards - mean_reward
    mean_variance = np.sum(reference * centered**2, axis=1).mean()

    betas = np.linspace(0, 2, 41)
    gain, kl = [], []
    for beta in betas:
        tilted_weights = reference * np.exp(beta * centered)
        normalizer = tilted_weights.sum(axis=1)
        gain_by_state = (tilted_weights * centered).sum(axis=1) / normalizer
        gain.append(gain_by_state.mean())
        kl.append((beta * gain_by_state - np.log(normalizer)).mean())

    fig, (gain_ax, kl_ax) = plt.subplots(1, 2, figsize=(6.6, 2.4), layout="constrained")
    for ax, exact, approximation, label, title in [
        (gain_ax, gain, betas * mean_variance, "Mean green-energy gain", "(a) Order-channel gain"),
        (kl_ax, kl, 0.5 * betas**2 * mean_variance, "Mean order KL (nats)", "(b) Order-channel KL"),
    ]:
        ax.plot(betas, exact, color=BLUE, lw=1.4, label="Exact tilt")
        ax.plot(betas, approximation, color=ORANGE, lw=1.4, linestyle="--",
                label="Small-tilt approximation")
        ax.set(xlabel=r"Tilt strength $\beta$", ylabel=label, xlim=(0, 2), ylim=(0, 0.025))
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_title(title, fontsize=8)
        ax.grid(color=".93", lw=.6)
        ax.set_axisbelow(True)
    gain_ax.legend(frameon=False, loc="upper left")
    save(fig, "small_tilt_validation")


if __name__ == "__main__":
    main()
