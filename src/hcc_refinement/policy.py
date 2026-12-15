"""Component-level confidence gate and bidirectional correction policy."""
import math

def sigmoid_logit(p: float) -> float:
    q = min(1. - 1e-5, max(1e-5, float(p)))
    return math.log(q / (1. - q))

def component_decision(mean_prob: float, tau: float, score: float, band: float, gamma: float, identity: bool = False) -> tuple[bool, bool, bool]:
    """Return stage 1 keep, band eligibility, and stage 2 keep."""
    baseline = mean_prob >= tau
    eligible = abs(mean_prob - tau) <= band + 1e-10
    flip = not identity and eligible and (score >= 0) != baseline and abs(score) >= gamma
    return baseline, eligible, (not baseline if flip else baseline)
