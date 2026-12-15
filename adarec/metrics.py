import numpy as np


def rolling(x, w):
    if len(x) < w:
        return np.array([x.mean()])
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[w:] - c[:-w]) / w


def summarize(log, shifts=(), burn_in=2000):
    r, p, pb = log["reward"], log["p"], log["p_best"]
    n_sessions = max(int(log["done"].sum()), 1)
    out = {
        "ctr": r.mean(),
        # expected CTR is the click prob of what we showed, so it has much less
        # noise than the realised clicks
        "exp_ctr": p.mean(),
        "exp_ctr_after_burnin": p[burn_in:].mean(),
        "regret": (pb - p).mean(),
        "clicks_per_session": r.sum() / n_sessions,
        "session_len": len(r) / n_sessions,
        "coverage": len(np.unique(log["item"])) / log["n_items_seen"],
        "seconds": log["seconds"],
        "n_alarms": len(log["alarms"]),
    }
    if shifts:
        rec = [recovery_steps(p, pb, s) for s in shifts]
        out["recovery"] = float(np.mean(rec))
        out["drop"] = float(np.mean([shift_drop(p, pb, s) for s in shifts]))
    return out


def _ratio(p, pb):
    return p / np.maximum(pb, 1e-9)


def recovery_steps(p, pb, shift, pre=2000, w=500, level=0.95, cap=6000):
    """Steps after `shift` until the rolling share of the myopic oracle's click
    prob gets back to `level` x its pre-shift value. Capped at `cap`."""
    q = _ratio(p, pb)
    base = q[max(0, shift - pre):shift].mean()
    after = q[shift:shift + cap + w]
    roll = rolling(after, w)
    hit = np.flatnonzero(roll >= level * base)
    return float(hit[0] + w) if len(hit) else float(cap)


def shift_drop(p, pb, shift, pre=2000, post=1000):
    """How much the share of oracle click prob falls in the first `post` steps."""
    q = _ratio(p, pb)
    return float(q[max(0, shift - pre):shift].mean() - q[shift:shift + post].mean())
