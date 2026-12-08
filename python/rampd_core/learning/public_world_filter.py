"""Scoped finite proposal filtering. Probabilities never edit verifier support.
A declared sensor model is required; no hidden profile/command enters observation.
Fixed-prefix paths only: changing candidate requires regeneration from posterior
state, not switching to a different precomputed path at the same clock.
"""
import numpy as np


class PublicWorldFilter:
    def __init__(self, ids, prior):
        self.ids = tuple(ids)
        p = np.asarray(prior, dtype=float)
        if (not self.ids or len(set(self.ids)) != len(self.ids) or p.shape != (len(self.ids),)
                or not np.isfinite(p).all() or np.any(p <= 0)):
            raise ValueError('positive finite prior / unique support ids required')
        p = p / p.sum()
        if not np.isfinite(p).all() or np.any(p <= 0):
            raise ValueError('prior normalization')
        self._log = np.log(p)
        self.tick = -1
        self.last_log_predictive_density = None

    @property
    def weights(self):
        return np.exp(self._log).copy()

    def update(self, tick, log_likelihood):
        """One causal observation per tick; missing channel has log L=0.
        All impossible -> explicit model mismatch; don't silently reset or prune.
        """
        ll = np.asarray(log_likelihood, dtype=float)
        if type(tick) is not int or tick != self.tick+1 or ll.shape != self._log.shape or np.isnan(ll).any() or np.isposinf(ll).any():
            raise ValueError('observation clock/likelihood')
        z = self._log + ll
        peak = z.max()
        if not np.isfinite(peak):
            raise ValueError('OBSERVATION_OUTSIDE_PROPOSAL_MODEL')
        norm = peak + np.log(np.exp(z-peak).sum())
        self._log = z-norm
        self.tick = tick
        self.last_log_predictive_density = float(norm)
        return float(norm)

    def receipt(self):
        return dict(proposal_ids=list(self.ids), weights=self.weights.tolist(), tick=self.tick,
                    hard_support_unchanged=True, unrepresented_probability_mass=None,
                    scope='CONDITIONAL_ON_REPRESENTED_PROPOSALS_ONLY',
                    last_log_predictive_density=self.last_log_predictive_density,
                    formal_sc=False, online_allowed=False)


def emission_loglik(pred_pos, pred_receipt, obs_pos, pos_mask, obs_receipt, receipt_valid, *, sigma, receipt_error):
    """Gaussian position measurement and categorical declared release token.
    None with receipt_valid=True is observed silence; False is missing channel.
    Parameters are observation-model assumptions, not inferred human awareness.
    """
    p = np.asarray(pred_pos, dtype=float); y = np.asarray(obs_pos, dtype=float)
    m = np.asarray(pos_mask); n = len(p)
    if (p.ndim != 2 or y.shape != p.shape[1:] or m.shape != y.shape or m.dtype != bool
        or len(pred_receipt) != n or not np.isfinite(p).all() or not np.isfinite(y[m]).all()
        or not np.isfinite(sigma) or sigma <= 0 or not 0 < receipt_error < 1
        or type(receipt_valid) is not bool):
        raise ValueError('emission contract')
    ll = -.5 * np.square((p[:, m]-y[m])/sigma).sum(1) - int(m.sum())*np.log(sigma*np.sqrt(2*np.pi))
    vocab = (None, 'A', 'B')
    if any(v not in vocab for v in pred_receipt) or (receipt_valid and obs_receipt not in vocab):
        raise ValueError('receipt vocabulary')
    if receipt_valid:
        ll += np.log([1-receipt_error if v==obs_receipt else receipt_error/2 for v in pred_receipt])
    return ll


def position_mismatch(pred_pos, obs_pos, pos_mask, *, sigma, threshold=4.):
    """Diagnostic only: every represented path misses at least one observed
    position by > threshold*sigma. Not a verified outer observation support,
    and no estimate of unknown probability mass. Missing measurements ignored.
    """
    p=np.asarray(pred_pos,float); y=np.asarray(obs_pos,float); m=np.asarray(pos_mask)
    if p.ndim!=2 or not len(p) or y.shape!=p.shape[1:] or m.shape!=y.shape or m.dtype!=bool or not np.isfinite(p).all() or not np.isfinite(y[m]).all() or not np.isfinite(sigma) or sigma<=0 or not np.isfinite(threshold) or threshold<=0:raise ValueError('mismatch measurement contract')
    if not m.any():return dict(assessed=False,flag=False,min_max_standardized_residual=None)
    d=float(np.abs((p[:,m]-y[m])/sigma).max(1).min())
    return dict(assessed=True,flag=d>threshold,min_max_standardized_residual=d)
