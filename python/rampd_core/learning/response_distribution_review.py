"""Partial-label diagnostics for complete *statistical* first-hit distributions.
No imputation, no claim of calibrated safety support. Bin zero is no hit.
"""
import numpy as np


def distribution_review(mass, allowed):
    p=np.asarray(mass,dtype=np.float64); a=np.asarray(allowed)
    if p.ndim!=2 or not len(p) or p.shape[1]<2 or a.shape!=p.shape or a.dtype!=np.bool_ or not a.any(axis=1).all():raise ValueError('distribution roster')
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=2e-6,rtol=0):raise ValueError('distribution mass')
    p=p/p.sum(1,keepdims=True); info=~a.all(1); mass_on=(p*a).sum(1)
    if (mass_on[info]<=0).any(): nll=None; zero=int((mass_on[info]<=0).sum())
    else: nll=float(-np.log(mass_on[info]).mean()) if info.any() else None;zero=0
    # Marginal Brier identification interval for EVERY row, not just complete outcomes.
    def bounds(prob,yes,no):
        lo=np.where(yes,(1-prob)**2,np.inf);hi=np.where(yes,(1-prob)**2,-np.inf)
        lo=np.minimum(lo,np.where(no,prob**2,np.inf));hi=np.maximum(hi,np.where(no,prob**2,-np.inf))
        return dict(lower=float(lo.mean()),upper=float(hi.mean()),known=int((yes!=no).sum()),ambiguous=int((yes&no).sum()))
    h=p.shape[1]-1; time=[]
    for t in sorted({1,min(5,h),min(10,h),min(20,h),h}):
        yes=a[:,1:t+1].any(1);no=a[:,0]|a[:,t+1:].any(1);pred=p[:,1:t+1].sum(1)
        b=bounds(pred,yes,no);b.update(step=t,positive_lower=float((yes&~no).mean()),positive_upper=float(yes.mean()),mean_prediction=float(pred.mean()));time.append(b)
    pred=p[:,1:].sum(1);yes=a[:,1:].any(1);no=a[:,0];cal=[]
    # Fixed bins, observed frequency bounds, no assumption on missingness.
    for j in range(10):
        m=(pred>=j/10)&((pred<(j+1)/10) if j<9 else (pred<=1+1e-12))
        if m.any():cal.append(dict(bin=j,n=int(m.sum()),mean_prediction=float(pred[m].mean()),frequency_lower=float((yes[m]&~no[m]).mean()),frequency_upper=float(yes[m].mean())))
    return dict(n=len(p),informative=int(info.sum()),exact_first_bin=int((a.sum(1)==1).sum()),ambiguous_first_bin=int((a.sum(1)>1).sum()),uninformative=int((~info).sum()),support_nll=nll,zero_allowed_mass=zero,horizon_brier_bounds=bounds(pred,yes,no),time_brier_bounds=time,calibration_frequency_bounds=cal,scope='PARTIAL_LABEL_IDENTIFICATION_NOT_SAFETY_OR_MISSINGNESS_CORRECTION')


def paired_brier_delta_bounds(candidate, baseline, allowed):
    """Sharp marginal paired Brier delta bounds for the SAME unknown labels.
    Difference of independent model bounds is unnecessarily loose. Negative is
    improvement. No missing-at-random assumption or claim of calibration.
    """
    p=np.asarray(candidate,dtype=np.float64);q=np.asarray(baseline,dtype=np.float64);a=np.asarray(allowed)
    distribution_review(p,a);distribution_review(q,a)
    if p.shape!=q.shape:raise ValueError('paired roster')
    H=p.shape[1]-1;result=[]
    for j in sorted({1,min(5,H),min(10,H),min(20,H),H}):
        x=p[:,1:j+1].sum(1);y=q[:,1:j+1].sum(1)
        d0=x*x-y*y;d1=(1-x)**2-(1-y)**2
        yes=a[:,1:j+1].any(1);no=a[:,0]|a[:,j+1:].any(1)
        lo=np.minimum(np.where(yes,d1,np.inf),np.where(no,d0,np.inf))
        hi=np.maximum(np.where(yes,d1,-np.inf),np.where(no,d0,-np.inf))
        known=yes!=no
        result.append(dict(step=j,lower=float(lo.mean()),upper=float(hi.mean()),known=int(known.sum()),known_delta=float(lo[known].mean()) if known.any() else None))
    return dict(scope='PAIRED_PARTIAL_LABEL_SENSITIVITY',time=result)
