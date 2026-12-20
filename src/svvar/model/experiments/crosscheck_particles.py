"""Cross-check against N. Chopin's `particles` package in the reduced case
lam = 0, rho = 0, sigma_zeta ~ 0, alpha = 0  =>  basic SV model (particles.state_space_models.StochVol)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import particles
from particles import state_space_models as ssm
from svjl import SVParams, simulate, loglik

p = SVParams(lam=0.0, sigma_J=1.0, theta=0.08, phi=0.975, sigma_eta=0.2, rho=0.0,
             alpha=0.0, beta=0.5, sigma_zeta=1e-10)
y = simulate(p, 1000, rng=3)["y"]
R, N = 30, 2000
ours = np.array([loglik(p, y, N=N, rng=r) for r in range(R)])
model = ssm.StochVol(mu=p.theta, rho=p.phi, sigma=p.sigma_eta)
theirs = []
for r in range(R):
    pf = particles.SMC(fk=ssm.Bootstrap(ssm=model, data=y), N=N, resampling="systematic", ESSrmin=0.5)
    pf.run(); theirs.append(pf.summaries.logLts[-1])
theirs = np.array(theirs)
print(f"svjl      : mean {ours.mean():.3f}  sd {ours.std(ddof=1):.3f}")
print(f"particles : mean {theirs.mean():.3f}  sd {theirs.std(ddof=1):.3f}")
se = np.sqrt(ours.var(ddof=1)/R + theirs.var(ddof=1)/R)
print(f"difference: {ours.mean()-theirs.mean():.3f}  (2 x s.e. = {2*se:.3f})")
