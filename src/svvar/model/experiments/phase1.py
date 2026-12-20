"""
Phase 1 (person A): simulator + bootstrap filter. Validation experiments.

    python experiments/phase1.py            # all experiments, figures in figures/, numbers in results/

E1  simulated data at the paper's parameters (Section 4)
E2  filtered vs true volatility / mean / jumps, variability over 10 independent filter runs
E3  variance of log L_hat as a function of N (at the true theta and at a theta far from it)
    + time per run + check of unbiasedness of L_hat + effect of the resampling scheme
E4  correctness checks: (a) exact Kalman likelihood in a degenerate linear-Gaussian case,
                        (b) PIT of the one-step predictive distribution (uniform under true model)
E5  log-likelihood profiles around the true value of each parameter (identifiability preview for B/C)
"""
import os, sys, time, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from svjl import SVParams, PAPER_PARAMS, PARAM_NAMES, simulate, bootstrap_filter, loglik

# Langue des figures (même convention que les scripts de B) : FIG_LANG=en produit des copies *_en.png en anglais.
FIG_EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if FIG_EN else ""


def tr(fr, en):
    return en if FIG_EN else fr

FIG = os.path.join(ROOT, "figures"); RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

# palette (validated categorical slots, light mode) + text inks
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.2, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})

T = 1000
DATA_SEED = 20261115
FAR_PARAMS = SVParams(lam=0.03, sigma_J=1.0, theta=0.5, phi=0.9, sigma_eta=0.4,
                      rho=0.0, alpha=0.0, beta=0.8, sigma_zeta=0.05)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name.replace(".png", SUFFIX + ".png")), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- E1
def e1_data(d):
    t = np.arange(1, T + 1)
    fig, ax = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True)
    ax[0].plot(t, d["y"], color=INK2, lw=0.7)
    jt = np.where(d["J"])[0]
    ax[0].scatter(jt + 1, d["y"][jt], s=22, color=ORANGE, zorder=3, label=tr(f"saut ($J_t=1$, {len(jt)} sauts)", f"jump ($J_t=1$, {len(jt)} jumps)"))
    ax[0].set_title(tr("Rendements simulés $y_t$", "Simulated returns $y_t$")); ax[0].legend(loc="lower left")
    ax[1].plot(t, np.exp(d["h"] / 2), color=BLUE)
    ax[1].set_title(tr(r"Volatilité latente $\exp(h_t/2)$", r"Latent volatility $\exp(h_t/2)$"))
    ax[2].plot(t, d["mu"], color=AQUA)
    ax[2].set_title(tr(r"Moyenne conditionnelle latente $\mu_t$", r"Latent conditional mean $\mu_t$")); ax[2].set_xlabel("t")
    fig.suptitle(tr("Données simulées, paramètres de l'article (Section 4), T = 1000", "Simulated data, paper parameters (Section 4), T = 1000"), x=0.01, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "E1_simulated_data.png")


# ---------------------------------------------------------------- E2
def _run_filter(args):
    y, params, N, seed = args
    o = bootstrap_filter(y, params, N=N, rng=seed, quantiles=(0.05, 0.95))
    return {k: o[k] for k in ("loglik", "h_mean", "h_q", "mu_mean", "mu_q", "vol_mean", "jump_prob", "ess")}


def e2_tracking(d, pool):
    y = d["y"]; t = np.arange(1, T + 1)
    N = 1000; R = 10
    runs = pool.map(_run_filter, [(y, PAPER_PARAMS, N, 100 + r) for r in range(R)])
    o = runs[0]
    fig, ax = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
    # volatility h_t
    ax[0].fill_between(t, o["h_q"][:, 0], o["h_q"][:, 1], color=BLUE, alpha=0.18, lw=0,
                       label=tr(r"IC 90% filtrant (run 1)", r"90% filtering CI (run 1)"))
    for r in runs[1:]:
        ax[0].plot(t, r["h_mean"], color=BLUE, lw=0.5, alpha=0.35)
    ax[0].plot(t, o["h_mean"], color=BLUE, lw=1.2, label=tr(r"$E[h_t|y_{1:t}]$ (10 runs indépendants)", r"$E[h_t|y_{1:t}]$ (10 independent runs)"))
    ax[0].plot(t, d["h"], color=INK, lw=0.9, label=tr(r"vrai $h_t$", r"true $h_t$"))
    ax[0].set_title(tr(r"Log-volatilité : vraie vs filtrée (N = 1000)", r"Log-volatility: true vs filtered (N = 1000)")); ax[0].legend(loc="upper right", ncol=3)
    # mean mu_t
    ax[1].fill_between(t, o["mu_q"][:, 0], o["mu_q"][:, 1], color=AQUA, alpha=0.2, lw=0)
    ax[1].plot(t, o["mu_mean"], color=AQUA, lw=1.2, label=r"$E[\mu_t|y_{1:t}]$")
    ax[1].plot(t, d["mu"], color=INK, lw=0.9, label=tr(r"vrai $\mu_t$", r"true $\mu_t$"))
    ax[1].set_title(tr(r"Moyenne conditionnelle : vraie vs filtrée", r"Conditional mean: true vs filtered")); ax[1].legend(loc="upper right", ncol=2)
    # jumps
    jp = np.mean([r["jump_prob"] for r in runs], axis=0)
    ax[2].vlines(t, 0, jp, color=VIOLET, lw=0.8, label=tr(r"$P(J_t=1|y_{1:t})$ (moyenne des runs)", r"$P(J_t=1|y_{1:t})$ (mean over runs)"))
    jt = np.where(d["J"])[0] + 1
    ax[2].scatter(jt, np.full(len(jt), 1.05), marker="v", s=28, color=ORANGE, label=tr("vrais sauts", "true jumps"))
    ax[2].set_ylim(0, 1.12); ax[2].set_title(tr("Détection des sauts", "Jump detection")); ax[2].legend(loc="center right", ncol=1)
    ax[2].set_xlabel("t")
    fig.tight_layout(); save(fig, "E2_filter_tracking.png")

    # quantitative summary, as a function of N, 10 runs each
    summ = {}
    for N in (100, 500, 1000, 5000):
        rr = pool.map(_run_filter, [(y, PAPER_PARAMS, N, 1000 + r) for r in range(R)])
        rmse_h = [np.sqrt(np.mean((r["h_mean"] - d["h"]) ** 2)) for r in rr]
        cover = [np.mean((d["h"] >= r["h_q"][:, 0]) & (d["h"] <= r["h_q"][:, 1])) for r in rr]
        rmse_mu = [np.sqrt(np.mean((r["mu_mean"] - d["mu"]) ** 2)) for r in rr]
        corr_v = [np.corrcoef(r["vol_mean"], np.exp(d["h"] / 2))[0, 1] for r in rr]
        ess = [np.mean(r["ess"]) / N for r in rr]
        summ[N] = dict(rmse_h=(np.mean(rmse_h), np.std(rmse_h)), coverage90_h=(np.mean(cover), np.std(cover)),
                       rmse_mu=(np.mean(rmse_mu), np.std(rmse_mu)), corr_vol=(np.mean(corr_v), np.std(corr_v)),
                       mean_ess_frac=(np.mean(ess), np.std(ess)))
    # reference: RMSE of the trivial predictor h_t = theta (stationary mean)
    summ["baseline_rmse_h_const"] = float(np.sqrt(np.mean((d["h"] - PAPER_PARAMS.theta) ** 2)))
    summ["baseline_rmse_mu_const"] = float(np.sqrt(np.mean((d["mu"] - PAPER_PARAMS.alpha) ** 2)))
    # jump detection
    jp_true = jp[d["J"]]; jp_false = jp[~d["J"]]
    summ["jump_prob_on_true_jumps"] = jp_true.round(2).tolist()
    summ["jump_prob_max_elsewhere"] = float(jp_false.max())
    summ["n_false_jumps_p>0.5"] = int((jp_false > 0.5).sum())
    return summ


# ---------------------------------------------------------------- E3
def _ll(args):
    y, params, N, seed, kw = args
    t0 = time.perf_counter()
    l = loglik(params, y, N=N, rng=seed, **kw)
    return l, time.perf_counter() - t0


def e3_variance(d, pool):
    y = d["y"]
    Ns = [50, 100, 200, 500, 1000, 2000, 5000]
    R = 100
    res = {}
    for name, th in (("true", PAPER_PARAMS), ("far", FAR_PARAMS)):
        res[name] = {}
        for N in Ns:
            out = pool.map(_ll, [(y, th, N, 10_000 * N + r, {}) for r in range(R)])
            ll = np.array([o[0] for o in out]); tt = np.array([o[1] for o in out])
            res[name][N] = dict(ll=ll, time=tt.mean())
    # resampling schemes at N = 1000, true theta
    schemes = {"systematic, ESS<N/2": dict(resampling="systematic", ess_min=0.5),
               tr("systematic, toujours", "systematic, every step"): dict(resampling="systematic", ess_min=1.0),
               "multinomial, ESS<N/2": dict(resampling="multinomial", ess_min=0.5),
               tr("multinomial, toujours (article)", "multinomial, every step (paper)"): dict(resampling="multinomial", ess_min=1.0)}
    res_s = {}
    for k, kw in schemes.items():
        out = pool.map(_ll, [(y, PAPER_PARAMS, 1000, 777 + r, kw) for r in range(R)])
        res_s[k] = np.array([o[0] for o in out])

    # ---- figure
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for name, col, lab in (("true", BLUE, tr(r"$\theta$ = vraie valeur", r"$\theta$ = true value")), ("far", ORANGE, tr(r"$\theta$ éloigné", r"$\theta$ far away"))):
        v = np.array([res[name][N]["ll"].var(ddof=1) for N in Ns])
        # bootstrap CI on the variance
        rng = np.random.default_rng(0)
        ci = np.array([np.percentile([rng.choice(res[name][N]["ll"], R).var(ddof=1) for _ in range(500)],
                                     [5, 95]) for N in Ns])
        ax[0].fill_between(Ns, ci[:, 0], ci[:, 1], color=col, alpha=0.18, lw=0)
        ax[0].plot(Ns, v, "o-", color=col, ms=4, label=lab)
    ref = res["true"][1000]["ll"].var(ddof=1) * 1000 / np.array(Ns)
    ax[0].plot(Ns, ref, ":", color=INK2, label=tr(r"pente $1/N$", r"slope $1/N$"))
    ax[0].axhline(1.0, color=INK2, lw=0.8, ls="--"); ax[0].text(55, 1.15, "Var = 1", color=INK2, fontsize=8.5)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(tr("N (particules)", "N (particles)"))
    ax[0].set_title(tr(r"Var$[\log \hat L(\theta)]$ vs N (100 runs, IC 90%)", r"Var$[\log \hat L(\theta)]$ vs N (100 runs, 90% CI)")); ax[0].legend(loc="upper right")

    for N, col in ((100, ORANGE), (1000, BLUE), (5000, AQUA)):
        ll = res["true"][N]["ll"]
        ax[1].hist(ll - np.median(res["true"][5000]["ll"]), bins=25, color=col, alpha=0.55, label=f"N = {N}")
    ax[1].set_title(tr(r"Distribution de $\log \hat L$ (vraie $\theta$)", r"Distribution of $\log \hat L$ (true $\theta$)"))
    ax[1].set_xlabel(tr(r"$\log \hat L$ − médiane(N=5000)", r"$\log \hat L$ − median(N=5000)")); ax[1].legend(loc="upper left")

    tms = [res["true"][N]["time"] for N in Ns]
    ax[2].plot(Ns, tms, "o-", color=VIOLET, ms=4)
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel(tr("N (particules)", "N (particles)"))
    ax[2].set_ylabel(tr("secondes", "seconds")); ax[2].set_title(tr("Temps d'un passage du filtre (T = 1000)", "Time per filter pass (T = 1000)"))
    fig.tight_layout(); save(fig, "E3_loglik_variance.png")

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    keys = list(res_s)
    sds = [res_s[k].std(ddof=1) for k in keys]
    ax.barh(range(len(keys)), sds, color=BLUE, height=0.55)
    for i, s in enumerate(sds):
        ax.text(s + 0.01, i, f"{s:.2f}", va="center", color=INK, fontsize=8.5)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys); ax.invert_yaxis()
    ax.set_xlabel(tr(r"écart-type de $\log \hat L$", r"std. dev. of $\log \hat L$")); ax.grid(axis="y", visible=False)
    ax.set_title(tr("Schéma de rééchantillonnage (N = 1000, vraie θ, 100 runs)", "Resampling scheme (N = 1000, true θ, 100 runs)"))
    fig.tight_layout(); save(fig, "E3b_resampling_schemes.png")

    # ---- numbers
    summ = {"var_loglik": {}, "time_s": {}, "log_mean_Lhat": {}}
    for name in res:
        summ["var_loglik"][name] = {N: float(res[name][N]["ll"].var(ddof=1)) for N in Ns}
        summ["log_mean_Lhat"][name] = {}
        for N in Ns:
            ll = res[name][N]["ll"]; m = ll.max()
            # log of the empirical mean of L_hat (unbiasedness: should not drift with N)
            summ["log_mean_Lhat"][name][N] = float(m + np.log(np.mean(np.exp(ll - m))))
        summ["mean_loglik"] = {name: {N: float(res[name][N]["ll"].mean()) for N in Ns} for name in res}
    summ["time_s"] = {N: float(res["true"][N]["time"]) for N in Ns}
    summ["sd_by_scheme_N1000"] = {k: float(v.std(ddof=1)) for k, v in res_s.items()}
    return summ


# ---------------------------------------------------------------- E4
def kalman_loglik(y, alpha, beta, sz, obs_var):
    """Exact log-likelihood of y_t = mu_t + e_t, e_t~N(0,obs_var), mu AR(1) stationary start."""
    m, P = alpha, sz ** 2 / (1 - beta ** 2)
    ll = 0.0
    for yt in y:
        S = P + obs_var
        ll += -0.5 * (np.log(2 * np.pi * S) + (yt - m) ** 2 / S)
        K = P / S
        m, P = m + K * (yt - m), (1 - K) * P
        m, P = alpha + beta * (m - alpha), beta ** 2 * P + sz ** 2
    return ll


def e4_checks(d, pool):
    out = {}
    # (a) degenerate linear-Gaussian case: no jump, sigma_eta ~ 0 => h_t = theta constant
    pk = SVParams(lam=0.0, sigma_J=1.0, theta=0.08, phi=0.5, sigma_eta=1e-8, rho=-0.3,
                  alpha=0.001, beta=0.95, sigma_zeta=0.1)
    dk = simulate(pk, T, rng=5)
    exact = kalman_loglik(dk["y"], pk.alpha, pk.beta, pk.sigma_zeta, np.exp(pk.theta))
    r = pool.map(_ll, [(dk["y"], pk, 1000, 50 + i, {}) for i in range(50)])
    ll = np.array([x[0] for x in r])
    out["kalman"] = dict(exact=exact, pf_mean=float(ll.mean()), pf_sd=float(ll.std(ddof=1)),
                         pf_mean_minus_exact=float(ll.mean() - exact))

    # (b) PIT on a long series, true parameters, and with a mis-specified filter (rho = 0, lam = 0)
    dl = simulate(PAPER_PARAMS, 5000, rng=11)
    o = bootstrap_filter(dl["y"], PAPER_PARAMS, N=2000, rng=12)
    wrong = SVParams(**{**PAPER_PARAMS.__dict__, "lam": 0.0})
    ow = bootstrap_filter(dl["y"], wrong, N=2000, rng=13)
    u, uw = o["pit"], ow["pit"]
    out["pit"] = dict(ks_p_true=float(stats.kstest(u, "uniform").pvalue),
                      ks_p_nojump=float(stats.kstest(uw, "uniform").pvalue),
                      # tail coverage = what VaR backtesting will look at
                      freq_u_below_1pct_true=float(np.mean(u < 0.01)),
                      freq_u_below_5pct_true=float(np.mean(u < 0.05)),
                      freq_u_below_1pct_nojump=float(np.mean(uw < 0.01)),
                      ljungbox_p_true=float(_ljungbox(stats.norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)))))

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    bins = np.linspace(0, 1, 21)
    ax[0].hist(u, bins=bins, color=BLUE, alpha=0.85)
    ax[0].axhline(len(u) / 20, color=INK2, ls="--", lw=0.8)
    ax[0].set_title(tr("PIT, modèle correct", "PIT, correct model") + f" (KS p = {out['pit']['ks_p_true']:.2f})")
    ax[0].set_xlabel(r"$u_t = \hat P(Y_t \leq y_t | y_{1:t-1})$")
    z = np.sort(stats.norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)))
    zw = np.sort(stats.norm.ppf(np.clip(uw, 1e-12, 1 - 1e-12)))
    q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    ax[1].plot(q, z, ".", ms=2.5, color=BLUE, label=tr(r"filtre avec la vraie $\theta$", r"filter with the true $\theta$"))
    ax[1].plot(q, zw, ".", ms=2.5, color=ORANGE, label=tr(r"filtre sans sauts ($\lambda = 0$)", r"filter without jumps ($\lambda = 0$)"))
    ax[1].plot([-4, 4], [-4, 4], color=INK2, lw=0.8)
    ax[1].set_xlim(-4.2, 4.2); ax[1].set_ylim(-8, 8)
    ax[1].set_title(tr(r"QQ-plot normal de $\Phi^{-1}(u_t)$ (T = 5000)", r"Normal QQ-plot of $\Phi^{-1}(u_t)$ (T = 5000)")); ax[1].legend(loc="upper left")
    ax[1].set_xlabel(tr("quantiles théoriques", "theoretical quantiles"))
    # (a) Kalman
    ax[2].hist(ll - exact, bins=15, color=AQUA, alpha=0.85)
    ax[2].axvline(0, color=INK, lw=1)
    ax[2].set_title(tr("Cas linéaire gaussien : PF − Kalman exact", "Linear Gaussian case: PF − exact Kalman"))
    ax[2].set_xlabel(r"$\log \hat L - \log L_{\rm Kalman}$ (N = 1000, 50 runs)")
    fig.tight_layout(); save(fig, "E4_correctness_checks.png")
    return out


def _ljungbox(x, lags=10):
    from numpy.fft import fft
    n = len(x); x = x - x.mean()
    ac = np.array([np.sum(x[k:] * x[:n - k]) for k in range(lags + 1)]) / np.sum(x * x)
    Q = n * (n + 2) * np.sum(ac[1:] ** 2 / (n - np.arange(1, lags + 1)))
    return stats.chi2.sf(Q, lags)


# ---------------------------------------------------------------- E5
GRIDS = {
    "lam": np.linspace(0.001, 0.05, 13), "sigma_J": np.linspace(0.5, 5, 13),
    "theta": np.linspace(-0.7, 0.9, 13), "phi": np.linspace(0.9, 0.995, 13),
    "sigma_eta": np.linspace(0.05, 0.5, 13), "rho": np.linspace(-0.9, 0.5, 13),
    "alpha": np.linspace(-0.3, 0.3, 13), "beta": np.linspace(0.6, 0.995, 13),
    "sigma_zeta": np.linspace(0.01, 0.3, 13),
}
LATEX = {"lam": r"$\lambda$", "sigma_J": r"$\sigma_J$", "theta": r"$\theta$", "phi": r"$\varphi$",
         "sigma_eta": r"$\sigma_\eta$", "rho": r"$\rho$", "alpha": r"$\alpha$", "beta": r"$\beta$",
         "sigma_zeta": r"$\sigma_\zeta$"}


def e5_profiles(d, pool):
    y = d["y"]; R = 5; N = 1000
    base = PAPER_PARAMS.__dict__
    jobs, keys = [], []
    for name, g in GRIDS.items():
        for v in g:
            for r in range(R):
                jobs.append((y, SVParams(**{**base, name: float(v)}), N, 31 + r, {}))
                keys.append((name, float(v)))
    out = pool.map(_ll, jobs)
    ll = {}
    for k, o in zip(keys, out):
        ll.setdefault(k, []).append(o[0])
    fig, axs = plt.subplots(3, 3, figsize=(11, 8))
    summ = {}
    for ax, (name, g) in zip(axs.ravel(), GRIDS.items()):
        m = np.array([np.mean(ll[(name, float(v))]) for v in g])
        s = np.array([np.std(ll[(name, float(v))], ddof=1) for v in g])
        top = m.max()
        ax.errorbar(g, m - top, yerr=2 * s, fmt="o-", ms=3.5, color=BLUE, ecolor=BLUE, elinewidth=0.8, capsize=0)
        ax.axvline(base[name], color=ORANGE, lw=1.2)
        ax.set_title(LATEX[name]); ax.set_ylim(max((m - top).min() - 3, -60), 3)
        summ[name] = dict(argmax=float(g[np.argmax(m)]), true=base[name],
                          drop_at_grid_edges=[float(m[0] - top), float(m[-1] - top)])
    axs[0, 0].set_ylabel(r"$\log \hat L$ − max")
    axs[1, 0].set_ylabel(r"$\log \hat L$ − max"); axs[2, 0].set_ylabel(r"$\log \hat L$ − max")
    fig.suptitle(tr(("Profils (un paramètre à la fois) de la log-vraisemblance estimée — "
                 "moyenne de 5 runs ± 2 é.-t., N = 1000. Trait orange : vraie valeur"), ("Profiles (one parameter at a time) of the estimated log-likelihood — "
                 "mean of 5 runs ± 2 s.d., N = 1000. Orange line: true value")),
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(); save(fig, "E5_loglik_profiles.png")
    return summ


def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


if __name__ == "__main__":
    which = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]
    d = simulate(PAPER_PARAMS, T, rng=DATA_SEED)
    np.savez(os.path.join(RES, "simulated_data.npz"), **d)
    summary = {}
    path = os.path.join(RES, "phase1_summary.json")
    if os.path.exists(path):
        summary = json.load(open(path))
    with Pool(os.cpu_count()) as pool:
        for e in which:
            t0 = time.time()
            if e == "e1": e1_data(d)
            if e == "e2": summary["E2_tracking"] = e2_tracking(d, pool)
            if e == "e3": summary["E3_variance"] = e3_variance(d, pool)
            if e == "e4": summary["E4_checks"] = e4_checks(d, pool)
            if e == "e5": summary["E5_profiles"] = e5_profiles(d, pool)
            print(e, f"{time.time() - t0:.0f}s", flush=True)
            json.dump(_json(summary), open(path, "w"), indent=1)
