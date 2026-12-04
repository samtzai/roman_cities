"""
Hierarchical Bayesian model of Ptolemy's coordinates (NumPyro / NUTS).

Generative model, for every place ``i`` in province ``p(i)``:

* a latent *true Ptolemaic* position ``z_i`` (degrees, flat prior);
* each available source ``s`` (the editions ``madrid`` / ``greacus`` / ``muller`` of the
  original 98 cities, the recensions ``omega`` / ``xi`` of the Graßhoff & Defaux catalogue, or
  ``given``, the dataset's own column when nothing else is known) is a noisy copy

      o_is ~ (1 - pi_s) N(z_i, sigma_s^2 I) + pi_s N(z_i, (sigma_s^2 + tau^2) I)

  i.e. a small source-specific copying jitter ``sigma_s`` plus a heavy-tailed copying-error
  component (probability ``pi_s``, scale ``tau``); at least one source of every place is
  assumed to be a faithful copy (patterns flagging all its sources get zero prior mass);
* the modern position (ETRS89 / UTM 30N, units of 100 km) is an affine map of the latent
  position with per-province partial pooling towards a global map

      y_i ~ (1 - rho) N(A_p z_i + b_p, sigma_y^2 I) + rho N(A_p z_i + b_p, (sigma_y^2 + kappa^2) I)
      A_p = A + s_A eps_A,p,   b_p = b + s_b eps_b,p

  where the second residual component (probability ``rho``) absorbs misidentified sites and
  strong local distortions, so that they are not blamed on copying errors.

Because ``z_i`` enters linearly and the copying-error indicators are discrete, both are
integrated out exactly (per place: a 2-D Gaussian integral for each of the ``2^S`` inlier /
outlier patterns), so NUTS only samples the ~40 global parameters. Held-out places are
predicted from their Ptolemaic observations only (and their province, which is given by
Ptolemy's chapter): posterior predictive samples give the mean location, 80 / 90 % credible
radii and covariance ellipses; the posterior of the indicator patterns gives the probability
that each observation is a copying error.

CLI (fit on a whole dataset and write the posterior summaries)::

    python -m src.hierarchical -d hispania_expanded -o outs/hbayes
    python -m src.hierarchical -d muller98 --no-pool          # global affine only
    python -m src.hierarchical -d muller98 --no-heavy-tail    # Gaussian copying + residual
"""

from __future__ import annotations

import argparse
import itertools
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import DATASETS, EXPANDED_HISPANIA, DataConfig

SOURCES = ("madrid", "greacus", "muller", "omega", "xi", "given")
PROVINCES = ("Baetica", "Lusitania", "Tarraconensis")
PTOL_CENTER = np.array([10.0, 40.0])  # (lon, lat) degrees, centring of the latent positions
KM_UNIT = 100.0  # modern coordinates are modelled in units of 100 km
LEVELS = (0.8, 0.9)


# ----------------------------------------------------------------------------- observations
@dataclass
class Observations:
    """Ptolemaic observations ``obs`` (n, S, 2) as (lon, lat) degrees with ``mask`` (n, S)."""

    obs: np.ndarray
    mask: np.ndarray
    province: np.ndarray  # (n,) int codes into ``provinces``
    provinces: tuple
    cities: np.ndarray


@lru_cache(maxsize=1)
def _reference_tables():
    """City -> editions (madrid/greacus/muller), recensions and province, from the shipped data."""
    from .editions import EDITIONS_98, align_editions

    cols = DataConfig()
    editions = {}
    try:
        aligned = align_editions(EDITIONS_98, cols)
        for ed_name, src in zip(EDITIONS_98, ("madrid", "greacus", "muller"), strict=True):
            t = aligned[ed_name].set_index(cols.city_col)
            editions[src] = t[[cols.ptolemy_lon_col, cols.ptolemy_lat_col]]
    except (FileNotFoundError, ValueError, KeyError):
        pass
    expanded = None
    if os.path.exists(EXPANDED_HISPANIA):
        expanded = pd.read_excel(EXPANDED_HISPANIA).drop_duplicates("City").set_index("City")
    return editions, expanded


def build_observations(df: pd.DataFrame, cols: DataConfig | None = None) -> Observations:
    """
    Collect every available Ptolemaic observation of each row of ``df``.

    Original cities (found in the three 98-city editions) get ``madrid/greacus/muller``; rows with
    ``Ptolemy_*_Omega/Xi`` columns (in ``df`` or the expanded file) get ``omega/xi``; any other
    row falls back to its own ``Ptolemy_Lon/Lat`` as source ``given``. The province comes from a
    ``province`` column or the expanded file (``Unknown`` otherwise).
    """
    cols = cols or DataConfig()
    editions, expanded = _reference_tables()
    n, s_idx = len(df), {s: k for k, s in enumerate(SOURCES)}
    obs = np.zeros((n, len(SOURCES), 2))
    mask = np.zeros((n, len(SOURCES)), bool)
    provinces = []
    for i, (_, r) in enumerate(df.iterrows()):
        city = r[cols.city_col]
        ref = expanded.loc[city] if expanded is not None and city in expanded.index else None
        is_orig = all(city in t.index for t in editions.values()) and len(editions) == 3
        if ref is not None and "is_original98" in ref:
            is_orig = is_orig and bool(ref["is_original98"])
        if is_orig:
            for src, t in editions.items():
                obs[i, s_idx[src]] = t.loc[city].to_numpy()
                mask[i, s_idx[src]] = True
        else:
            for src, suffix in (("omega", "Omega"), ("xi", "Xi")):
                lon_c, lat_c = f"Ptolemy_Lon_{suffix}", f"Ptolemy_Lat_{suffix}"
                row = r if lon_c in r.index else ref
                if row is not None and lon_c in row.index and pd.notna(row[lon_c]):
                    if pd.notna(row[lat_c]):
                        obs[i, s_idx[src]] = (row[lon_c], row[lat_c])
                        mask[i, s_idx[src]] = True
        if not mask[i].any():
            obs[i, s_idx["given"]] = (r[cols.ptolemy_lon_col], r[cols.ptolemy_lat_col])
            mask[i, s_idx["given"]] = True
        prov = r["province"] if "province" in r.index and pd.notna(r["province"]) else None
        if prov is None and ref is not None:
            prov = ref["province"]
        provinces.append(prov if isinstance(prov, str) else "Unknown")
    names = tuple(p for p in PROVINCES if p in provinces) + tuple(
        sorted({p for p in provinces if p not in PROVINCES})
    )
    code = np.array([names.index(p) for p in provinces])
    return Observations(obs, mask, code, names, df[cols.city_col].to_numpy())


# ----------------------------------------------------------------------------- likelihood
def _pattern_loglik(xp, obs, mask, combos, sigma, pi, tau, a_map, b, sy, y=None, has_y=None):
    """
    log p(observations [, y] | pattern c, params) for every place and inlier/outlier pattern.

    Returns ``(logp + logprior)`` of shape (n, C) plus the per-pattern sufficient statistics
    ``a`` (n, C) and ``s1`` (n, C, 2) of the latent position given the observations.
    ``xp`` is ``numpy`` or ``jax.numpy``; ``a_map`` (n, 2, 2), ``b`` (n, 2) are per-place maps.
    """
    m = mask[:, None, :].astype(obs.dtype)  # (n, 1, S)
    v = sigma[None, :] ** 2 + combos * tau**2  # (C, S)
    w = m / v[None]  # (n, C, S)
    a = w.sum(-1)
    s1 = xp.einsum("ncs,nsd->ncd", w, obs)
    s2 = (w * (obs**2).sum(-1)[:, None, :]).sum(-1)
    lognorm = (m * xp.log(2 * np.pi * v)[None]).sum(-1)
    flag = combos[None]  # (1, C, S)
    logprior = (m * (flag * xp.log(pi) + (1 - flag) * xp.log1p(-pi))).sum(-1) + (
        (1 - m) * flag * -1e30
    ).sum(-1)
    # identifying assumption: at least one source of each place preserves the archetype
    # (otherwise "all copies wrong" would act as a second residual term)
    n_inlier = (m * (1 - flag)).sum(-1)
    logprior = logprior + xp.where(n_inlier > 0.5, 0.0, -1e30)
    if y is None:  # observations only: 2-D Gaussian integral with P = a I
        logp = -lognorm + xp.log(2 * np.pi) - xp.log(a) + 0.5 * (s1**2).sum(-1) / a - 0.5 * s2
        return logp + logprior, a, s1
    sy2 = sy**2
    hy = has_y.astype(obs.dtype)[:, None]  # (n, 1)
    r = y - b  # (n, 2)
    ata = xp.einsum("nki,nkj->nij", a_map, a_map) / sy2  # (n, 2, 2)
    atr = xp.einsum("nki,nk->ni", a_map, r) / sy2
    p11 = a + hy * ata[:, None, 0, 0]
    p22 = a + hy * ata[:, None, 1, 1]
    p12 = hy * ata[:, None, 0, 1]
    det = p11 * p22 - p12**2
    h1 = s1[..., 0] + hy * atr[:, None, 0]
    h2 = s1[..., 1] + hy * atr[:, None, 1]
    quad = (p22 * h1**2 - 2 * p12 * h1 * h2 + p11 * h2**2) / det
    c = s2 + hy * ((r**2).sum(-1) / sy2)[:, None]
    logp = (
        -lognorm
        - hy * xp.log(2 * np.pi * sy2)
        + xp.log(2 * np.pi)
        - 0.5 * xp.log(det)
        + 0.5 * quad
        - 0.5 * c
    )
    return logp + logprior, a, s1


def _full_loglik(xp, obs, mask, combos, sigma, pi, tau, a_map, b, sy, rho, kappa, y, has_y):
    """Pattern log-likelihoods including the residual mixture: (n, 2C) if ``rho`` is given
    (first C patterns: ordinary residual, last C: residual outlier), else (n, C)."""
    ll0, _, _ = _pattern_loglik(xp, obs, mask, combos, sigma, pi, tau, a_map, b, sy, y, has_y)
    if rho is None:
        return ll0
    sy1 = xp.sqrt(sy**2 + kappa**2)
    ll1, _, _ = _pattern_loglik(xp, obs, mask, combos, sigma, pi, tau, a_map, b, sy1, y, has_y)
    return xp.concatenate([ll0 + xp.log1p(-rho), ll1 + xp.log(rho)], axis=-1)


def _model(obs, mask, prov, y, has_y, combos, n_prov, pool=True, heavy=True):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    n_src = obs.shape[1]
    # inlier copying jitter: 1.2' floor (values are given to 5') + a log-normal part; the
    # log-normal prior keeps the sampler away from sigma -> 0 when copies are identical
    sigma = 0.02 + numpyro.sample(
        "sigma_raw", dist.LogNormal(np.log(0.03), 0.75).expand([n_src]).to_event(1)
    )
    numpyro.deterministic("sigma", sigma)
    if heavy:
        pi = numpyro.sample("pi", dist.Beta(1.0, 9.0).expand([n_src]).to_event(1))
        tau = numpyro.sample("tau", dist.LogNormal(np.log(1.5), 0.5))
    else:
        pi, tau = jnp.full(n_src, 1e-12), jnp.array(1.0)
    a_glob = numpyro.sample("A", dist.Normal(0.0, 2.0).expand([2, 2]).to_event(2))
    b_glob = numpyro.sample("b", dist.Normal(0.0, 5.0).expand([2]).to_event(1))
    if pool:
        s_a = numpyro.sample("s_A", dist.HalfNormal(0.2))
        s_b = numpyro.sample("s_b", dist.HalfNormal(0.5))
        e_a = numpyro.sample("eps_A", dist.Normal(0, 1).expand([n_prov, 2, 2]).to_event(3))
        e_b = numpyro.sample("eps_b", dist.Normal(0, 1).expand([n_prov, 2]).to_event(2))
        a_p = numpyro.deterministic("A_p", a_glob[None] + s_a * e_a)
        b_p = numpyro.deterministic("b_p", b_glob[None] + s_b * e_b)
    else:
        a_p = numpyro.deterministic("A_p", jnp.broadcast_to(a_glob, (n_prov, 2, 2)))
        b_p = numpyro.deterministic("b_p", jnp.broadcast_to(b_glob, (n_prov, 2)))
    sy = numpyro.sample("sigma_y", dist.HalfNormal(1.0))
    rho = kappa = None
    if heavy:  # heavy-tailed residual: misidentified sites / strong local distortion
        rho = numpyro.sample("rho", dist.Beta(1.0, 9.0))
        kappa = numpyro.sample("kappa", dist.LogNormal(np.log(1.5), 0.5))
    ll = _full_loglik(
        jnp, obs, mask, combos, sigma, pi, tau, a_p[prov], b_p[prov], sy, rho, kappa, y, has_y
    )
    numpyro.factor("loglik", jax_logsumexp(ll).sum())


def jax_logsumexp(x):
    from jax.scipy.special import logsumexp

    return logsumexp(x, axis=-1)


def _np_logsumexp(x, axis=-1):
    mx = x.max(axis=axis, keepdims=True)
    return (mx + np.log(np.exp(x - mx).sum(axis=axis, keepdims=True))).squeeze(axis)


# ----------------------------------------------------------------------------- estimator
class HierarchicalBayes:
    """
    ``fit(train_df)`` -> NUTS posterior; ``predict(df)`` -> posterior predictive per row.

    Args:
        pool: per-province affine maps with partial pooling (False: one global map).
        heavy: heavy-tailed copying-error component (False: Gaussian copying noise only).
        num_warmup / num_samples / num_chains: NUTS settings.
    """

    def __init__(
        self,
        pool: bool = True,
        heavy: bool = True,
        num_warmup: int = 500,
        num_samples: int = 500,
        num_chains: int = 1,
        seed: int = 0,
        cols: DataConfig | None = None,
    ):
        self.pool, self.heavy = pool, heavy
        self.num_warmup, self.num_samples, self.num_chains = num_warmup, num_samples, num_chains
        self.seed, self.cols = seed, cols or DataConfig()

    # -- helpers
    def _sources(self, o: Observations) -> np.ndarray:
        return np.flatnonzero(o.mask.any(0))

    def _encode(self, o: Observations):
        src = self.src_
        obs = o.obs[:, src] - PTOL_CENTER
        mask = o.mask[:, src]
        prov = np.array(
            [
                self.provinces_.index(o.provinces[k])
                if o.provinces[k] in self.provinces_
                else len(self.provinces_)
                for k in o.province
            ]
        )
        return obs, mask, prov

    def fit(self, df: pd.DataFrame) -> HierarchicalBayes:
        import jax
        from numpyro.infer import MCMC, NUTS

        jax.config.update("jax_enable_x64", True)  # the Gaussian integrals cancel in float32

        from .site_prior import to_km

        o = build_observations(df, self.cols)
        self.src_ = self._sources(o)
        self.sources_ = tuple(SOURCES[k] for k in self.src_)
        self.provinces_ = tuple(o.provinces)
        obs, mask, prov = self._encode(o)
        y = to_km(df[self.cols.modern_lat_col].to_numpy(), df[self.cols.modern_lon_col].to_numpy())
        self.y_center_ = y.mean(0)
        y = (y - self.y_center_) / KM_UNIT
        n_src = len(self.src_)
        if self.heavy:
            self.combos_ = np.array(list(itertools.product((0.0, 1.0), repeat=n_src)))
        else:
            self.combos_ = np.zeros((1, n_src))
        mcmc = MCMC(
            NUTS(_model, target_accept_prob=0.9, max_tree_depth=8),
            num_warmup=self.num_warmup,
            num_samples=self.num_samples,
            num_chains=self.num_chains,
            chain_method="sequential",
            progress_bar=False,
        )
        mcmc.run(
            jax.random.PRNGKey(self.seed),
            obs,
            mask,
            prov,
            y,
            np.ones(len(y), bool),
            self.combos_,
            len(self.provinces_),
            self.pool,
            self.heavy,
        )
        self.mcmc_ = mcmc
        s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
        if not self.heavy:
            m = len(s["sigma"])
            s["pi"], s["tau"] = np.full((m, n_src), 1e-12), np.ones(m)
            s["rho"], s["kappa"] = np.zeros(m), np.zeros(m)
        self.samples_ = s
        self._train = (obs, mask, prov, y)
        return self

    def _params(self, prov):
        """Per-sample, per-place affine parameters; unknown provinces use the global map."""
        s = self.samples_
        a_p = np.concatenate([s["A_p"], s["A"][:, None]], axis=1)
        b_p = np.concatenate([s["b_p"], s["b"][:, None]], axis=1)
        return a_p[:, prov], b_p[:, prov]

    def _pattern_weights(self, obs, mask, prov, y=None):
        """Posterior weights of the inlier/outlier patterns per sample: (M, n, C)."""
        s = self.samples_
        a_all, b_all = self._params(prov)
        out, stats = [], []
        for k in range(len(s["sigma"])):
            ll, a, s1 = _pattern_loglik(
                np,
                obs,
                mask,
                self.combos_,
                s["sigma"][k],
                s["pi"][k],
                s["tau"][k],
                a_all[k],
                b_all[k],
                s["sigma_y"][k],
                None,
                None,
            )
            if y is not None:
                rho = s["rho"][k] if self.heavy else None
                ll = _full_loglik(
                    np,
                    obs,
                    mask,
                    self.combos_,
                    s["sigma"][k],
                    s["pi"][k],
                    s["tau"][k],
                    a_all[k],
                    b_all[k],
                    s["sigma_y"][k],
                    rho,
                    s["kappa"][k],
                    y,
                    np.ones(len(obs), bool),
                )
            out.append(np.exp(ll - _np_logsumexp(ll)[:, None]))
            stats.append((a, s1))
        return np.stack(out), stats

    def predict(self, df: pd.DataFrame, n_draws: int = 4, seed: int = 0) -> pd.DataFrame:
        """
        Posterior predictive from the Ptolemaic observations (and province) of each row.

        Returns one row per input row: ``pred_lat, pred_lon`` (posterior mean), ``cr80_km,
        cr90_km`` (credible radii around the mean), ``sxx, syy, sxy`` (predictive covariance,
        km^2, UTM 30N axes) and ``p_copy_<source>`` (probability of a copying error).
        """
        from .site_prior import from_km

        o = build_observations(df, self.cols)
        obs, mask, prov = self._encode(o)
        rng = np.random.default_rng(seed)
        s = self.samples_
        w, stats = self._pattern_weights(obs, mask, prov)
        a_all, b_all = self._params(prov)
        n = len(obs)
        means, draws = [], []
        for k, (a, s1) in enumerate(stats):
            zbar = s1 / a[..., None]  # (n, C, 2)
            mu = np.einsum("nij,ncj->nci", a_all[k], zbar) + b_all[k][:, None]
            means.append((w[k][..., None] * mu).sum(1))
            for _ in range(n_draws):
                c = (rng.random((n, 1)) > np.cumsum(w[k], 1)).sum(1).clip(max=w.shape[2] - 1)
                ac = a[np.arange(n), c]
                cov = np.einsum("nij,nkj->nik", a_all[k], a_all[k]) / ac[:, None, None]
                out_res = rng.random(n) < s["rho"][k]  # residual-outlier component
                var_y = s["sigma_y"][k] ** 2 + out_res * s["kappa"][k] ** 2
                cov = cov + var_y[:, None, None] * np.eye(2)
                chol = np.linalg.cholesky(cov)
                draws.append(
                    mu[np.arange(n), c] + np.einsum("nij,nj->ni", chol, rng.standard_normal((n, 2)))
                )
        mean = np.mean(means, 0) * KM_UNIT + self.y_center_
        draws = np.stack(draws) * KM_UNIT + self.y_center_  # (D, n, 2) km
        dist = np.linalg.norm(draws - mean[None], axis=-1)
        lat, lon = from_km(mean)
        res = pd.DataFrame({"pred_lat": lat, "pred_lon": lon})
        for lv in LEVELS:
            res[f"cr{int(lv * 100)}_km"] = np.quantile(dist, lv, axis=0)
        dc = draws - mean[None]
        res["sxx"], res["syy"] = (dc[..., 0] ** 2).mean(0), (dc[..., 1] ** 2).mean(0)
        res["sxy"] = (dc[..., 0] * dc[..., 1]).mean(0)
        pc = np.einsum("mnc,cs->ns", w, self.combos_) / w.shape[0]
        for j, src in enumerate(self.sources_):
            res[f"p_copy_{src}"] = np.where(mask[:, j], pc[:, j], np.nan)
        return res

    def copy_error_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-observation probability of a copying error given *all* data (incl. modern)."""
        from .site_prior import to_km

        o = build_observations(df, self.cols)
        obs, mask, prov = self._encode(o)
        y = (
            to_km(df[self.cols.modern_lat_col].to_numpy(), df[self.cols.modern_lon_col].to_numpy())
            - self.y_center_
        ) / KM_UNIT
        w, _ = self._pattern_weights(obs, mask, prov, y)
        n_c = len(self.combos_)
        combos = np.vstack([self.combos_] * (w.shape[2] // n_c))
        pc = np.einsum("mnc,cs->ns", w, combos) / w.shape[0]
        p_res = w[..., n_c:].sum(-1).mean(0) if w.shape[2] > n_c else np.zeros(len(obs))
        rows = []
        for i in range(len(obs)):
            for j, src in enumerate(self.sources_):
                if mask[i, j]:
                    lon, lat = obs[i, j] + PTOL_CENTER
                    rows.append(
                        {
                            "place_id": i,
                            "city": o.cities[i],
                            "province": o.provinces[o.province[i]],
                            "source": src,
                            "ptolemy_lon": lon,
                            "ptolemy_lat": lat,
                            "p_copy_error": pc[i, j],
                            "p_residual_outlier": p_res[i],
                        }
                    )
        return pd.DataFrame(rows)

    def province_table(self) -> pd.DataFrame:
        """Posterior mean / sd / 90 % interval of the affine parameters per province.

        ``A`` is reported in km per Ptolemaic degree (columns: d(east), d(north) per d(lon),
        d(lat)), ``b`` as the modern position (UTM 30N km) of the reference point
        (lon 10°, lat 40° in Ptolemy's frame)."""
        s = self.samples_
        rows = []
        names = list(self.provinces_) + ["global"]
        a_p = np.concatenate([s["A_p"], s["A"][:, None]], axis=1) * KM_UNIT
        b_p = np.concatenate([s["b_p"], s["b"][:, None]], axis=1) * KM_UNIT + self.y_center_
        for p, name in enumerate(names):
            entries = {
                "A_east_per_lon": a_p[:, p, 0, 0],
                "A_east_per_lat": a_p[:, p, 0, 1],
                "A_north_per_lon": a_p[:, p, 1, 0],
                "A_north_per_lat": a_p[:, p, 1, 1],
                "b_east_km": b_p[:, p, 0],
                "b_north_km": b_p[:, p, 1],
                "rotation_deg": np.degrees(np.arctan2(a_p[:, p, 1, 0], a_p[:, p, 0, 0])),
            }
            for k, v in entries.items():
                rows.append(
                    {
                        "province": name,
                        "param": k,
                        "mean": v.mean(),
                        "sd": v.std(),
                        "q05": np.quantile(v, 0.05),
                        "q95": np.quantile(v, 0.95),
                    }
                )
        return pd.DataFrame(rows)

    def noise_table(self) -> pd.DataFrame:
        """Posterior of the copying noise per source and of the residual scale."""
        s = self.samples_
        rows = []
        for j, src in enumerate(self.sources_):
            rows.append(
                {
                    "source": src,
                    "sigma_arcmin": 60 * s["sigma"][:, j].mean(),
                    "sigma_arcmin_sd": 60 * s["sigma"][:, j].std(),
                    "pi_copy_error": s["pi"][:, j].mean(),
                    "pi_copy_error_sd": s["pi"][:, j].std(),
                }
            )
        t = pd.DataFrame(rows)
        t.attrs["tau_deg"] = float(s["tau"].mean())
        t.attrs["sigma_y_km"] = float(s["sigma_y"].mean() * KM_UNIT)
        t.attrs["rho"] = float(s["rho"].mean())
        t.attrs["kappa_km"] = float(s["kappa"].mean() * KM_UNIT)
        return t

    def diagnostics(self) -> dict:
        from numpyro.diagnostics import summary

        summ = summary(self.mcmc_.get_samples(group_by_chain=True))
        rhat = [np.nanmax(v["r_hat"]) for v in summ.values()]
        ess = [np.nanmin(v["n_eff"]) for v in summ.values()]
        div = int(np.asarray(self.mcmc_.get_extra_fields()["diverging"]).sum())
        return {
            "max_r_hat": float(np.nanmax(rhat)),
            "min_ess": float(np.nanmin(ess)),
            "divergences": div,
        }


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-d",
        "--dataset",
        default="hispania_expanded",
        help="dataset name (see src.experiments --list) or Excel path",
    )
    parser.add_argument("-o", "--output", default="outs/hbayes")
    parser.add_argument("--no-pool", action="store_true", help="one global affine map")
    parser.add_argument("--no-heavy-tail", action="store_true", help="Gaussian copying noise")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    import numpyro

    numpyro.set_host_device_count(max(1, args.chains))
    from .data_loader import DataLoader

    df = DataLoader(DataConfig()).load_data(DATASETS.get(args.dataset, args.dataset))
    df = df.reset_index(drop=True)
    model = HierarchicalBayes(
        not args.no_pool, not args.no_heavy_tail, args.warmup, args.samples, args.chains, args.seed
    ).fit(df)
    os.makedirs(args.output, exist_ok=True)
    pred = model.predict(df)
    pred.insert(0, "city", df["City"].to_numpy())
    pred["true_lat"], pred["true_lon"] = df["Modern_Lat"].to_numpy(), df["Modern_Lon"].to_numpy()
    pred.to_csv(f"{args.output}/posterior_predictive.csv", index=False)
    copy = model.copy_error_table(df)
    copy.to_csv(f"{args.output}/copy_errors.csv", index=False)
    prov = model.province_table()
    prov.to_csv(f"{args.output}/province_params.csv", index=False)
    noise = model.noise_table()
    noise.to_csv(f"{args.output}/source_noise.csv", index=False)
    diag = model.diagnostics()
    pd.Series(diag).to_csv(f"{args.output}/diagnostics.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(
            f"{args.dataset}: {len(df)} places, sources {model.sources_}, "
            f"provinces {model.provinces_}"
        )
        print("diagnostics:", diag)
        print(
            f"tau = {noise.attrs['tau_deg']:.2f} deg, sigma_y = {noise.attrs['sigma_y_km']:.0f} "
            f"km, residual outliers rho = {noise.attrs['rho']:.2f} with extra scale "
            f"{noise.attrs['kappa_km']:.0f} km"
        )
        print(noise.to_string(index=False))
        print(prov.pivot_table(index="province", columns="param", values="mean").to_string())
        top = copy.sort_values("p_copy_error", ascending=False).head(15)
        print("most likely copying errors:\n" + top.to_string(index=False))
    print(f"written to {args.output}/")


if __name__ == "__main__":
    main()
