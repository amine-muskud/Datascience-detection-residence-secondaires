from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score

from rsrp import calendrier
from rsrp.donnees import Courbes


def jours_du_groupe(courbes: Courbes, masque_clients, saison: str) -> np.ndarray:
    saisons = calendrier.saison(courbes.jours)
    bloc = courbes.kwh[np.asarray(masque_clients)][:, saisons == saison, :]
    jours = bloc.reshape(-1, bloc.shape[-1])
    return jours[~np.isnan(jours).any(axis=1)]


class GenerateurProfilMoyen:
    def fit(self, jours: np.ndarray) -> GenerateurProfilMoyen:
        self.moyenne = jours.mean(axis=0)
        self.ecart = jours.std(axis=0)
        return self

    def sample(self, n: int, graine: int = 0) -> np.ndarray:
        rng = np.random.default_rng(graine)
        bruit = rng.normal(0, 1, size=(n, len(self.moyenne))) * self.ecart
        noyau = np.ones(5) / 5
        lisse = np.apply_along_axis(lambda b: np.convolve(b, noyau, mode="same"), 1, bruit)
        return np.maximum(self.moyenne + lisse, 0)


class GenerateurMelange:
    def __init__(
        self,
        n_composantes_acp: int = 10,
        max_melange: int = 6,
        residus: bool = True,
        graine: int = 0,
    ):
        self.n_composantes_acp = n_composantes_acp
        self.max_melange = max_melange
        self.residus = residus
        self.graine = graine

    def fit(self, jours: np.ndarray) -> GenerateurMelange:
        log = np.log1p(jours)
        n_acp = min(self.n_composantes_acp, log.shape[0] - 1, log.shape[1])
        self.acp = PCA(n_acp, random_state=self.graine).fit(log)
        scores = self.acp.transform(log)
        self.ecarts = log - self.acp.inverse_transform(scores)
        meilleur = None
        for k in range(1, self.max_melange + 1):
            if k * 5 > len(scores):
                break
            gmm = GaussianMixture(k, covariance_type="full", random_state=self.graine).fit(scores)
            bic = gmm.bic(scores)
            if meilleur is None or bic < meilleur[0]:
                meilleur = (bic, gmm)
        self.melange = meilleur[1]
        return self

    def sample(self, n: int, graine: int = 0) -> np.ndarray:
        self.melange.random_state = graine
        scores, _ = self.melange.sample(n)
        rng = np.random.default_rng(graine)
        log = self.acp.inverse_transform(scores[rng.permutation(n)])
        if self.residus:
            log = log + self.ecarts[rng.integers(0, len(self.ecarts), n)]
        return np.maximum(np.expm1(log), 0)


def _resume(jours: np.ndarray) -> np.ndarray:
    total = jours.sum(axis=1, keepdims=True)
    return np.hstack(
        [jours, total, jours.std(axis=1, keepdims=True), jours.max(axis=1, keepdims=True)]
    )


def auc_discriminateur(reels: np.ndarray, generes: np.ndarray, graine: int = 0) -> float:
    n = min(len(reels), len(generes), 3000)
    rng = np.random.default_rng(graine)
    a = reels[rng.choice(len(reels), n, replace=False)]
    b = generes[rng.choice(len(generes), n, replace=False)]
    X = np.vstack([_resume(a), _resume(b)])
    y = np.r_[np.zeros(n), np.ones(n)]
    modele = RandomForestClassifier(n_estimators=200, random_state=graine, n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=graine)
    return float(cross_val_score(modele, X, y, cv=cv, scoring="roc_auc").mean())


def comparer(reels: np.ndarray, generes: np.ndarray) -> dict:
    tot_r = reels.sum(axis=1)
    tot_g = generes.sum(axis=1)
    seuil = 0.25 * np.median(tot_r)
    return {
        "mae_profil_moyen": float(np.mean(np.abs(reels.mean(axis=0) - generes.mean(axis=0)))),
        "mae_ecart_type": float(np.mean(np.abs(reels.std(axis=0) - generes.std(axis=0)))),
        "wasserstein_total_jour": float(wasserstein_distance(tot_r, tot_g)),
        "part_jours_vides_reels": float((tot_r < seuil).mean()),
        "part_jours_vides_generes": float((tot_g < seuil).mean()),
        "auc_discriminateur": auc_discriminateur(reels, generes),
    }
