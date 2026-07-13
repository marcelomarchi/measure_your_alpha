#!/usr/bin/env python3
"""
prototipo_montecarlo.py
Validação por Monte Carlo dos dois estimadores (Cobb-Douglas log-log
e saturação hiperbólica), em dois regimes geradores distintos.

Regime CD  : dados gerados por Y = C * L^alpha           (sem teto)
Regime SAT : dados gerados por Y = Ymax * L / (Km + L)    (com teto)

Para cada réplica: sorteia tamanhos L, sorteia o parâmetro verdadeiro,
gera Y com ruído lognormal, ajusta AMBOS os modelos, guarda estimativas.
Ao final: viés, desvio-padrão e cobertura de IC 95%.
"""
import numpy as np
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings("ignore")

rng = np.random.default_rng(20260713)

# ----------------------- configuração -----------------------
M = 5000                     # nº de simulações Monte Carlo
N_TEAMS = 40                 # observações por réplica (equipes)
L_MIN, L_MAX = 3, 80         # faixa de tamanho de equipe
NOISE_SIGMA = 0.12           # desvio do ruído lognormal (multiplicativo)
ALPHA_LO, ALPHA_HI = 0.60, 0.999   # faixa do alpha verdadeiro (regime CD)
C_TRUE = 3.0                 # constante de escala (regime CD)
# regime SAT: Ymax e Km verdadeiros sorteados por réplica
YMAX_LO, YMAX_HI = 60, 160
KM_LO, KM_HI = 10, 40

# ----------------------- modelos -----------------------
def sat_model(L, Ymax, Km):
    return Ymax * L / (Km + L)

def fit_saturation(L, Y):
    p0 = [max(Y) * 1.2, np.median(L)]
    popt, pcov = curve_fit(sat_model, L, Y, p0=p0, maxfev=20000,
                           bounds=([0, 0], [np.inf, np.inf]))
    perr = np.sqrt(np.diag(pcov))          # erros-padrão assintóticos
    yhat = sat_model(L, *popt)
    r2 = 1 - np.sum((Y - yhat)**2) / np.sum((Y - Y.mean())**2)
    return popt[0], popt[1], perr[0], perr[1], r2

def fit_loglog(L, Y):
    x, y = np.log(L), np.log(Y)
    n = len(x)
    xm, ym = x.mean(), y.mean()
    Sxx = np.sum((x - xm)**2)
    alpha = np.sum((x - xm) * (y - ym)) / Sxx
    lnC = ym - alpha * xm
    resid = y - (lnC + alpha * x)
    s2 = np.sum(resid**2) / (n - 2)
    se_alpha = np.sqrt(s2 / Sxx)
    r2 = 1 - np.sum(resid**2) / np.sum((y - ym)**2)
    return alpha, se_alpha, r2

def draw_L():
    return rng.integers(L_MIN, L_MAX + 1, N_TEAMS).astype(float)

def add_noise(y_true):
    # ruído multiplicativo lognormal (garante Y>0, assimetria realista)
    return y_true * rng.lognormal(mean=0.0, sigma=NOISE_SIGMA, size=len(y_true))

# ----------------------- Monte Carlo -----------------------
def run_regime(regime):
    """regime in {'CD','SAT'}. Retorna dict de arrays com as estimativas."""
    rec = {k: [] for k in [
        "alpha_true", "ymax_true", "km_true",
        "alpha_hat", "alpha_se", "alpha_r2",
        "ymax_hat", "km_hat", "ymax_se", "km_se", "sat_r2",
        "alpha_cover", "ymax_cover", "km_cover",
    ]}
    for _ in range(M):
        L = draw_L()
        if regime == "CD":
            a_true = rng.uniform(ALPHA_LO, ALPHA_HI)
            y_true = C_TRUE * L**a_true
            ymax_true, km_true = np.nan, np.nan
        else:  # SAT
            ymax_true = rng.uniform(YMAX_LO, YMAX_HI)
            km_true = rng.uniform(KM_LO, KM_HI)
            y_true = sat_model(L, ymax_true, km_true)
            a_true = np.nan
        Y = add_noise(y_true)

        # ---- ajuste log-log (Cobb-Douglas) ----
        try:
            a_hat, a_se, a_r2 = fit_loglog(L, Y)
        except Exception:
            continue
        # ---- ajuste saturação ----
        try:
            ym_hat, km_hat, ym_se, km_se, s_r2 = fit_saturation(L, Y)
        except Exception:
            continue

        rec["alpha_true"].append(a_true)
        rec["ymax_true"].append(ymax_true)
        rec["km_true"].append(km_true)
        rec["alpha_hat"].append(a_hat)
        rec["alpha_se"].append(a_se)
        rec["alpha_r2"].append(a_r2)
        rec["ymax_hat"].append(ym_hat)
        rec["km_hat"].append(km_hat)
        rec["ymax_se"].append(ym_se)
        rec["km_se"].append(km_se)
        rec["sat_r2"].append(s_r2)

        # cobertura do IC 95% (só faz sentido no regime que gerou o parâmetro)
        if regime == "CD":
            lo, hi = a_hat - 1.96*a_se, a_hat + 1.96*a_se
            rec["alpha_cover"].append(lo <= a_true <= hi)
        else:
            lo_y, hi_y = ym_hat - 1.96*ym_se, ym_hat + 1.96*ym_se
            lo_k, hi_k = km_hat - 1.96*km_se, km_hat + 1.96*km_se
            rec["ymax_cover"].append(lo_y <= ymax_true <= hi_y)
            rec["km_cover"].append(lo_k <= km_true <= hi_k)

    return {k: np.array(v, dtype=float) for k, v in rec.items()}

def summarize_CD(r):
    print("\n" + "="*66)
    print(f"REGIME 1 — dados gerados por COBB-DOUGLAS  Y = C·L^α  (sem teto)")
    print(f"  {len(r['alpha_hat'])} réplicas válidas | α verdadeiro ~ U[{ALPHA_LO}, {ALPHA_HI}]")
    print("="*66)
    err = r["alpha_hat"] - r["alpha_true"]
    print("\n[Estimador log-log — o modelo CORRETO neste regime]")
    print(f"  viés médio de α̂      : {err.mean():+.4f}")
    print(f"  desvio-padrão de α̂   : {r['alpha_hat'].std():.4f}")
    print(f"  |erro| médio          : {np.abs(err).mean():.4f}")
    print(f"  cobertura IC95% de α  : {100*r['alpha_cover'].mean():.1f}%  (alvo: 95%)")
    print(f"  R² médio (log-log)    : {r['alpha_r2'].mean():.4f}")
    print("\n[Estimador de saturação — modelo ERRADO neste regime]")
    print(f"  Ymax estimado (mediana): {np.median(r['ymax_hat']):.0f}"
          f"   [IQR {np.percentile(r['ymax_hat'],25):.0f}–{np.percentile(r['ymax_hat'],75):.0f}]")
    print(f"  → Ymax dispara/instável quando não há teto real (esperado).")
    print(f"  R² médio (saturação)  : {r['sat_r2'].mean():.4f}")
    print("\n  LEITURA: sem teto real, o log-log recupera α bem; a saturação")
    print("  'inventa' um Ymax alto e instável. Os modelos CONCORDAM que não há")
    print("  saturação relevante (Ymax → grande).")

def summarize_SAT(r):
    print("\n" + "="*66)
    print(f"REGIME 2 — dados gerados por SATURAÇÃO  Y = Ymax·L/(Km+L)  (com teto)")
    print(f"  {len(r['ymax_hat'])} réplicas válidas | Ymax~U[{YMAX_LO},{YMAX_HI}], Km~U[{KM_LO},{KM_HI}]")
    print("="*66)
    ey = r["ymax_hat"] - r["ymax_true"]
    ek = r["km_hat"] - r["km_true"]
    print("\n[Estimador de saturação — o modelo CORRETO neste regime]")
    print(f"  viés médio de Ŷmax    : {ey.mean():+.2f}")
    print(f"  desvio-padrão de Ŷmax : {r['ymax_hat'].std():.2f}")
    print(f"  cobertura IC95% Ymax  : {100*r['ymax_cover'].mean():.1f}%  (alvo: 95%)")
    print(f"  viés médio de K̂m      : {ek.mean():+.2f}")
    print(f"  cobertura IC95% Km    : {100*r['km_cover'].mean():.1f}%  (alvo: 95%)")
    print(f"  R² médio (saturação)  : {r['sat_r2'].mean():.4f}")
    print("\n[Estimador log-log — modelo mal-especificado neste regime]")
    print(f"  α̂ médio (artefato)    : {r['alpha_hat'].mean():.3f}"
          f"  [dp {r['alpha_hat'].std():.3f}]")
    print(f"  R² médio (log-log)    : {r['alpha_r2'].mean():.4f}")
    print("\n  LEITURA: com teto real, a saturação recupera Ymax/Km; o α log-log")
    print("  vira um número enviesado (a potência tenta imitar um platô que não")
    print("  consegue). Os modelos DIVERGEM — sinal de que o teto importa.")

if __name__ == "__main__":
    print(f"Monte Carlo — {M} simulações por regime, {N_TEAMS} equipes/réplica")
    print("Ruído: lognormal multiplicativo σ =", NOISE_SIGMA)
    rCD = run_regime("CD")
    summarize_CD(rCD)
    rSAT = run_regime("SAT")
    summarize_SAT(rSAT)

    # salvar arrays para eventual figura
    np.savez("/home/claude/mc_results.npz",
             cd_alpha_true=rCD["alpha_true"], cd_alpha_hat=rCD["alpha_hat"],
             cd_ymax_hat=rCD["ymax_hat"],
             sat_ymax_true=rSAT["ymax_true"], sat_ymax_hat=rSAT["ymax_hat"],
             sat_km_true=rSAT["km_true"], sat_km_hat=rSAT["km_hat"],
             sat_alpha_hat=rSAT["alpha_hat"])
    print("\n[arrays salvos em mc_results.npz para figuras]")
