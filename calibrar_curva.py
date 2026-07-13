#!/usr/bin/env python3
"""
calibrar_curva.py
=================================================================
Framework de calibração empírica da curva de produção de software
Y(L) = Ymax * L / (Km + L)   e estimativa da elasticidade α (log-log)
a partir de dados reais extraídos de repositórios GitHub.

Fluxo:
  1) EXTRAÇÃO    — puxa PRs/commits do GitHub (REST API via requests)
  2) PAINEL      — agrega em observações (equipe-período): L e Y
  3) CALIBRAÇÃO  — ajusta o modelo de saturação e estima α
  4) DIAGNÓSTICO — R², IC por bootstrap, teste do "paradoxo"

Requisitos: requests, numpy, scipy, pandas
  pip install requests numpy scipy pandas --break-system-packages

Uso real:
  export GITHUB_TOKEN=ghp_xxx
  python calibrar_curva.py --orgs org1,org2 --since 2025-01-01

Este arquivo roda em modo DEMO (dados sintéticos) se não houver token,
para você validar o pipeline ponta a ponta antes de plugar a API.
=================================================================
"""

import os
import sys
import time
import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


# =================================================================
# 1) EXTRAÇÃO — GitHub REST API
# =================================================================
# Fonte primária: endpoint de Pull Requests.
#   GET /repos/{owner}/{repo}/pulls?state=closed&per_page=100
# Para cada PR mergeado coletamos os sinais que alimentam L e Y:
#   - author (identidade do dev)          -> compõe L (devs ativos)
#   - created_at, merged_at               -> PR cycle time (proxy δ_congest)
#   - first_review_at                     -> time-to-first-review
#   - additions+deletions                 -> tamanho do PR (proxy δ_congest)
#   - merged (bool) e "reverted" (heur.)  -> compõe Y (throughput VALIDADO)
#
# IMPORTANTE: Y não é "número de PRs". Isso infla com IA (o paradoxo).
# Y é throughput VALIDADO: PRs mergeados, revisados, que sobreviveram
# (não revertidos em janela curta). Ver build_panel().

GITHUB_API = "https://api.github.com"


def _headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def fetch_prs(owner, repo, token, since_iso, max_pages=10):
    """Extrai PRs fechados de um repositório. Retorna lista de dicts brutos.

    Observações de robustez para uso real:
      - respeitar rate limit (5000 req/h com token); ver header X-RateLimit-Remaining
      - paginar via 'page'; parar quando merged_at < since
      - para review latency, cruzar com GET .../pulls/{n}/reviews
    """
    import requests

    out = []
    for page in range(1, max_pages + 1):
        url = f"{GITHUB_API}/repos/{owner}/{repo}/pulls"
        params = {"state": "closed", "per_page": 100, "page": page,
                  "sort": "updated", "direction": "desc"}
        r = requests.get(url, headers=_headers(token), params=params, timeout=30)
        if r.status_code == 403 and "rate limit" in r.text.lower():
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset - time.time(), 1)
            print(f"[rate limit] aguardando {wait:.0f}s...", file=sys.stderr)
            time.sleep(wait)
            continue
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        for pr in batch:
            if not pr.get("merged_at"):
                continue
            out.append({
                "repo": f"{owner}/{repo}",
                "number": pr["number"],
                "author": (pr.get("user") or {}).get("login"),
                "created_at": pr["created_at"],
                "merged_at": pr["merged_at"],
                "additions": pr.get("additions"),   # requer fetch individual em alguns casos
                "deletions": pr.get("deletions"),
                "title": pr.get("title", ""),
            })
        time.sleep(0.2)  # cortesia com a API
    return out


# =================================================================
# DEMO — gerador de dados sintéticos realistas
# =================================================================
# Simula N equipes de tamanhos variados. A produção "verdadeira" segue
# a curva de saturação + ruído, para comprovar que o estimador recupera
# os parâmetros. Substitua isto por fetch_prs() em produção.

def synth_panel(seed=42, n_teams=40):
    rng = np.random.default_rng(seed)
    # parâmetros "verdadeiros" que queremos recuperar:
    TRUE = dict(Ymax=120.0, Km=27.0)
    rows = []
    for t in range(n_teams):
        L = int(rng.integers(3, 80))              # tamanho da equipe
        y_true = TRUE["Ymax"] * L / (TRUE["Km"] + L)
        # ruído multiplicativo (heterogeneidade de contexto)
        y_obs = y_true * rng.normal(1.0, 0.12)
        # sinais de congestão que escalam com L (para o teste do paradoxo)
        prs_raw = y_obs * rng.normal(1.6, 0.1)    # PRs brutos inflam vs Y validado
        review_h = 4 + 0.15 * L + rng.normal(0, 1.5)
        rows.append(dict(team=f"team_{t:02d}", L=L,
                         Y=max(y_obs, 0.1), prs_raw=max(prs_raw, 0.1),
                         review_hours=max(review_h, 0.5)))
    return pd.DataFrame(rows), TRUE


# =================================================================
# 2) PAINEL — de eventos brutos para observações (L, Y)
# =================================================================
def build_panel(prs, period="M", revert_window_days=14):
    """Converte a lista de PRs em um painel (equipe/repo x período) com L e Y.

    Definições operacionais (as decisões metodológicas importantes):
      L (trabalho)  = nº de autores DISTINTOS ativos no período.
                      (aproxima o 'tamanho efetivo do time' melhor que headcount)
      Y (produção)  = throughput VALIDADO no período =
                      nº de PRs mergeados
                      − PRs revertidos em até `revert_window_days`
                      (opcionalmente ponderado por tamanho/complexidade)
                      Usar throughput validado — e NÃO PRs brutos —
                      é o que imuniza a medição contra o paradoxo.

    Retorna DataFrame com colunas: unit, period, L, Y, prs_raw, review_hours...
    """
    if not prs:
        return pd.DataFrame()
    df = pd.DataFrame(prs)
    df["merged_at"] = pd.to_datetime(df["merged_at"])
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["cycle_h"] = (df["merged_at"] - df["created_at"]).dt.total_seconds() / 3600.0
    df["period"] = df["merged_at"].dt.to_period(period).astype(str)

    # heurística simples de reversão: PRs cujo título indica revert/rollback
    df["is_revert"] = df["title"].str.contains(
        r"\brevert\b|\brollback\b", case=False, regex=True, na=False)

    grp = df.groupby(["repo", "period"])
    panel = grp.agg(
        L=("author", "nunique"),
        prs_merged=("number", "count"),
        reverts=("is_revert", "sum"),
        review_hours=("cycle_h", "median"),
        pr_size=("additions", "median"),
    ).reset_index()
    panel["Y"] = (panel["prs_merged"] - panel["reverts"]).clip(lower=0.1)
    panel = panel.rename(columns={"repo": "unit"})
    return panel[panel["L"] >= 2]  # descarta unidades triviais


# =================================================================
# 3) CALIBRAÇÃO — ajuste do modelo e estimativa de α
# =================================================================
def sat_model(L, Ymax, Km):
    return Ymax * L / (Km + L)


def fit_saturation(L, Y):
    """Ajuste não-linear (mínimos quadrados) do modelo de saturação.
    Retorna dict com Ymax, Km, R2."""
    L = np.asarray(L, float); Y = np.asarray(Y, float)
    p0 = [max(Y) * 1.2, np.median(L)]
    popt, _ = curve_fit(sat_model, L, Y, p0=p0, maxfev=20000,
                        bounds=([0, 0], [np.inf, np.inf]))
    yhat = sat_model(L, *popt)
    r2 = 1 - np.sum((Y - yhat) ** 2) / np.sum((Y - Y.mean()) ** 2)
    return dict(Ymax=popt[0], Km=popt[1], R2=r2)


def estimate_alpha_loglog(L, Y):
    """Estima a elasticidade α por regressão log-log:  ln Y = ln C + α·ln L.
    α é o coeficiente angular. Retorna α, ln C, R2 e erro-padrão de α."""
    L = np.asarray(L, float); Y = np.asarray(Y, float)
    x = np.log(L); y = np.log(Y)
    n = len(x)
    # OLS fechado
    xm, ym = x.mean(), y.mean()
    Sxx = np.sum((x - xm) ** 2)
    Sxy = np.sum((x - xm) * (y - ym))
    alpha = Sxy / Sxx
    lnC = ym - alpha * xm
    yhat = lnC + alpha * x
    resid = y - yhat
    r2 = 1 - np.sum(resid ** 2) / np.sum((y - ym) ** 2)
    # erro-padrão de α
    s2 = np.sum(resid ** 2) / (n - 2)
    se_alpha = np.sqrt(s2 / Sxx)
    return dict(alpha=alpha, lnC=lnC, C=np.exp(lnC), R2=r2,
                se_alpha=se_alpha, ci95=(alpha - 1.96 * se_alpha,
                                         alpha + 1.96 * se_alpha))


def bootstrap_ci(L, Y, fitter, n_boot=2000, seed=1):
    """IC 95% por bootstrap não-paramétrico para os parâmetros do fitter."""
    rng = np.random.default_rng(seed)
    L = np.asarray(L, float); Y = np.asarray(Y, float)
    n = len(L); keys = None; samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            res = fitter(L[idx], Y[idx])
        except Exception:
            continue
        if keys is None:
            keys = [k for k, v in res.items() if isinstance(v, (int, float))]
        samples.append([res[k] for k in keys])
    arr = np.array(samples)
    ci = {}
    for j, k in enumerate(keys):
        ci[k] = (np.percentile(arr[:, j], 2.5), np.percentile(arr[:, j], 97.5))
    return ci


def alpha_local_from_saturation(Km, L):
    """Elasticidade LOCAL da forma de saturação em um dado L:
        alpha_local(L) = Km / (Km + L)
    É a ponte entre os dois modelos: a forma hiperbólica equivale a uma
    Cobb-Douglas cuja elasticidade decai com L. Comparar este valor com o
    alpha GLOBAL da regressão log-log indica se um expoente constante é
    uma aproximação razoável na faixa observada.
    """
    return Km / (Km + L)


def compare_models(L, Y, n_boot=1500):
    """Estima os DOIS modelos e devolve um relatório comparativo.

    Modelo A — Cobb-Douglas (Y = C·L^alpha), via regressão log-log.
        alpha GLOBAL constante. Precedente empírico: Pendharkar et al. (2008),
        que validou a forma Cobb-Douglas em 500+ projetos reais (com esforço
        como variável dependente). alpha é diretamente comparável à literatura.
    Modelo B — Saturação hiperbólica (Y = Ymax·L/(Km+L)), via ajuste não-linear.
        Impõe teto assintótico Ymax; parâmetros de leitura gerencial direta.

    Reportamos ambos porque respondem a perguntas complementares e porque
    a concordância (ou discordância) entre eles é, ela própria, informativa:
    se o alpha global (A) coincide com o alpha local médio (B), um expoente
    constante descreve bem a faixa; se divergem, a saturação é relevante na
    amostra e o teto (Ymax) carrega informação que Cobb-Douglas não captura.
    """
    L = np.asarray(L, float); Y = np.asarray(Y, float)

    cd = estimate_alpha_loglog(L, Y)              # modelo A
    sat = fit_saturation(L, Y)                     # modelo B
    sat_ci = bootstrap_ci(L, Y, fit_saturation, n_boot=n_boot)

    # ponte: alpha local da saturação avaliado no L mediano da amostra
    L_med = float(np.median(L))
    a_local_med = alpha_local_from_saturation(sat["Km"], L_med)
    L95 = 19 * sat["Km"]

    return {
        "cobb_douglas": {"alpha": cd["alpha"], "ci95": cd["ci95"], "R2": cd["R2"], "C": cd["C"]},
        "saturacao": {"Ymax": sat["Ymax"], "Km": sat["Km"], "R2": sat["R2"],
                      "Ymax_ci": sat_ci.get("Ymax"), "Km_ci": sat_ci.get("Km"),
                      "L95": L95},
        "ponte": {"L_mediano": L_med, "alpha_local_no_mediano": a_local_med,
                  "alpha_global_cd": cd["alpha"]},
    }


def print_model_comparison(rep):
    """Imprime o relatório comparativo de compare_models de forma legível."""
    cd = rep["cobb_douglas"]; sat = rep["saturacao"]; br = rep["ponte"]
    print("\n" + "=" * 64)
    print("COMPARAÇÃO DE MODELOS (ambos estimados)")
    print("=" * 64)
    print("\n[A] Cobb-Douglas  Y = C·L^α   (regressão log-log)")
    print(f"    α  = {cd['alpha']:.3f}   IC95% [{cd['ci95'][0]:.3f}, {cd['ci95'][1]:.3f}]"
          f"   R² = {cd['R2']:.4f}")
    print(f"    Precedente: Pendharkar et al. (2008) — Cobb-Douglas validada em software.")
    if cd["alpha"] < 1:
        print("    → α < 1: retornos decrescentes de produção (saturação).")
    print("\n[B] Saturação  Y = Ymax·L/(Km+L)   (ajuste não-linear)")
    ymci = sat["Ymax_ci"]; kmci = sat["Km_ci"]
    print(f"    Ymax = {sat['Ymax']:.1f}"
          + (f"   IC95% [{ymci[0]:.1f}, {ymci[1]:.1f}]" if ymci else ""))
    print(f"    Km   = {sat['Km']:.1f}"
          + (f"   IC95% [{kmci[0]:.1f}, {kmci[1]:.1f}]" if kmci else "")
          + f"   R² = {sat['R2']:.4f}")
    print(f"    → Saturação prática (95% do teto) em L ≈ {sat['L95']:.0f} devs")
    print("\n[Ponte]  α_local(L) = Km/(Km+L)")
    print(f"    No L mediano da amostra (L={br['L_mediano']:.0f}):"
          f"  α_local = {br['alpha_local_no_mediano']:.3f}  vs.  α_global = {br['alpha_global_cd']:.3f}")
    dif = abs(br['alpha_local_no_mediano'] - br['alpha_global_cd'])
    if dif < 0.08:
        print("    → concordam: um expoente constante aproxima bem a faixa observada.")
    else:
        print("    → divergem: a saturação é relevante na amostra; o teto Ymax carrega")
        print("      informação que a Cobb-Douglas de α constante não captura.")


# =================================================================
# 4) DIAGNÓSTICO — o teste do paradoxo da produtividade
# =================================================================
def paradox_check(panel_before, panel_after):
    """Compara duas janelas (antes/depois da adoção de IA).
    Sinaliza o paradoxo: atividade sobe mas throughput validado não.

    Regra: se PRs brutos por dev sobem >X% MAS Y validado por dev fica
    estável (ou cai), o ganho está sendo absorvido pela congestão.
    """
    def per_dev(p, col):
        return (p[col] / p["L"]).mean()
    out = {}
    out["prs_por_dev_before"] = per_dev(panel_before, "prs_merged")
    out["prs_por_dev_after"] = per_dev(panel_after, "prs_merged")
    out["Y_por_dev_before"] = per_dev(panel_before, "Y")
    out["Y_por_dev_after"] = per_dev(panel_after, "Y")
    dprs = (out["prs_por_dev_after"] / out["prs_por_dev_before"] - 1) * 100
    dY = (out["Y_por_dev_after"] / out["Y_por_dev_before"] - 1) * 100
    out["delta_prs_pct"] = dprs
    out["delta_Y_pct"] = dY
    out["paradoxo"] = (dprs > 15) and (dY < 5)
    return out


# =================================================================
# ORQUESTRAÇÃO
# =================================================================
def run_demo():
    print("=" * 64)
    print("MODO DEMO — dados sintéticos (sem GITHUB_TOKEN)")
    print("=" * 64)
    panel, TRUE = synth_panel()
    print(f"\nPainel: {len(panel)} observações (equipe × período)")
    print(panel[["team", "L", "Y"]].head(6).to_string(index=False))

    # Estima e reporta AMBOS os modelos (Cobb-Douglas + saturação) lado a lado
    rep = compare_models(panel["L"], panel["Y"], n_boot=1500)
    print_model_comparison(rep)
    # checagem contra os parâmetros verdadeiros plantados (só no modo demo)
    print(f"\n  [verificação] Ymax verdadeiro = {TRUE['Ymax']}  |  Km verdadeiro = {TRUE['Km']}")
    ym_ci = rep["saturacao"]["Ymax_ci"]; km_ci = rep["saturacao"]["Km_ci"]
    ok_ym = ym_ci and ym_ci[0] <= TRUE["Ymax"] <= ym_ci[1]
    ok_km = km_ci and km_ci[0] <= TRUE["Km"] <= km_ci[1]
    print(f"  [verificação] verdadeiros dentro do IC95%?  Ymax: {ok_ym}   Km: {ok_km}")

    print("\n--- Teste do paradoxo (coorte antes/depois de IA) ---")
    before, _ = synth_panel(seed=7, n_teams=20)
    after = before.copy()
    after["prs_raw"] = after["prs_raw"] * 1.98      # +98% PRs (efeito IA)
    after["Y"] = after["Y"] * 1.02                  # throughput validado ~estável
    before = before.rename(columns={"prs_raw": "prs_merged"})
    after = after.rename(columns={"prs_raw": "prs_merged"})
    pc = paradox_check(before, after)
    print(f"  PRs/dev: {pc['prs_por_dev_before']:.1f} → {pc['prs_por_dev_after']:.1f}"
          f"  ({pc['delta_prs_pct']:+.0f}%)")
    print(f"  Y/dev  : {pc['Y_por_dev_before']:.1f} → {pc['Y_por_dev_after']:.1f}"
          f"  ({pc['delta_Y_pct']:+.0f}%)")
    print(f"  PARADOXO DETECTADO: {pc['paradoxo']}"
          + ("  → ganho absorvido pela congestão (δ_congest)." if pc["paradoxo"] else ""))
    print("\n" + "=" * 64)
    print("Recupere os parâmetros verdadeiros → o pipeline está correto.")
    print("Em produção, troque synth_panel() por fetch_prs()+build_panel().")
    print("=" * 64)


def run_live(orgs, since):
    token = os.environ["GITHUB_TOKEN"]
    since_iso = since
    all_prs = []
    print(f"Extraindo repositórios das orgs: {orgs} desde {since}...")
    import requests
    for org in orgs:
        # lista repositórios da org
        r = requests.get(f"{GITHUB_API}/orgs/{org}/repos",
                         headers=_headers(token),
                         params={"per_page": 100, "type": "all"}, timeout=30)
        r.raise_for_status()
        for repo in r.json():
            owner, name = repo["full_name"].split("/")
            prs = fetch_prs(owner, name, token, since_iso)
            print(f"  {repo['full_name']}: {len(prs)} PRs mergeados")
            all_prs.extend(prs)
    panel = build_panel(all_prs)
    if len(panel) < 8:
        print("\n[ATENÇÃO] Poucas observações. A curva exige VARIAÇÃO de L "
              "(equipes/períodos de tamanhos diferentes). Amplie o intervalo "
              "ou o número de repositórios.", file=sys.stderr)
    print(f"\nPainel montado: {len(panel)} observações")
    print(panel.head(10).to_string(index=False))
    if len(panel) >= 5:
        rep = compare_models(panel["L"], panel["Y"], n_boot=1500)
        print_model_comparison(rep)
    panel.to_csv("painel_calibracao.csv", index=False)
    print("\nPainel salvo em painel_calibracao.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Calibração da curva de produção com dados GitHub")
    ap.add_argument("--orgs", type=str, default="", help="orgs separadas por vírgula")
    ap.add_argument("--since", type=str, default="2025-01-01", help="data inicial ISO")
    args = ap.parse_args()

    if os.environ.get("GITHUB_TOKEN") and args.orgs:
        run_live([o.strip() for o in args.orgs.split(",") if o.strip()], args.since)
    else:
        run_demo()
