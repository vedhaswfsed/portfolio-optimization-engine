"""
============================================================
  FRONTIER.PY — Interactive Portfolio Optimization Engine
============================================================
  Author  : Built for personal use (BBA Finance)
  Requires: pip install yfinance numpy scipy matplotlib scikit-learn

  Usage:
      python portfolio_optimizer.py

  What it does:
    1. Fetches real historical price data from Yahoo Finance
    2. Computes expected returns and covariance (Ledoit-Wolf)
    3. Solves quadratic programming to trace the efficient frontier
    4. Finds the Max Sharpe and Min Variance portfolios
    5. Prints optimal weights + risk metrics
    6. Plots an interactive efficient frontier chart
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import TextBox, Button
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
#  CONFIGURATION  — edit these to change defaults
# ─────────────────────────────────────────────────────────────────

DEFAULT_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "WIPRO.NS",
]

START_DATE      = "2021-01-01"     # historical window start
END_DATE        = "2024-12-31"     # historical window end
RISK_FREE_RATE  = 0.065            # annualised RFR (use RBI repo rate for India)
N_FRONTIER_PTS  = 200              # points on the efficient frontier curve
MAX_WEIGHT      = 0.40             # max allocation per stock (40%)
MIN_WEIGHT      = 0.00             # 0 = long-only; set negative to allow shorting

# ─────────────────────────────────────────────────────────────────
#  STEP 1 — FETCH DATA
# ─────────────────────────────────────────────────────────────────

def fetch_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices and return daily log returns."""
    print(f"\n  Fetching data for: {', '.join(tickers)}")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    # yfinance returns MultiIndex when multiple tickers
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    prices.dropna(how="all", inplace=True)

    # Drop any ticker with too many missing values
    prices = prices.dropna(thresh=int(len(prices) * 0.8), axis=1)
    valid = list(prices.columns)
    if len(valid) < len(tickers):
        dropped = set(tickers) - set(valid)
        print(f"  ⚠  Dropped tickers with insufficient data: {dropped}")

    # Forward-fill small gaps, then drop remaining NaNs
    prices = prices.ffill().dropna()

    log_returns = np.log(prices / prices.shift(1)).dropna()
    print(f"  ✓  {len(log_returns)} trading days | {len(valid)} tickers\n")
    return log_returns, valid


# ─────────────────────────────────────────────────────────────────
#  STEP 2 — RETURN & RISK ESTIMATION
# ─────────────────────────────────────────────────────────────────

def estimate_parameters(log_returns: pd.DataFrame):
    """
    Returns:
        mu    — annualised expected returns (N,)
        cov   — annualised covariance matrix (N×N), shrinkage-adjusted
        tickers — list of ticker strings
    """
    tickers = list(log_returns.columns)
    n       = len(tickers)
    T       = len(log_returns)

    # Annualised mean returns
    mu = log_returns.mean().values * 252

    # Ledoit-Wolf shrinkage covariance  (more stable than raw sample cov)
    lw = LedoitWolf()
    lw.fit(log_returns.values)
    cov = lw.covariance_ * 252

    print("  Expected returns (annualised):")
    for t, r in zip(tickers, mu):
        print(f"    {t:<20} {r*100:+.2f}%")

    print("\n  Volatilities (annualised):")
    vols = np.sqrt(np.diag(cov))
    for t, v in zip(tickers, vols):
        print(f"    {t:<20} {v*100:.2f}%")

    return mu, cov, tickers


# ─────────────────────────────────────────────────────────────────
#  STEP 3 — OPTIMISATION ENGINE
# ─────────────────────────────────────────────────────────────────

def portfolio_stats(w, mu, cov):
    """Return (return, volatility, sharpe) for weight vector w."""
    ret  = float(w @ mu)
    vol  = float(np.sqrt(w @ cov @ w))
    sharpe = (ret - RISK_FREE_RATE) / vol if vol > 1e-9 else 0.0
    return ret, vol, sharpe


def min_variance_for_target(target_return, mu, cov, n):
    """Solve: min wTΣw  s.t.  wTμ = target, Σw=1, bounds."""
    w0 = np.ones(n) / n
    bounds = [(MIN_WEIGHT, MAX_WEIGHT)] * n
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1},
        {"type": "eq", "fun": lambda w: w @ mu - target_return},
    ]
    res = minimize(
        lambda w: w @ cov @ w,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    return res


def efficient_frontier(mu, cov):
    """Trace N_FRONTIER_PTS portfolios across feasible return range."""
    n = len(mu)

    # Find feasible return range
    # Min return = GMV portfolio return; max return = highest single asset
    # First find GMV
    gmv_res = minimize(
        lambda w: w @ cov @ w,
        np.ones(n) / n,
        method="SLSQP",
        bounds=[(MIN_WEIGHT, MAX_WEIGHT)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    min_ret = float(gmv_res.x @ mu)
    max_ret = float(mu.max()) * MAX_WEIGHT + float(np.sort(mu)[-2]) * (1 - MAX_WEIGHT)
    max_ret = min(max_ret, mu.max())

    targets = np.linspace(min_ret, max_ret * 0.98, N_FRONTIER_PTS)
    frontier_vols, frontier_rets, frontier_weights = [], [], []

    for target in targets:
        res = min_variance_for_target(target, mu, cov, n)
        if res.success:
            w = np.clip(res.x, 0, 1)
            w /= w.sum()
            v = float(np.sqrt(w @ cov @ w))
            r = float(w @ mu)
            frontier_vols.append(v)
            frontier_rets.append(r)
            frontier_weights.append(w)

    return np.array(frontier_vols), np.array(frontier_rets), frontier_weights


def max_sharpe_portfolio(mu, cov):
    """Find the tangency portfolio (maximum Sharpe ratio)."""
    n = len(mu)
    bounds = [(MIN_WEIGHT, MAX_WEIGHT)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

    def neg_sharpe(w):
        ret, vol, _ = portfolio_stats(w, mu, cov)
        return -(ret - RISK_FREE_RATE) / (vol + 1e-9)

    best_res, best_val = None, np.inf
    for _ in range(20):                            # multi-start for robustness
        w0 = np.random.dirichlet(np.ones(n))
        res = minimize(neg_sharpe, w0, method="SLSQP",
                       bounds=bounds, constraints=constraints,
                       options={"ftol": 1e-12, "maxiter": 1000})
        if res.success and res.fun < best_val:
            best_val = res.fun
            best_res = res

    w = np.clip(best_res.x, 0, 1)
    w /= w.sum()
    return w


def min_variance_portfolio(mu, cov):
    """Find the global minimum variance portfolio."""
    n = len(mu)
    bounds = [(MIN_WEIGHT, MAX_WEIGHT)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

    res = minimize(
        lambda w: w @ cov @ w,
        np.ones(n) / n,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w = np.clip(res.x, 0, 1)
    w /= w.sum()
    return w


# ─────────────────────────────────────────────────────────────────
#  STEP 4 — RISK METRICS
# ─────────────────────────────────────────────────────────────────

def compute_metrics(w, log_returns, mu, cov, tickers):
    """Compute Sharpe, Sortino, VaR, CVaR, max drawdown."""
    ret, vol, sharpe = portfolio_stats(w, mu, cov)

    # Portfolio daily returns
    port_daily = (log_returns.values @ w)

    # Sortino (downside deviation only)
    downside = port_daily[port_daily < 0]
    sortino_denom = np.std(downside) * np.sqrt(252) if len(downside) > 0 else 1e-9
    sortino = (ret - RISK_FREE_RATE) / sortino_denom

    # VaR and CVaR (95% confidence, 1-day)
    var_95  = np.percentile(port_daily, 5)
    cvar_95 = port_daily[port_daily <= var_95].mean()

    # Max drawdown on cumulative return
    cum = np.exp(np.cumsum(port_daily))
    running_max = np.maximum.accumulate(cum)
    drawdowns = (cum - running_max) / running_max
    max_dd = drawdowns.min()

    print("\n" + "─" * 50)
    print("  OPTIMAL PORTFOLIO METRICS (Max Sharpe)")
    print("─" * 50)
    print(f"  Annualised Return   : {ret*100:+.2f}%")
    print(f"  Annualised Volatility: {vol*100:.2f}%")
    print(f"  Sharpe Ratio        : {sharpe:.3f}")
    print(f"  Sortino Ratio       : {sortino:.3f}")
    print(f"  VaR (95%, 1-day)    : {var_95*100:.2f}%")
    print(f"  CVaR (95%, 1-day)   : {cvar_95*100:.2f}%")
    print(f"  Max Drawdown        : {max_dd*100:.2f}%")
    print("─" * 50)

    print("\n  WEIGHTS:")
    sorted_idx = np.argsort(w)[::-1]
    for i in sorted_idx:
        bar = "█" * int(w[i] * 40)
        print(f"    {tickers[i]:<20} {w[i]*100:6.2f}%  {bar}")

    return {
        "return": ret, "vol": vol, "sharpe": sharpe,
        "sortino": sortino, "var": var_95, "cvar": cvar_95, "max_dd": max_dd,
    }


# ─────────────────────────────────────────────────────────────────
#  STEP 5 — PLOTTING
# ─────────────────────────────────────────────────────────────────

COLORS = ["#6c63ff", "#ff6584", "#00d4aa", "#ffb830",
          "#56cfff", "#ff9956", "#c084fc", "#34d399",
          "#f472b6", "#60a5fa"]


def plot_frontier(
    frontier_vols, frontier_rets,
    ms_w, mv_w,
    mu, cov, tickers,
    log_returns,
):
    """Draw the full interactive efficient frontier figure."""

    fig = plt.figure(figsize=(16, 9), facecolor="#0a0a0f")
    fig.suptitle("FRONTIER — Portfolio Optimization Engine",
                 fontsize=16, color="white", fontweight="bold", y=0.98)

    # ── Layout ──────────────────────────────────────────────────
    gs = fig.add_gridspec(
        2, 3,
        left=0.06, right=0.97,
        top=0.93, bottom=0.10,
        hspace=0.40, wspace=0.35,
    )
    ax_main  = fig.add_subplot(gs[:, 0:2])   # frontier (left 2/3)
    ax_wt    = fig.add_subplot(gs[0, 2])     # weights bar chart
    ax_perf  = fig.add_subplot(gs[1, 2])     # cumulative performance

    # ── Efficient frontier ──────────────────────────────────────
    ax_main.set_facecolor("#0f0f18")
    ax_main.set_xlabel("Annualised Volatility (σ)", color="#888", fontsize=11)
    ax_main.set_ylabel("Annualised Return (μ)", color="#888", fontsize=11)
    ax_main.tick_params(colors="#555")
    for spine in ax_main.spines.values():
        spine.set_color("#1e1e2e")
    ax_main.grid(color="#1e1e2e", linewidth=0.5, linestyle="--", alpha=0.6)
    ax_main.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax_main.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))

    # Frontier line
    ax_main.plot(
        frontier_vols, frontier_rets,
        color="#6c63ff", linewidth=2.5, zorder=3, label="Efficient Frontier"
    )

    # Fill under frontier
    ax_main.fill_between(
        frontier_vols, frontier_rets,
        min(frontier_rets) - 0.02,
        alpha=0.08, color="#6c63ff"
    )

    # Individual asset scatter
    vols_ind = np.sqrt(np.diag(cov))
    for i, (t, r, v) in enumerate(zip(tickers, mu, vols_ind)):
        col = COLORS[i % len(COLORS)]
        ax_main.scatter(v, r, color=col, s=80, zorder=5, edgecolors="white", linewidth=0.5)
        ax_main.annotate(
            t.replace(".NS", ""), (v, r),
            xytext=(6, 4), textcoords="offset points",
            color=col, fontsize=8, fontweight="bold"
        )

    # Min Variance point
    mv_ret, mv_vol, mv_sh = portfolio_stats(mv_w, mu, cov)
    ax_main.scatter(mv_vol, mv_ret, color="#00d4aa", s=130, zorder=6,
                    marker="D", edgecolors="white", linewidth=1)
    ax_main.annotate(
        f"Min Var\n{mv_ret*100:.1f}% / {mv_vol*100:.1f}%",
        (mv_vol, mv_ret), xytext=(10, -18), textcoords="offset points",
        color="#00d4aa", fontsize=8,
        arrowprops=dict(arrowstyle="-", color="#00d4aa", lw=0.8)
    )

    # Max Sharpe point
    ms_ret, ms_vol, ms_sh = portfolio_stats(ms_w, mu, cov)
    ax_main.scatter(ms_vol, ms_ret, color="#ffb830", s=180, zorder=6,
                    marker="*", edgecolors="white", linewidth=0.8)
    ax_main.annotate(
        f"Max Sharpe ★\n{ms_ret*100:.1f}% / {ms_vol*100:.1f}%\nSharpe {ms_sh:.2f}",
        (ms_vol, ms_ret), xytext=(10, 10), textcoords="offset points",
        color="#ffb830", fontsize=8,
        arrowprops=dict(arrowstyle="-", color="#ffb830", lw=0.8)
    )

    # Capital Market Line
    x_cml = np.array([0, max(frontier_vols) * 1.1])
    y_cml = RISK_FREE_RATE + ms_sh * x_cml
    ax_main.plot(x_cml, y_cml, "--", color="#ffb830", alpha=0.35,
                 linewidth=1, label=f"Capital Market Line (Rf={RISK_FREE_RATE*100:.1f}%)")

    # Sharpe isolines (background)
    for sr in [0.5, 1.0, 1.5, 2.0]:
        x_iso = np.array([0, max(frontier_vols) * 1.2])
        y_iso = RISK_FREE_RATE + sr * x_iso
        ax_main.plot(x_iso, y_iso, "-", color="#ffffff", alpha=0.04, linewidth=0.8)

    ax_main.set_title("Efficient Frontier", color="white", fontsize=12, pad=8)
    legend = ax_main.legend(facecolor="#12121a", edgecolor="#2a2a3e",
                            labelcolor="white", fontsize=8)

    # Hover annotation
    annot = ax_main.annotate(
        "", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.4", fc="#12121a", ec="#2a2a3e", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#888"),
        color="white", fontsize=8, zorder=10
    )
    annot.set_visible(False)

    def on_hover(event):
        if event.inaxes != ax_main:
            return
        vis = annot.get_visible()
        if event.xdata is None or event.ydata is None:
            return
        dists = np.hypot(frontier_vols - event.xdata, frontier_rets - event.ydata)
        idx = np.argmin(dists)
        if dists[idx] < 0.005:
            fv, fr = frontier_vols[idx], frontier_rets[idx]
            sr = (fr - RISK_FREE_RATE) / (fv + 1e-9)
            annot.xy = (fv, fr)
            annot.set_text(
                f"σ = {fv*100:.1f}%\nμ = {fr*100:.1f}%\nSharpe = {sr:.2f}"
            )
            annot.set_visible(True)
            fig.canvas.draw_idle()
        elif vis:
            annot.set_visible(False)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_hover)

    # ── Weights bar chart ────────────────────────────────────────
    ax_wt.set_facecolor("#0f0f18")
    ax_wt.set_title("Max Sharpe — Weights", color="white", fontsize=10, pad=6)
    ax_wt.tick_params(colors="#666")
    for spine in ax_wt.spines.values():
        spine.set_color("#1e1e2e")
    ax_wt.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax_wt.grid(axis="x", color="#1e1e2e", linewidth=0.5)

    sorted_idx = np.argsort(ms_w)
    bar_labels = [tickers[i].replace(".NS", "") for i in sorted_idx]
    bar_vals   = ms_w[sorted_idx]
    bar_colors = [COLORS[i % len(COLORS)] for i in sorted_idx]
    bars = ax_wt.barh(bar_labels, bar_vals, color=bar_colors,
                      edgecolor="none", height=0.6)
    for bar, val in zip(bars, bar_vals):
        ax_wt.text(
            val + 0.003, bar.get_y() + bar.get_height() / 2,
            f"{val*100:.1f}%", va="center", ha="left",
            color="white", fontsize=8
        )
    ax_wt.set_xlim(0, MAX_WEIGHT * 1.3)
    ax_wt.set_yticklabels(bar_labels, color="white", fontsize=9)

    # ── Cumulative performance ────────────────────────────────────
    ax_perf.set_facecolor("#0f0f18")
    ax_perf.set_title("Portfolio vs Equal-Weight (backtest)", color="white", fontsize=10, pad=6)
    ax_perf.tick_params(colors="#666")
    for spine in ax_perf.spines.values():
        spine.set_color("#1e1e2e")
    ax_perf.grid(color="#1e1e2e", linewidth=0.5, linestyle="--", alpha=0.6)
    ax_perf.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{(v-1)*100:.0f}%"))

    # Max Sharpe cumulative return
    port_daily_ms = log_returns.values @ ms_w
    cum_ms = np.exp(np.cumsum(port_daily_ms))
    ax_perf.plot(cum_ms, color="#6c63ff", linewidth=1.5, label="Max Sharpe")
    ax_perf.fill_between(range(len(cum_ms)), 1, cum_ms,
                         where=cum_ms >= 1, alpha=0.1, color="#6c63ff")
    ax_perf.fill_between(range(len(cum_ms)), 1, cum_ms,
                         where=cum_ms < 1, alpha=0.1, color="#ff6584")

    # Equal weight benchmark
    eq_w = np.ones(len(tickers)) / len(tickers)
    port_daily_eq = log_returns.values @ eq_w
    cum_eq = np.exp(np.cumsum(port_daily_eq))
    ax_perf.plot(cum_eq, color="#444", linewidth=1, linestyle="--", label="Equal Weight")

    ax_perf.axhline(1, color="#333", linewidth=0.8, linestyle=":")
    final_ms = (cum_ms[-1] - 1) * 100
    final_eq = (cum_eq[-1] - 1) * 100
    col_ms = "#00d4aa" if final_ms >= 0 else "#ff6584"
    ax_perf.legend(facecolor="#12121a", edgecolor="#2a2a3e",
                   labelcolor="white", fontsize=8)
    ax_perf.text(0.98, 0.05, f"Max Sharpe: {final_ms:+.1f}%\nEql Weight: {final_eq:+.1f}%",
                 transform=ax_perf.transAxes, ha="right", va="bottom",
                 color=col_ms, fontsize=8,
                 bbox=dict(fc="#12121a", ec="#2a2a3e", boxstyle="round,pad=0.3"))

    # ── Bottom metrics strip ──────────────────────────────────────
    metrics_text = (
        f"Max Sharpe Portfolio  |  "
        f"Return: {ms_ret*100:.1f}%  |  "
        f"Vol: {ms_vol*100:.1f}%  |  "
        f"Sharpe: {ms_sh:.2f}  |  "
        f"Risk-Free Rate: {RISK_FREE_RATE*100:.1f}%  |  "
        f"Window: {START_DATE} → {END_DATE}"
    )
    fig.text(0.5, 0.02, metrics_text, ha="center", va="bottom",
             color="#555", fontsize=8)

    plt.savefig("efficient_frontier.png", dpi=150, bbox_inches="tight", facecolor="#0a0a0f")
    print("\n  Chart saved → efficient_frontier.png",)
    plt.show()


# ─────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────

def run(tickers=None):
    if tickers is None:
        tickers = DEFAULT_TICKERS

    print("=" * 50)
    print("  FRONTIER — Portfolio Optimization Engine")
    print("=" * 50)

    # 1. Data
    log_returns, valid_tickers = fetch_data(tickers, START_DATE, END_DATE)
    if len(valid_tickers) < 2:
        print("  ✗  Need at least 2 valid tickers. Exiting.")
        return

    # 2. Estimation
    mu, cov, valid_tickers = estimate_parameters(log_returns)

    # 3. Optimise
    print("\n  Running optimisation...")
    frontier_vols, frontier_rets, frontier_weights = efficient_frontier(mu, cov)
    ms_w = max_sharpe_portfolio(mu, cov)
    mv_w = min_variance_portfolio(mu, cov)
    print("  ✓  Frontier computed")

    # 4. Metrics
    _ = compute_metrics(ms_w, log_returns, mu, cov, valid_tickers)

    # 5. Plot
    print("\n  Opening chart...")
    plot_frontier(
        frontier_vols, frontier_rets,
        ms_w, mv_w,
        mu, cov, valid_tickers,
        log_returns,
    )


# ─────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog="portfolio_optimizer.py",
        description="FRONTIER — Portfolio Optimization Engine",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  # Basic — tickers only
  python portfolio_optimizer.py RELIANCE.NS TCS.NS HDFCBANK.NS INFY.NS WIPRO.NS

  # Your 16 stocks with custom flags
  python portfolio_optimizer.py NATIONALUM.NS DATAPATTNS.NS MAHABANK.NS \\
      HINDZINC.NS BEL.NS COALINDIA.NS CAMS.NS TATAGOLD.NS SUNPHARMA.NS \\
      HAL.NS JIOFIN.NS GLAND.NS MAZDOCK.NS CIPLA.NS ICICIBANK.NS MGL.NS \\
      --rfr 0.060 --max-weight 0.20

  # US stocks, tighter cap, longer window
  python portfolio_optimizer.py AAPL MSFT NVDA META GOOGL \\
      --rfr 0.053 --max-weight 0.30 --start 2019-01-01 --end 2024-12-31
        """,
    )

    parser.add_argument(
        "tickers",
        nargs="*",
        metavar="TICKER",
        help="Space-separated tickers (e.g. RELIANCE.NS TCS.NS). "
             "Leave blank to be prompted interactively.",
    )
    parser.add_argument(
        "--rfr",
        type=float,
        default=None,
        metavar="RATE",
        help="Annual risk-free rate as decimal (default: %(default)s).\n"
             "  India: ~0.065 (RBI repo)  |  US: ~0.053 (T-bill)",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=None,
        metavar="W",
        help="Max allocation per stock as decimal (default: 0.40).\n"
             "  Use 0.20 to cap each stock at 20%%.",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=None,
        metavar="W",
        help="Min allocation per stock (default: 0.00 = long-only).\n"
             "  Set e.g. -0.05 to allow limited short positions.",
    )
    parser.add_argument(
        "--frontier-pts",
        type=int,
        default=None,
        metavar="N",
        help="Number of points on the efficient frontier (default: 200).\n"
             "  More points = smoother curve but slower.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Start date for historical data (default: 2021-01-01).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="End date for historical data (default: 2024-12-31).",
    )

    args = parser.parse_args()

    # ── Apply CLI overrides to module-level config ──────────────
    if args.rfr         is not None: RISK_FREE_RATE  = args.rfr
    if args.max_weight  is not None: MAX_WEIGHT       = args.max_weight
    if args.min_weight  is not None: MIN_WEIGHT       = args.min_weight
    if args.frontier_pts is not None: N_FRONTIER_PTS  = args.frontier_pts
    if args.start       is not None: START_DATE       = args.start
    if args.end         is not None: END_DATE         = args.end

    # ── Resolve tickers ─────────────────────────────────────────
    if args.tickers:
        user_tickers = [t.upper() for t in args.tickers]
    else:
        print("\n  FRONTIER — Portfolio Optimization Engine")
        print("  ─────────────────────────────────────────")
        print(f"  Default tickers: {', '.join(DEFAULT_TICKERS)}")
        inp = input("  Enter tickers (space-separated) or press Enter for defaults: ").strip()
        user_tickers = [t.upper() for t in inp.split()] if inp else DEFAULT_TICKERS

    # ── Print active config ─────────────────────────────────────
    print(f"\n  Config → RFR: {RISK_FREE_RATE*100:.1f}%  |  "
          f"Max weight: {MAX_WEIGHT*100:.0f}%  |  "
          f"Min weight: {MIN_WEIGHT*100:.0f}%  |  "
          f"Frontier pts: {N_FRONTIER_PTS}  |  "
          f"Window: {START_DATE} → {END_DATE}")

    run(user_tickers)
