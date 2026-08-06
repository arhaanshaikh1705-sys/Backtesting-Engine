"""Plots consumed by the notebooks and embedded in the README. No unit
tests here (matches the sibling options-pricer project's convention) -
these are validated visually, by inspecting the saved PNGs.
"""

import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curve(strategy_equity, benchmark_equity, is_oos_boundary=None,
                       title="Strategy vs. Buy & Hold", save_path=None):
    """Plot two equity curves on the same axes.

    Parameters
    ----------
    strategy_equity, benchmark_equity : pd.Series
    is_oos_boundary : pd.Timestamp or str, optional
        If given, draws a vertical line marking the in-sample /
        out-of-sample split.
    title : str
    save_path : str, optional
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(strategy_equity.index, strategy_equity.values, label="Strategy", linewidth=1.5)
    ax.plot(benchmark_equity.index, benchmark_equity.values, label="Buy & Hold", linewidth=1.5, alpha=0.8)

    if is_oos_boundary is not None:
        ax.axvline(pd.Timestamp(is_oos_boundary), color="grey", linestyle="--", linewidth=1)
        ax.text(pd.Timestamp(is_oos_boundary), ax.get_ylim()[1], " out-of-sample →",
                va="top", ha="left", fontsize=8, color="grey")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_drawdown(equity, title="Drawdown", save_path=None):
    """Plot the running drawdown of an equity curve.

    Parameters
    ----------
    equity : pd.Series
    title : str
    save_path : str, optional
    """
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0

    fig, ax = plt.subplots(figsize=(11, 3))
    ax.fill_between(drawdown.index, drawdown.values, 0, color="firebrick", alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_is_oos_comparison(is_summary, oos_summary, title="In-Sample vs. Out-of-Sample", save_path=None):
    """Grouped bar chart comparing key metrics across in-sample and
    out-of-sample periods, strategy column only.

    Parameters
    ----------
    is_summary, oos_summary : pd.DataFrame
        `metrics.performance_summary` outputs (uses the "Strategy" column).
    title : str
    save_path : str, optional
    """
    rows = ["Annualized Return", "Sharpe Ratio", "Max Drawdown"]
    is_values = [is_summary.loc[r, "Strategy"] for r in rows]
    oos_values = [oos_summary.loc[r, "Strategy"] for r in rows]

    x = range(len(rows))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([i - width / 2 for i in x], is_values, width, label="In-Sample")
    ax.bar([i + width / 2 for i in x], oos_values, width, label="Out-of-Sample")
    ax.set_xticks(list(x))
    ax.set_xticklabels(rows)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_sensitivity_heatmap(sensitivity_df, value_col="Sharpe Ratio", title=None, save_path=None):
    """Heatmap of a metric across (fast_window, slow_window) parameter pairs.

    Parameters
    ----------
    sensitivity_df : pd.DataFrame
        Columns: fast_window, slow_window, and `value_col`.
    value_col : str
    title : str, optional
    save_path : str, optional
    """
    pivot = sensitivity_df.pivot(index="slow_window", columns="fast_window", values=value_col)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("fast_window")
    ax.set_ylabel("slow_window")
    ax.set_title(title or value_col)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if val == val:  # not NaN
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, label=value_col)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
