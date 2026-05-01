from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PLOT_DIR = Path("results")


def _prepare_summary(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    summary = df.groupby(["scenario", "scheme"], as_index=False)[metric].mean()
    pivot = summary.pivot(index="scenario", columns="scheme", values=metric)
    return pivot


def plot_metric(df: pd.DataFrame, metric: str, ylabel: str, filename: str) -> Path:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    pivot = _prepare_summary(df, metric)

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Scenario")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()

    out = PLOT_DIR / filename
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_doppler_by_scenario(df: pd.DataFrame) -> Path:
    """
    Plot effective Doppler used by BB84, averaged by scenario and scheme.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    pivot = _prepare_summary(df, "effective_doppler_hz")

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Effective Doppler (Hz)")
    ax.set_xlabel("Scenario")
    ax.set_title("Effective Doppler Used by BB84")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()

    out = PLOT_DIR / "effective_doppler_by_scenario.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_peak_doppler(df: pd.DataFrame) -> Path:
    """
    Plot peak path Doppler across scenarios and schemes.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    pivot = _prepare_summary(df, "path_doppler_hz_peak")

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Peak Path Doppler (Hz)")
    ax.set_xlabel("Scenario")
    ax.set_title("Peak Path Doppler")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()

    out = PLOT_DIR / "peak_doppler_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_total_doppler(df: pd.DataFrame) -> Path:
    """
    Plot total path Doppler across scenarios and schemes.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    pivot = _prepare_summary(df, "path_doppler_hz_total")

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Total Path Doppler (Hz)")
    ax.set_xlabel("Scenario")
    ax.set_title("Total Path Doppler")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()

    out = PLOT_DIR / "total_doppler_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_qber_vs_doppler(df: pd.DataFrame) -> Path:
    """
    Scatter plot of QBER versus effective Doppler.
    Only meaningful for QKD-based schemes.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    qkd_df = df[df["scheme"] != "PQC-only"].copy()

    plt.figure(figsize=(9, 5))
    for scheme, group in qkd_df.groupby("scheme"):
        plt.scatter(group["effective_doppler_hz"], group["qber"], alpha=0.7, label=scheme)

    plt.xlabel("Effective Doppler (Hz)")
    plt.ylabel("QBER")
    plt.title("QBER vs Effective Doppler")
    plt.legend()
    plt.tight_layout()

    out = PLOT_DIR / "qber_vs_doppler.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_keyrate_vs_doppler(df: pd.DataFrame) -> Path:
    """
    Scatter plot of secure key rate versus effective Doppler.
    Only meaningful for QKD-based schemes.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    qkd_df = df[df["scheme"] != "PQC-only"].copy()

    plt.figure(figsize=(9, 5))
    for scheme, group in qkd_df.groupby("scheme"):
        plt.scatter(group["effective_doppler_hz"], group["key_rate_bps"], alpha=0.7, label=scheme)

    plt.xlabel("Effective Doppler (Hz)")
    plt.ylabel("Key Rate (bps)")
    plt.title("Key Rate vs Effective Doppler")
    plt.legend()
    plt.tight_layout()

    out = PLOT_DIR / "keyrate_vs_doppler.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_latency_vs_doppler(df: pd.DataFrame) -> Path:
    """
    Scatter plot of session latency versus effective Doppler.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    for scheme, group in df.groupby("scheme"):
        plt.scatter(group["effective_doppler_hz"], group["session_latency_ms"], alpha=0.7, label=scheme)

    plt.xlabel("Effective Doppler (Hz)")
    plt.ylabel("Session Latency (ms)")
    plt.title("Session Latency vs Effective Doppler")
    plt.legend()
    plt.tight_layout()

    out = PLOT_DIR / "latency_vs_doppler.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_radial_velocity(df: pd.DataFrame) -> Path:
    """
    Bar plot of average radial velocity by scenario and scheme.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    pivot = _prepare_summary(df, "path_avg_radial_velocity_mps")

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Average Radial Velocity (m/s)")
    ax.set_xlabel("Scenario")
    ax.set_title("Average Path Radial Velocity")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()

    out = PLOT_DIR / "radial_velocity_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def plot_elevation(df: pd.DataFrame) -> Path:
    """
    Bar plot of average path elevation angle by scenario and scheme.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    pivot = _prepare_summary(df, "path_avg_elevation_deg")

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Average Elevation (deg)")
    ax.set_xlabel("Scenario")
    ax.set_title("Average Path Elevation")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()

    out = PLOT_DIR / "elevation_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def generate_all_plots(df: pd.DataFrame) -> list[Path]:
    files = []

    # Existing comparison plots
    files.append(plot_metric(df, "session_latency_ms", "Latency (ms)", "latency_comparison.png"))
    files.append(plot_metric(df, "secure_throughput_mbps", "Throughput (Mbps)", "throughput_comparison.png"))
    files.append(plot_metric(df, "key_rate_bps", "Key Rate (bps)", "keyrate_comparison.png"))
    files.append(plot_metric(df, "composite_score", "Composite Score", "composite_score.png"))

    # New physical Doppler plots
    files.append(plot_doppler_by_scenario(df))
    files.append(plot_peak_doppler(df))
    files.append(plot_total_doppler(df))
    files.append(plot_qber_vs_doppler(df))
    files.append(plot_keyrate_vs_doppler(df))
    files.append(plot_latency_vs_doppler(df))
    files.append(plot_radial_velocity(df))
    files.append(plot_elevation(df))

    return files