"""Matplotlib and Seaborn visualization suite saving charts to results/plots/."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

from ..config import PLOTS_DIR, RESULTS_DIR

os.environ.setdefault("MPLCONFIGDIR", str(RESULTS_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for reliable headless chart generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def plot_booking_curves(snapshots_df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path:
    """1. Plot cumulative booking curves over days_left by cabin."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "01_booking_curves.png"

    curve_df = (
        snapshots_df.groupby(["cabin", "days_left"], as_index=False)["cumulative_bookings"]
        .mean()
        .sort_values("days_left", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(
        data=curve_df,
        x="days_left",
        y="cumulative_bookings",
        hue="cabin",
        marker="o",
        linewidth=2.2,
        ax=ax,
    )
    ax.invert_xaxis()
    ax.set_title("Average Cabin Booking Curves Across Lead Time (Days Left)")
    ax.set_xlabel("Days Left Before Departure")
    ax.set_ylabel("Mean Cumulative Bookings per Fare Class")
    ax.legend(title="Cabin Class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_booking_pace_heatmap(route_pace_matrix: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path:
    """2. Plot booking-pace heatmap across routes and days_left."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "02_booking_pace_heatmap.png"

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(
        route_pace_matrix.round(1),
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Route-Wise Historical Booking Pace Heatmap (Mean Cumulative Bookings)")
    ax.set_xlabel("Days Left Before Departure")
    ax.set_ylabel("Route")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_booking_triangle_heatmap(booking_triangle: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path:
    """3. Plot departure-date x days_left booking triangle heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "03_booking_triangle_heatmap.png"

    # Keep top 14 departure dates for crisp readability
    sub_tri = booking_triangle.head(14)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(
        sub_tri,
        cmap="magma_r",
        linewidths=0.3,
        cbar_kws={"label": "Cumulative Bookings"},
        ax=ax,
    )
    ax.set_title("Airline Booking-Pace Triangle (Departure Date vs. Days Left)")
    ax.set_xlabel("Days Left Before Departure")
    ax.set_ylabel("Departure Date")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_price_elasticity_surface(elasticity_grid: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path:
    """4. Plot price elasticity surface (heatmap + trajectory) across cabins and days_left."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "04_price_elasticity_surface.png"

    pivot = elasticity_grid.pivot(index="cabin", columns="days_left", values="price_elasticity")
    pivot = pivot[sorted(pivot.columns, reverse=True)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=-1.0,
        ax=axes[0],
    )
    axes[0].set_title("Price Elasticity Surface (Cabin x Days Left)")
    axes[0].set_xlabel("Days Left Before Departure")
    axes[0].set_ylabel("Cabin")

    for cabin, grp in elasticity_grid.groupby("cabin"):
        grp_sorted = grp.sort_values("days_left", ascending=False)
        axes[1].plot(grp_sorted["days_left"], grp_sorted["price_elasticity"], marker="o", label=cabin)
        axes[1].fill_between(
            grp_sorted["days_left"],
            grp_sorted["ci_lower_95"],
            grp_sorted["ci_upper_95"],
            alpha=0.18,
        )
    axes[1].invert_xaxis()
    axes[1].axhline(-1.0, color="gray", linestyle="--", linewidth=1, label="Unit Elastic (-1.0)")
    axes[1].set_title("Elasticity Over Booking Horizon (with 95% CI)")
    axes[1].set_xlabel("Days Left Before Departure")
    axes[1].set_ylabel("Price Elasticity")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dynamic_price_vs_days_left(
    snapshots_df: pd.DataFrame,
    sim_summary_df: Optional[pd.DataFrame] = None,
    output_dir: Path = PLOTS_DIR,
) -> Path:
    """5. Plot dynamic ticket fare & simulated suggested price against days_left."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "05_dynamic_price_vs_days_left.png"

    agg = (
        snapshots_df.groupby(["cabin", "days_left"], as_index=False)["fare"]
        .mean()
        .sort_values("days_left", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(data=agg, x="days_left", y="fare", hue="cabin", marker="s", linewidth=2.2, ax=ax)

    if sim_summary_df is not None and not sim_summary_df.empty and "days_left" in sim_summary_df.columns:
        sim_line = (
            sim_summary_df.groupby("days_left", as_index=False)["suggested_price"]
            .mean()
            .sort_values("days_left", ascending=False)
        )
        ax.plot(
            sim_line["days_left"],
            sim_line["suggested_price"],
            color="black",
            linestyle="--",
            marker="^",
            linewidth=2,
            label="Simulator Mean Suggested Price",
        )

    ax.invert_xaxis()
    ax.set_title("Dynamic Fare Trajectory vs. Days Left Before Departure")
    ax.set_xlabel("Days Left Before Departure")
    ax.set_ylabel("Fare (INR)")
    ax.legend(title="Cabin / Series")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_revenue_comparison(
    emsr_summary_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    output_dir: Path = PLOTS_DIR,
) -> Path:
    """6. Plot revenue comparison across routes (static baseline vs dynamic simulated)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "06_revenue_comparison.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    if not emsr_summary_df.empty:
        route_rev = (
            emsr_summary_df.groupby("route", as_index=False)["expected_revenue"]
            .sum()
            .sort_values("expected_revenue", ascending=False)
        )
        sns.barplot(data=route_rev, x="route", y="expected_revenue", hue="route", legend=False, ax=axes[0])
        axes[0].set_title("EMSR-b Expected Revenue by Route")
        axes[0].set_xlabel("Route")
        axes[0].set_ylabel("Total Expected Revenue (INR)")
        axes[0].tick_params(axis="x", rotation=20)

    if not sim_df.empty:
        comp_df = sim_df.groupby("asset_type", as_index=False)[
            ["baseline_expected_revenue", "dynamic_expected_revenue"]
        ].sum()
        melted = comp_df.melt(
            id_vars="asset_type",
            value_vars=["baseline_expected_revenue", "dynamic_expected_revenue"],
            var_name="Strategy",
            value_name="Expected Revenue",
        )
        melted["Strategy"] = melted["Strategy"].replace(
            {
                "baseline_expected_revenue": "Static Baseline",
                "dynamic_expected_revenue": "Dynamic Simulator",
            }
        )
        sns.barplot(data=melted, x="asset_type", y="Expected Revenue", hue="Strategy", ax=axes[1])
        axes[1].set_title("Parallel Simulator: Static vs. Dynamic Expected Revenue")
        axes[1].set_xlabel("Inventory Segment")
        axes[1].set_ylabel("Total Expected Revenue (INR)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fare_class_demand(snapshots_df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path:
    """7. Plot total bookings and average fare across airline fare classes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "07_fare_class_demand.png"

    fc_df = (
        snapshots_df.groupby(["fare_class", "cabin"], as_index=False)
        .agg(total_bookings=("bookings", "sum"), avg_fare=("fare", "mean"))
        .sort_values("avg_fare", ascending=False)
    )

    fig, ax1 = plt.subplots(figsize=(9, 5))
    sns.barplot(data=fc_df, x="fare_class", y="total_bookings", hue="cabin", dodge=False, ax=ax1)
    ax1.set_title("Total Demand and Average Fare by Fare Class")
    ax1.set_xlabel("Fare Class (Highest Yield -> Lowest Discount)")
    ax1.set_ylabel("Total Bookings")

    ax2 = ax1.twinx()
    ax2.plot(
        np.arange(len(fc_df)),
        fc_df["avg_fare"].to_numpy(),
        color="black",
        marker="o",
        linewidth=2,
        label="Avg Fare (INR)",
    )
    ax2.set_ylabel("Average Fare (INR)")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_actual_vs_predicted_demand(predictions_df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path:
    """8. Unit II validation chart comparing actual vs predicted bookings."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "08_actual_vs_predicted_demand.png"

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(
        data=predictions_df,
        x="actual_bookings",
        y="predicted_glm_bookings",
        hue="cabin",
        alpha=0.65,
        ax=axes[0],
    )
    max_val = float(
        max(predictions_df["actual_bookings"].max(), predictions_df["predicted_glm_bookings"].max())
    )
    axes[0].plot([0, max_val], [0, max_val], "k--", linewidth=1.2, label="Ideal y = x")
    axes[0].set_title("GLM Held-Out Demand: Actual vs. Predicted Bookings")
    axes[0].set_xlabel("Actual Bookings")
    axes[0].set_ylabel("Predicted Bookings (GLM)")
    axes[0].legend()

    residuals = predictions_df["actual_bookings"] - predictions_df["predicted_glm_bookings"]
    sns.histplot(residuals, bins=25, kde=True, ax=axes[1], color="#2a7b88")
    axes[1].axvline(0.0, color="red", linestyle="--")
    axes[1].set_title("Held-Out Demand Residual Distribution")
    axes[1].set_xlabel("Actual - Predicted Bookings")
    axes[1].set_ylabel("Frequency")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dl_model_comparison(comparison_df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path:
    """9. Unit V model comparison graph across available neural models."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "09_dl_model_comparison.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    reg_metrics = comparison_df[comparison_df["task"] == "regression"]
    cls_metrics = comparison_df[comparison_df["task"] == "classification"]

    if not reg_metrics.empty:
        sns.barplot(data=reg_metrics, x="metric", y="value", hue="model", ax=axes[0])
        axes[0].set_title("Demand Regression Model Comparison")
        axes[0].set_xlabel("Metric")
        axes[0].set_ylabel("Score")

    if not cls_metrics.empty:
        sns.barplot(data=cls_metrics, x="metric", y="value", hue="model", ax=axes[1])
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_title("Cancellation Classification Model Comparison")
        axes[1].set_xlabel("Metric")
        axes[1].set_ylabel("Score")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
