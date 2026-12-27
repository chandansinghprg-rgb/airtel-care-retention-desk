"""Part C, Task 5: Chart-drawing functions returning matplotlib Figures (Agg backend, never saved)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Bar chart of mean resolution hours across the four metro cities."""
    closed = tickets.loc[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(means.index, means.values, color="#1f77b4", edgecolor="none")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_xlabel("Metro city")
    gap = means.max() - means.min()
    ax.set_title(
        f"Hyderabad resolves tickets {gap:.1f}h slower than Bengaluru ({means['Hyderabad']:.1f}h vs {means['Bengaluru']:.1f}h)"
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Histogram of ticket resolution_hours across closed tickets."""
    vals = tickets.loc[tickets["resolution_hours"].notna(), "resolution_hours"].astype(float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(vals, bins=25, color="#2ca02c", edgecolor="white")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title(f"Resolution time skews right: mean {vals.mean():.1f}h vs median {vals.median():.1f}h (n={len(vals)})")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation heatmap of numeric columns in subscriber_features.csv."""
    num_df = features.select_dtypes(include="number").drop(columns=["churned"], errors="ignore")
    corr = num_df.corr()
    full_corr = features.select_dtypes(include="number").corr()
    strongest = full_corr["churned"].drop("churned", errors="ignore").abs().max()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"Numeric feature correlations (strongest |r| with churn is {strongest:.2f})")
    fig.tight_layout()
    return fig
