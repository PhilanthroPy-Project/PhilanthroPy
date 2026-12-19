from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

if TYPE_CHECKING:  # only for the return-type hints; never imported at runtime
    import matplotlib.axes

# matplotlib and seaborn are an optional extra (`pip install philanthropy[viz]`),
# imported lazily inside each plotting function so importing the package, or
# building a Pipeline, never requires the plotting stack. `from __future__ import
# annotations` keeps the return hints from evaluating at import time.


def plot_affinity_distribution(
    scores: Any, labels: Optional[Any] = None
) -> matplotlib.axes.Axes:
    """
    Plots a Seaborn KDE or histogram of the 0-100 affinity scores. 
    If actual major-gift labels are provided, plots overlaid distributions 
    (Major vs. Non-Major) to show model separation.
    
    Parameters
    ----------
    scores : array-like
        The generated affinity scores (0-100 scale).
    labels : array-like, optional
        The true binary labels for the donors (0=Non-Major, 1=Major).
    
    Returns
    -------
    matplotlib.axes.Axes
        The underlying axes object for further customization.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(8, 5))
    
    if labels is not None:
        df = pd.DataFrame({'Score': scores, 'Label': labels})
        # Map labels to human-readable strings for the legend
        df['Label'] = df['Label'].map({0: 'Non-Major', 1: 'Major'})
        sns.histplot(
            data=df, 
            x='Score', 
            hue='Label', 
            kde=True, 
            bins=20, 
            alpha=0.6, 
            ax=ax
        )
        ax.set_title("Affinity Score Distribution by Major-Gift Label")
    else:
        sns.histplot(
            x=scores, 
            kde=True, 
            bins=20, 
            alpha=0.6, 
            ax=ax
        )
        ax.set_title("Affinity Score Distribution")
        
    ax.set_xlabel("Affinity Score (0-100)")
    ax.set_ylabel("Frequency")
    
    return ax

def plot_retention_waterfall(
    starting_donors: int, acquired: int, lapsed: int, recovered: int
) -> matplotlib.axes.Axes:
    """
    Generates a step-by-step waterfall chart showing the net change 
    in the donor file year-over-year.

    Parameters
    ----------
    starting_donors : int
        The number of donors at the beginning of the period.
    acquired : int
        The number of newly acquired donors.
    lapsed : int
        The number of donors who lapsed (entered as a positive integer).
    recovered : int
        The number of previously lapsed donors who recovered.

    Returns
    -------
    matplotlib.axes.Axes
        The underlying axes object for further customization.
    """
    import matplotlib.pyplot as plt

    categories = ['Starting', 'Acquired', 'Lapsed', 'Recovered', 'Ending']
    
    # Lapsed acts as a negative flow
    ending_donors = starting_donors + acquired - lapsed + recovered
    values = [starting_donors, acquired, -lapsed, recovered, ending_donors]
    
    colors = ['gray', 'green', 'red', 'blue', 'black']
    
    # Calculate bottom positions for the bars
    bottoms = [
        0, 
        starting_donors, 
        starting_donors + acquired, 
        starting_donors + acquired - lapsed, 
        0
    ]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(categories, values, bottom=bottoms, color=colors, edgecolor='black')
    
    ax.set_title("Donor Retention Waterfall")
    ax.set_ylabel("Number of Donors")
    
    # Add data labels
    for i, (cat, val, bot) in enumerate(zip(categories, values, bottoms)):
        # Calculate the Y position to center the text on the bar
        y_pos = bot + val / 2.0
        ax.text(i, y_pos, str(abs(val)), ha='center', va='center', color='white', fontweight='bold')
        
    return ax


def plot_score_explanation(
    explanation: pd.DataFrame, row: Any, ax: Optional[matplotlib.axes.Axes] = None
) -> matplotlib.axes.Axes:
    """
    Horizontal bar chart of the signals that moved one donor's score.

    Draws the rows of an :func:`~philanthropy.inspection.explain_donor_scores`
    result that belong to one donor: one bar per feature, ordered by ``rank``
    (most influential at the top) and signed by ``contribution``. It draws
    what it is given; raise ``top_k`` in ``explain_donor_scores`` for more bars.

    Parameters
    ----------
    explanation : pandas.DataFrame
        The output of ``explain_donor_scores``, with columns ``row``, ``rank``,
        ``feature`` and ``contribution``.
    row : scalar
        The donor to plot, matching the result's own ``row`` column (the index
        label of ``X`` for a DataFrame, else the position).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. A new figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the chart.

    Raises
    ------
    ValueError
        If ``row`` is not in ``explanation["row"]``.
    """
    import matplotlib.pyplot as plt

    sub = explanation[explanation["row"] == row].sort_values("rank")
    if sub.empty:
        raise ValueError(f"row {row!r} is not in the explanation's 'row' column.")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.6 * len(sub) + 1.5))
    values = sub["contribution"].to_numpy(dtype=float)
    labels = [str(f) for f in sub["feature"]]
    ax.barh(
        range(len(sub)), values,
        color=["tab:blue" if v >= 0 else "tab:red" for v in values],
    )
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # rank 1 on top
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change in score vs. a typical donor")
    ax.set_title(f"Why donor {row} scored as they did")
    return ax
