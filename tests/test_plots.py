from __future__ import annotations

import pandas as pd

from brfss_heart_disease.plots import plot_metric_bars


def test_plot_metric_bars_saves_file(tmp_path) -> None:
    frame = pd.DataFrame({"configuration": ["a", "b"], "PR_AUC": [0.20, 0.35]})
    output_path = tmp_path / "plot.png"

    plot_metric_bars(
        frame,
        label_column="configuration",
        metric_column="PR_AUC",
        title="Example",
        output_path=output_path,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0
