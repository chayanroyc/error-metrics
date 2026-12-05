"""Statistical error metrics for predictions and observations."""

from .core import CORE_SET, ErrorMetrics, MetricInfo, MetricRegistry, MetricResult, MetricWarning
from .diagnose import ErrorSourcesResult, error_sources
from .plotting import plot_ranks  # matplotlib is imported only when plot_ranks is called
from .ranking import RankGrid, RankResult, rank, rank_table

__all__ = ["CORE_SET", "ErrorMetrics", "ErrorSourcesResult", "MetricInfo", "MetricRegistry", "MetricResult",
           "MetricWarning", "RankGrid", "RankResult", "error_sources", "plot_ranks", "rank", "rank_table"]
