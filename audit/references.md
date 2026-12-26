# Sources of the metrics

`metrics.yaml` lists the sources of every metric. Use the strongest source available, and give its quality in `type`:

- `primary`: original research that introduced or formally defined the metric.
- `authoritative`: a standard, official technical specification, or maintained
  documentation from the responsible organization or project.
- `secondary`: a review, textbook, or other synthesis used only when no primary
  or authoritative source can be located.

Each source has a title, authors or responsible organization, year when available, and a stable URL or DOI. The docstring of the metric must name every URL or DOI of the list.
