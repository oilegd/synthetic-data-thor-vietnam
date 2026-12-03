# Topological data analysis

Backends: persistence `giotto-ph`, features `giotto-tda`. For each of 95 months the valid target coordinates were projected to EPSG:32648, snapped to a 500 m grid, reduced to at most 3,000 points by FPS sampling and filtered with a Vietoris-Rips complex up to 100 km (H0 and H1).

![timeseries](figures/tda_timeseries.png)

How to read it: **H0 clusters** count groups of targets that stay separate at the significance scale (25 km). High values mean bombing was spread over many disconnected areas; low values mean one or a few contiguous zones. **H1 loops** are rings of targets around empty space, such as corridors along road networks (the Ho Chi Minh Trail in Laos) bending around terrain. Entropy summarises how evenly the persistence is spread across features.

Months with the most significant loops:

| year | month | valid records | H0 clusters | significant H1 | longest H1 (km) |
|---:|---:|---:|---:|---:|---:|
| 1965 | 10 | 20,066 | 108 | 11 | 46.2 |
| 1966 | 1 | 21,039 | 111 | 10 | 44.7 |
| 1966 | 9 | 35,083 | 89 | 10 | 52.6 |
| 1966 | 10 | 33,040 | 104 | 10 | 47.7 |
| 1966 | 11 | 34,298 | 85 | 10 | 38.5 |

![examples](figures/tda_examples.png)

## Mapper

Interactive graph: [`maps/tda_mapper.html`](maps/tda_mapper.html) (567 nodes, 2740 edges, 3 connected components, 20,000 sampled records). Lens = (time, northing); clusters = DBSCAN on standardised (easting, northing, time, log weapons, night flag).

![mapper](figures/tda_mapper.png)

## Does topology add signal beyond counts?

Target: next month's log record count; 95 months, 5-fold time-series CV (MAE on log scale, lower is better).

| model | MAE |
|---|---:|
| naive (next = this month) | 0.455 |
| LightGBM, counts only | 0.601 |
| LightGBM, counts + TDA features | 0.603 |

With roughly a hundred monthly observations the difference between the two LightGBM rows is within fold-to-fold noise unless it is large; treat this as a sanity check, not evidence that topology forecasts activity.
