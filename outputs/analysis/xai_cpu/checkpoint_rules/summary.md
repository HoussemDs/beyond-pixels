# CNN v2 gap by checkpoint rule (test, own images, points). Seeds are never merged: mean, SD (n-1) and range over seeds are shown.

| scenario | subset | draw | rule | n seeds | per-seed gaps | mean | SD | min | max |
|---|---|---|---|---|---|---|---|---|---|
| far_bias | full | 0 | best_matched_val | 2 | +5.3, +29.1 | +17.2 | 16.9 | +5.3 | +29.1 |
| far_bias | full | 0 | best_val_loss | 2 | +20.7, +20.8 | +20.7 | 0.1 | +20.7 | +20.8 |
| far_bias | full | 0 | last | 2 | +21.2, +19.6 | +20.4 | 1.2 | +19.6 | +21.2 |
| near_bias | full | 0 | best_matched_val | 4 | +8.5, +9.5, +22.6, -0.3 | +10.1 | 9.4 | -0.3 | +22.6 |
| near_bias | full | 0 | best_val_loss | 4 | +17.9, +18.9, +22.6, -0.3 | +14.8 | 10.2 | -0.3 | +22.6 |
| near_bias | full | 0 | last | 4 | +16.6, +21.0, +22.6, +17.7 | +19.4 | 2.8 | +16.6 | +22.6 |
| near_bias | r0.80 | 0 | best_matched_val | 4 | +43.1, +55.1, +60.8, +38.5 | +49.4 | 10.4 | +38.5 | +60.8 |
| near_bias | r0.80 | 0 | best_val_loss | 4 | +41.1, +34.8, +36.6, +38.5 | +37.8 | 2.7 | +34.8 | +41.1 |
| near_bias | r0.80 | 0 | last | 4 | +44.1, +40.8, +43.1, +34.2 | +40.6 | 4.5 | +34.2 | +44.1 |
| near_bias | r0.95 | 0 | best_matched_val | 4 | +94.9, +87.5, +96.3, +77.7 | +89.1 | 8.5 | +77.7 | +96.3 |
| near_bias | r0.95 | 0 | best_val_loss | 4 | +69.5, +86.0, +88.3, +79.6 | +80.9 | 8.4 | +69.5 | +88.3 |
| near_bias | r0.95 | 0 | last | 4 | +82.5, +86.0, +78.4, +79.6 | +81.6 | 3.4 | +78.4 | +86.0 |
| no_bias | full | 0 | best_matched_val | 2 | -0.9, -1.6 | -1.3 | 0.5 | -1.6 | -0.9 |
| no_bias | full | 0 | best_val_loss | 2 | -0.9, -1.6 | -1.3 | 0.5 | -1.6 | -0.9 |
| no_bias | full | 0 | last | 2 | -0.8, -1.1 | -1.0 | 0.2 | -1.1 | -0.8 |
| no_bias | n740 | 0 | best_matched_val | 4 | -2.5, -2.2, -0.4, -1.5 | -1.7 | 0.9 | -2.5 | -0.4 |
| no_bias | n740 | 0 | best_val_loss | 4 | -2.7, -2.2, -2.3, -1.5 | -2.2 | 0.5 | -2.7 | -1.5 |
| no_bias | n740 | 0 | last | 4 | -2.7, -2.2, -2.3, -1.5 | -2.2 | 0.5 | -2.7 | -1.5 |
