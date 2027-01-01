Latent-space small 3D ResNet; epoch chosen by val acc; test n=499. Gap = aligned - conflicting (points). Epochs 15 = main table; 10/25/50 = budget check (r0.95, 3 seeds).

| cell | epochs | n seeds | n_train | acc_all | aligned | conflicting | gap mean | gap std | final-epoch gap mean |
|---|---|---|---|---|---|---|---|---|---|
| near_bias_full | 15 | 2 | 1005 | 86.9 | 91.5 | 74.6 | 16.8 | 3.4 | 19.6 |
| near_bias_r0.95 | 15 | 3 | 738 | 79.2 | 96.7 | 32.6 | 64.1 | 10.1 | 89.5 |
| no_bias_full | 15 | 2 | 1005 | 84.7 | 84.0 | 86.4 | -2.4 | 1.2 | -2.2 |
| no_bias_n740 | 15 | 3 | 738 | 85.2 | 84.8 | 86.3 | -1.5 | 0.6 | -1.5 |
| near_bias_r0.95 | 10 | 3 | 738 | 79.0 | 95.6 | 34.6 | 61.0 | 12.6 | 89.6 |
| near_bias_r0.95 | 50 | 1 | 738 | 79.6 | 99.7 | 25.7 | 74.0 | nan | 74.7 |
