# Far-location adjustment sensitivity: partial Spearman (signed mass in the bias support, reliance), two-level 95% intervals

n = 248 bias subjects common to all eight runs, B = 2000. Groups: far biased (2 seeds), far control (2), near biased (2), near control (2); the two seeds of a group are resampled with replacement (independent groups) together with the subjects. `subject-only` holds the trained models fixed (the kind of interval published so far; on the first 500 of these draws it reproduces scripts/xai_far_confound.py exactly), `two-level` adds the seeds. With two seeds per group the seed level has three possible values per group, so it is coarse.

| adjustment | contrast | estimate | subject-only 95% | two-level 95% | seeds only (subjects fixed) 95% |
|---|---|---|---|---|---|
| E only | C1 far biased - far control | +0.45 | +0.28 to +0.61 | +0.23 to +0.65 | +0.35 to +0.55 |
| E only | C2 near biased - near control | -0.11 | -0.17 to -0.06 | -0.22 to -0.01 | -0.19 to -0.03 |
| E only | C3 DiD (C1 - C2) | +0.56 | +0.37 to +0.73 | +0.30 to +0.78 | +0.42 to +0.68 |
| E only | C4 control far - control near | -0.77 | -0.90 to -0.56 | -0.92 to -0.55 | -0.83 to -0.72 |
| E_in only | C1 far biased - far control | +0.14 | -0.01 to +0.29 | -0.07 to +0.34 | +0.05 to +0.22 |
| E_in only | C2 near biased - near control | -0.13 | -0.21 to -0.08 | -0.29 to -0.01 | -0.25 to -0.02 |
| E_in only | C3 DiD (C1 - C2) | +0.27 | +0.10 to +0.46 | +0.02 to +0.52 | +0.13 to +0.41 |
| E_in only | C4 control far - control near | -0.67 | -0.83 to -0.42 | -0.86 to -0.38 | -0.73 to -0.61 |
| E_in + E_out | C1 far biased - far control | +0.44 | +0.28 to +0.59 | +0.21 to +0.65 | +0.31 to +0.57 |
| E_in + E_out | C2 near biased - near control | -0.12 | -0.20 to -0.07 | -0.26 to -0.02 | -0.22 to -0.02 |
| E_in + E_out | C3 DiD (C1 - C2) | +0.56 | +0.40 to +0.73 | +0.31 to +0.80 | +0.40 to +0.72 |
| E_in + E_out | C4 control far - control near | -0.75 | -0.88 to -0.53 | -0.90 to -0.51 | -0.81 to -0.69 |
| E_in + E_out + label + anatomy + disease effect | C1 far biased - far control | +0.41 | +0.25 to +0.57 | +0.16 to +0.64 | +0.26 to +0.56 |
| E_in + E_out + label + anatomy + disease effect | C2 near biased - near control | -0.06 | -0.17 to +0.05 | -0.23 to +0.11 | -0.18 to +0.06 |
| E_in + E_out + label + anatomy + disease effect | C3 DiD (C1 - C2) | +0.47 | +0.29 to +0.63 | +0.18 to +0.75 | +0.26 to +0.68 |
| E_in + E_out + label + anatomy + disease effect | C4 control far - control near | -0.40 | -0.57 to -0.24 | -0.60 to -0.22 | -0.47 to -0.34 |
