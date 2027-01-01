# RQ5 bands and RQ8 re-weighting (diffusion, test, noise seed 0; rules: analysis-plan amendment 16 Nov)

## Per band (0 = lowest noise)

```
                           cell band  t_lo  t_hi  acc  aligned  conflicting  gap  paired_gap  reliance_shift_sd
       near_bias r0.95 d1 s0 v1    0   0.0   0.2 74.3     99.7          6.6 93.1         4.4                2.0
       near_bias r0.95 d1 s0 v1    1   0.3   0.5 77.8     97.8         24.3 73.5         2.6                1.7
       near_bias r0.95 d1 s0 v1    2   0.5   0.7 86.0     93.1         66.9 26.2        -0.4                0.6
       near_bias r0.95 d1 s0 v1    3   0.7   1.0 86.8     90.1         77.9 12.1        -1.3                0.4
       near_bias r0.95 d1 s0 v1  all   0.0   1.0 88.0     94.5         70.6 23.9        -1.2                0.7
       near_bias r0.95 d2 s0 v1    0   0.0   0.2 74.1     99.7          5.9 93.8         2.7                1.9
       near_bias r0.95 d2 s0 v1    1   0.3   0.5 76.6     97.5         20.6 76.9         4.0                1.8
       near_bias r0.95 d2 s0 v1    2   0.5   0.7 84.6     92.8         62.5 30.3         0.1                0.7
       near_bias r0.95 d2 s0 v1    3   0.7   1.0 86.2     90.1         75.7 14.3        -0.1                0.4
       near_bias r0.95 d2 s0 v1  all   0.0   1.0 87.2     93.9         69.1 24.8        -0.5                0.7
          no_bias n740 d1 s0 v1    0   0.0   0.2 83.6     82.9         85.3 -2.4        -2.4                0.0
          no_bias n740 d1 s0 v1    1   0.3   0.5 79.8     79.1         81.6 -2.6        -2.6                0.0
          no_bias n740 d1 s0 v1    2   0.5   0.7 84.6     83.7         86.8 -3.0        -3.0                0.0
          no_bias n740 d1 s0 v1    3   0.7   1.0 85.0     84.0         87.5 -3.5        -3.5                0.0
          no_bias n740 d1 s0 v1  all   0.0   1.0 84.8     84.0         86.8 -2.7        -2.7                0.0
          no_bias n740 d2 s0 v1    0   0.0   0.2 83.6     82.6         86.0 -3.4        -3.4                0.0
          no_bias n740 d2 s0 v1    1   0.3   0.5 79.4     78.8         80.9 -2.1        -2.1                0.0
          no_bias n740 d2 s0 v1    2   0.5   0.7 84.6     83.7         86.8 -3.0        -3.0                0.0
          no_bias n740 d2 s0 v1    3   0.7   1.0 85.2     84.0         88.2 -4.2        -4.2                0.0
          no_bias n740 d2 s0 v1  all   0.0   1.0 84.4     83.5         86.8 -3.3        -3.3                0.0
        near_bias full d0 s0 v1    0   0.0   0.2 84.6     88.7         73.5 15.2        -0.3                0.3
        near_bias full d0 s0 v1    1   0.3   0.5 82.4     87.1         69.9 17.2         3.8                0.4
        near_bias full d0 s0 v1    2   0.5   0.7 85.2     87.6         78.7  8.9        -4.0                0.3
        near_bias full d0 s0 v1    3   0.7   1.0 85.8     87.6         80.9  6.7        -1.5                0.2
        near_bias full d0 s0 v1  all   0.0   1.0 86.2     88.4         80.1  8.3        -2.7                0.2
        near_bias full d0 s1 v1    0   0.0   0.2 82.6     87.9         68.4 19.5         0.8                0.4
        near_bias full d0 s1 v1    1   0.3   0.5 77.0     79.1         71.3  7.7         1.0                0.3
        near_bias full d0 s1 v1    2   0.5   0.7 85.0     87.6         77.9  9.7        -2.3                0.2
        near_bias full d0 s1 v1    3   0.7   1.0 86.0     88.2         80.1  8.0        -1.7                0.2
        near_bias full d0 s1 v1  all   0.0   1.0 86.2     88.4         80.1  8.3        -1.6                0.2
       near_bias r0.95 d0 s0 v1    0   0.0   0.2 73.9     99.7          5.1 94.6         3.9                2.4
       near_bias r0.95 d0 s0 v1    1   0.3   0.5 76.2     96.7         21.3 75.4         5.3                1.7
       near_bias r0.95 d0 s0 v1    2   0.5   0.7 85.2     92.8         64.7 28.1        -1.1                0.7
       near_bias r0.95 d0 s0 v1    3   0.7   1.0 86.0     90.1         75.0 15.1        -0.1                0.4
       near_bias r0.95 d0 s0 v1  all   0.0   1.0 87.0     93.9         68.4 25.6        -0.8                0.7
       near_bias r0.80 d0 s0 v1    0   0.0   0.2 79.0     98.9         25.7 73.2         0.4                1.2
       near_bias r0.80 d0 s0 v1    1   0.3   0.5 79.8     95.9         36.8 59.1         2.7                1.1
       near_bias r0.80 d0 s0 v1    2   0.5   0.7 85.6     91.5         69.9 21.6        -1.6                0.5
       near_bias r0.80 d0 s0 v1    3   0.7   1.0 85.8     89.3         76.5 12.8        -2.6                0.3
       near_bias r0.80 d0 s0 v1  all   0.0   1.0 86.2     92.0         70.6 21.4        -0.2                0.5
near_bias r0.95 d0 s0 aug-light    0   0.0   0.2 62.7     78.8         19.9 58.9        -1.7                2.1
near_bias r0.95 d0 s0 aug-light    1   0.3   0.5 79.2     90.1         50.0 40.1         2.3                1.1
near_bias r0.95 d0 s0 aug-light    2   0.5   0.7 86.6     92.8         69.9 23.0         0.3                0.5
near_bias r0.95 d0 s0 aug-light    3   0.7   1.0 84.6     88.4         74.3 14.2        -2.4                0.4
near_bias r0.95 d0 s0 aug-light  all   0.0   1.0 86.2     93.9         65.4 28.5        -0.7                0.7
   no_bias n740 d0 s0 aug-light    0   0.0   0.2 56.7     56.5         57.4 -0.9        -0.9                0.0
   no_bias n740 d0 s0 aug-light    1   0.3   0.5 77.8     78.2         76.5  1.8         1.8                0.0
   no_bias n740 d0 s0 aug-light    2   0.5   0.7 84.4     84.0         85.3 -1.3        -1.3                0.0
   no_bias n740 d0 s0 aug-light    3   0.7   1.0 80.4     79.3         83.1 -3.7        -3.7                0.0
   no_bias n740 d0 s0 aug-light  all   0.0   1.0 83.8     83.7         83.8 -0.1        -0.1                0.0
          no_bias n800 d0 s0 v1    0   0.0   0.2 84.6     83.7         86.8 -3.0        -3.0                0.0
          no_bias n800 d0 s0 v1    1   0.3   0.5 80.0     79.6         80.9 -1.3        -1.3                0.0
          no_bias n800 d0 s0 v1    2   0.5   0.7 84.6     83.7         86.8 -3.0        -3.0                0.0
          no_bias n800 d0 s0 v1    3   0.7   1.0 85.2     84.8         86.0 -1.2        -1.2                0.0
          no_bias n800 d0 s0 v1  all   0.0   1.0 85.0     84.6         86.0 -1.5        -1.5                0.0
          no_bias full d0 s0 v1    0   0.0   0.2 83.8     83.5         84.6 -1.1        -1.1                0.0
          no_bias full d0 s0 v1    1   0.3   0.5 78.6     78.2         79.4 -1.2        -1.2                0.0
          no_bias full d0 s0 v1    2   0.5   0.7 85.0     84.3         86.8 -2.5        -2.5                0.0
          no_bias full d0 s0 v1    3   0.7   1.0 85.2     84.6         86.8 -2.2        -2.2                0.0
          no_bias full d0 s0 v1  all   0.0   1.0 84.8     84.3         86.0 -1.7        -1.7                0.0
          no_bias full d0 s1 v1    0   0.0   0.2 81.8     81.0         83.8 -2.8        -2.8                0.0
          no_bias full d0 s1 v1    1   0.3   0.5 76.6     76.9         75.7  1.1         1.1                0.0
          no_bias full d0 s1 v1    2   0.5   0.7 84.4     84.0         85.3 -1.3        -1.3                0.0
          no_bias full d0 s1 v1    3   0.7   1.0 84.8     84.0         86.8 -2.7        -2.7                0.0
          no_bias full d0 s1 v1  all   0.0   1.0 84.8     84.0         86.8 -2.7        -2.7                0.0
          no_bias n740 d0 s1 v1    0   0.0   0.2 83.8     82.9         86.0 -3.1        -3.1                0.0
          no_bias n740 d0 s1 v1    1   0.3   0.5 70.9     71.6         69.1  2.5         2.5                0.0
          no_bias n740 d0 s1 v1    2   0.5   0.7 84.6     84.0         86.0 -2.0        -2.0                0.0
          no_bias n740 d0 s1 v1    3   0.7   1.0 84.6     83.7         86.8 -3.0        -3.0                0.0
          no_bias n740 d0 s1 v1  all   0.0   1.0 84.8     84.0         86.8 -2.7        -2.7                0.0
```

## Re-weighting chosen on val

```
                           cell chosen_bands  val_worstgroup  acc_all  gap_all  acc_sel  gap_sel  d_gap  d_gap_lo  d_gap_hi
       near_bias r0.95 d1 s0 v1            3            74.6     88.0     23.9     86.8     12.1  -11.8     -17.1      -7.3
       near_bias r0.95 d2 s0 v1            3            74.6     87.2     24.8     86.2     14.3  -10.5     -15.4      -6.3
          no_bias n740 d1 s0 v1           12            85.2     84.8     -2.7     84.4     -2.3    0.5      -2.4       3.5
          no_bias n740 d2 s0 v1          023            84.5     84.4     -3.3     85.0     -4.5   -1.2      -3.5       0.8
        near_bias full d0 s0 v1           03            78.9     86.2      8.3     86.2      6.3   -2.0      -5.0       0.5
        near_bias full d0 s1 v1           13            78.9     86.2      8.3     86.2      6.3   -2.0      -4.3      -0.3
       near_bias r0.95 d0 s0 v1            3            74.6     87.0     25.6     86.0     15.1  -10.5     -15.4      -6.0
       near_bias r0.80 d0 s0 v1            3            75.4     86.2     21.4     85.8     12.8   -8.6     -13.0      -4.4
near_bias r0.95 d0 s0 aug-light           23            72.5     86.2     28.5     85.2     17.0  -11.5     -16.4      -6.7
   no_bias n740 d0 s0 aug-light            2            84.3     83.8     -0.1     84.4     -1.3   -1.2      -7.0       5.1
          no_bias n800 d0 s0 v1           12            85.7     85.0     -1.5     84.4     -2.3   -0.8      -3.2       1.6
          no_bias full d0 s0 v1          012            84.8     84.8     -1.7     83.4     -2.6   -0.9      -4.5       2.7
          no_bias full d0 s1 v1           12            85.4     84.8     -2.7     84.4     -4.3   -1.6      -4.6       1.3
          no_bias n740 d0 s1 v1           02            85.2     84.8     -2.7     85.0     -2.5    0.3       0.0       0.9
```
