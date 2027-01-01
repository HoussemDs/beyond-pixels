# Partial Spearman with R under more covariates (post hoc primary metrics, 2 seeds: estimates, not tests)

```
                      run                 metric   n  partial_rho     lo    hi  p_perm  p_holm
          cnn_cnn_full_s0          ig|auroc_0.25 135        0.189  0.015 0.369   0.031   0.094
          cnn_cnn_full_s0           ig|mass_0.25 135        0.182  0.015 0.359   0.034   0.094
          cnn_cnn_full_s0     ig|signedmass_0.25 135        0.156 -0.047 0.347   0.074   0.094
          cnn_cnn_full_s1          ig|auroc_0.25 135        0.435  0.279 0.575   0.000   0.001
          cnn_cnn_full_s1           ig|mass_0.25 135        0.444  0.283 0.576   0.000   0.001
          cnn_cnn_full_s1     ig|signedmass_0.25 135        0.427  0.251 0.567   0.000   0.001
       cnn_cnn_r095_d0_s0          ig|auroc_0.25 135       -0.156 -0.338 0.045   0.078   0.156
       cnn_cnn_r095_d0_s0           ig|mass_0.25 135        0.004 -0.192 0.189   0.959   0.959
       cnn_cnn_r095_d0_s0     ig|signedmass_0.25 135        0.422  0.291 0.533   0.000   0.001
       cnn_cnn_r095_d0_s1          ig|auroc_0.25 135       -0.023 -0.205 0.177   0.786   0.786
       cnn_cnn_r095_d0_s1           ig|mass_0.25 135        0.115 -0.082 0.313   0.192   0.384
       cnn_cnn_r095_d0_s1     ig|signedmass_0.25 135        0.538  0.380 0.658   0.000   0.001
   diffusion_diff_full_s0      native|auroc_0.25 248       -0.034 -0.192 0.141   0.604   0.604
   diffusion_diff_full_s0       native|mass_0.25 248        0.172 -0.007 0.349   0.007   0.015
   diffusion_diff_full_s0 native|signedmass_0.25 248        0.337  0.172 0.478   0.000   0.001
   diffusion_diff_full_s1      native|auroc_0.25 248       -0.151 -0.287 0.025   0.018   0.035
   diffusion_diff_full_s1       native|mass_0.25 248        0.033 -0.126 0.220   0.615   0.615
   diffusion_diff_full_s1 native|signedmass_0.25 248        0.170  0.027 0.339   0.009   0.028
diffusion_diff_r095_d0_s0      native|auroc_0.25 248        0.067 -0.075 0.231   0.287   0.287
diffusion_diff_r095_d0_s0       native|mass_0.25 248        0.267  0.091 0.416   0.000   0.001
diffusion_diff_r095_d0_s0 native|signedmass_0.25 248        0.145 -0.013 0.342   0.025   0.050
diffusion_diff_r095_d0_s1      native|auroc_0.25 248        0.320  0.172 0.466   0.000   0.001
diffusion_diff_r095_d0_s1       native|mass_0.25 248        0.245  0.078 0.411   0.000   0.001
diffusion_diff_r095_d0_s1 native|signedmass_0.25 248        0.071 -0.089 0.279   0.270   0.270
```

Seeds side by side:
```
seed                                                                        0     1  seed1_minus_seed0
family    cell         metric                 covariates                                              
cnn       cnn_full     ig|auroc_0.25          E                          0.37  0.56               0.19
                                              E | label=0 (conflicting)  0.61  0.85               0.24
                                              E | label=1 (aligned)      0.22  0.30               0.08
                                              E+label+S+D                0.19  0.43               0.24
                       ig|mass_0.25           E                          0.29  0.51               0.22
                                              E | label=0 (conflicting)  0.03  0.41               0.38
                                              E | label=1 (aligned)      0.54  0.64               0.10
                                              E+label+S+D                0.18  0.44               0.26
                       ig|signedmass_0.25     E                          0.34  0.46               0.12
                                              E | label=0 (conflicting)  0.66  0.86               0.20
                                              E | label=1 (aligned)      0.09  0.08              -0.01
                                              E+label+S+D                0.16  0.43               0.27
          cnn_r095_d0  ig|auroc_0.25          E                          0.07  0.26               0.19
                                              E | label=0 (conflicting) -0.31 -0.09               0.22
                                              E | label=1 (aligned)      0.18  0.32               0.14
                                              E+label+S+D               -0.16 -0.02               0.14
                       ig|mass_0.25           E                          0.24  0.36               0.12
                                              E | label=0 (conflicting) -0.27 -0.05               0.22
                                              E | label=1 (aligned)      0.41  0.46               0.05
                                              E+label+S+D                0.00  0.12               0.12
                       ig|signedmass_0.25     E                          0.52  0.63               0.11
                                              E | label=0 (conflicting)  0.01  0.55               0.54
                                              E | label=1 (aligned)      0.79  0.60              -0.19
                                              E+label+S+D                0.42  0.54               0.12
diffusion diff_full    native|auroc_0.25      E                          0.32  0.17              -0.15
                                              E | label=0 (conflicting) -0.15 -0.10               0.05
                                              E | label=1 (aligned)      0.40  0.18              -0.22
                                              E+label+S+D               -0.03 -0.15              -0.12
                       native|mass_0.25       E                          0.50  0.39              -0.11
                                              E | label=0 (conflicting)  0.13 -0.01              -0.14
                                              E | label=1 (aligned)      0.65  0.53              -0.12
                                              E+label+S+D                0.17  0.03              -0.14
                       native|signedmass_0.25 E                          0.62  0.51              -0.11
                                              E | label=0 (conflicting)  0.13  0.00              -0.13
                                              E | label=1 (aligned)      0.80  0.74              -0.06
                                              E+label+S+D                0.34  0.17              -0.17
          diff_r095_d0 native|auroc_0.25      E                          0.48  0.57               0.09
                                              E | label=0 (conflicting)  0.15  0.37               0.22
                                              E | label=1 (aligned)      0.49  0.65               0.16
                                              E+label+S+D                0.07  0.32               0.25
                       native|mass_0.25       E                          0.67  0.65              -0.02
                                              E | label=0 (conflicting)  0.16  0.32               0.16
                                              E | label=1 (aligned)      0.72  0.69              -0.03
                                              E+label+S+D                0.27  0.25              -0.02
                       native|signedmass_0.25 E                          0.74  0.71              -0.03
                                              E | label=0 (conflicting)  0.06  0.23               0.17
                                              E | label=1 (aligned)      0.82  0.80              -0.02
                                              E+label+S+D                0.15  0.07              -0.08
```