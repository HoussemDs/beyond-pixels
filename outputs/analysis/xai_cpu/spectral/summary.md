# Spectral SNR consistency check (post-dictive, tau not fitted; latent space, 67 percent of the bias amplitude)

```
                                                         signal  tau  t_star_median_energy_weighted  frac_energy_detectable_t0.25  frac_energy_detectable_t0.5  frac_energy_detectable_t0.75
                                                    bias_effect  0.5                          0.073                           0.0                          0.0                           0.0
                                                    bias_effect  1.0                          0.052                           0.0                          0.0                           0.0
                                                    bias_effect  2.0                          0.037                           0.0                          0.0                           0.0
                                                 disease_effect  0.5                          0.121                           0.0                          0.0                           0.0
                                                 disease_effect  1.0                          0.086                           0.0                          0.0                           0.0
                                                 disease_effect  2.0                          0.061                           0.0                          0.0                           0.0
                                          control_random_halves  0.5                          0.026                           0.0                          0.0                           0.0
                                          control_random_halves  1.0                          0.018                           0.0                          0.0                           0.0
                                          control_random_halves  2.0                          0.013                           0.0                          0.0                           0.0
         bias_effect [matched filter, whole-effect energy 60.7]  0.5                          0.942                           NaN                          NaN                           NaN
         bias_effect [matched filter, whole-effect energy 60.7]  1.0                          0.919                           NaN                          NaN                           NaN
         bias_effect [matched filter, whole-effect energy 60.7]  2.0                          0.886                           NaN                          NaN                           NaN
     disease_effect [matched filter, whole-effect energy 173.1]  0.5                          0.966                           NaN                          NaN                           NaN
     disease_effect [matched filter, whole-effect energy 173.1]  1.0                          0.952                           NaN                          NaN                           NaN
     disease_effect [matched filter, whole-effect energy 173.1]  2.0                          0.932                           NaN                          NaN                           NaN
control_random_halves [matched filter, whole-effect energy 7.6]  0.5                          0.841                           NaN                          NaN                           NaN
control_random_halves [matched filter, whole-effect energy 7.6]  1.0                          0.779                           NaN                          NaN                           NaN
control_random_halves [matched filter, whole-effect energy 7.6]  2.0                          0.699                           NaN                          NaN                           NaN

Shell powers (first shells):
               signal  shell   r_lo   r_hi  n_modes  power  t_star_tau0.5  t_star_tau1.0  t_star_tau2.0
          bias_effect      0 0.0000 0.1069       61 0.0033         0.0514         0.0364         0.0258
          bias_effect      1 0.1069 0.2139      434 0.0055         0.0664         0.0470         0.0333
          bias_effect      2 0.2139 0.3208     1144 0.0058         0.0680         0.0482         0.0341
          bias_effect      3 0.3208 0.4277     2270 0.0051         0.0641         0.0454         0.0322
          bias_effect      4 0.4277 0.5347     3528 0.0049         0.0626         0.0444         0.0314
          bias_effect      5 0.5347 0.6416     3010 0.0050         0.0635         0.0450         0.0318
          bias_effect      6 0.6416 0.7485     1259 0.0053         0.0655         0.0464         0.0329
          bias_effect      7 0.7485 0.8555      174 0.0058         0.0685         0.0485         0.0344
       disease_effect      0 0.0000 0.1069       61 0.0269         0.1451         0.1035         0.0735
       disease_effect      1 0.1069 0.2139      434 0.0094         0.0868         0.0616         0.0436
       disease_effect      2 0.2139 0.3208     1144 0.0134         0.1032         0.0733         0.0519
       disease_effect      3 0.3208 0.4277     2270 0.0138         0.1047         0.0744         0.0527
       disease_effect      4 0.4277 0.5347     3528 0.0151         0.1096         0.0779         0.0552
       disease_effect      5 0.5347 0.6416     3010 0.0153         0.1103         0.0784         0.0556
       disease_effect      6 0.6416 0.7485     1259 0.0152         0.1099         0.0781         0.0554
       disease_effect      7 0.7485 0.8555      174 0.0133         0.1028         0.0730         0.0517
control_random_halves      0 0.0000 0.1069       61 0.0003         0.0150         0.0106         0.0075
control_random_halves      1 0.1069 0.2139      434 0.0003         0.0164         0.0116         0.0082
control_random_halves      2 0.2139 0.3208     1144 0.0005         0.0197         0.0139         0.0098
control_random_halves      3 0.3208 0.4277     2270 0.0006         0.0219         0.0155         0.0109
control_random_halves      4 0.4277 0.5347     3528 0.0007         0.0235         0.0166         0.0118
control_random_halves      5 0.5347 0.6416     3010 0.0007         0.0241         0.0171         0.0121
control_random_halves      6 0.6416 0.7485     1259 0.0007         0.0240         0.0170         0.0120
control_random_halves      7 0.7485 0.8555      174 0.0007         0.0243         0.0172         0.0122

Measured per-band gap (near_bias r0.95, mean over runs, points):
 t_lo  t_hi   gap  paired_gap
 0.02  0.25 85.12        2.34
 0.02  0.98 25.70       -0.81
 0.27  0.49 66.48        3.55
 0.51  0.73 26.91       -0.26
 0.74  0.98 13.94       -0.95
```
