# Specification curve (all declared pipelines)

```
                                    count   min  median   max  share_rho_gt_0.2
family    cell         covariates                                              
cnn       cnn_full     E               36  0.20    0.48  0.78              1.00
                       E+label+S+D     36  0.08    0.34  0.74              0.72
          cnn_r095_d0  E               36 -0.16    0.27  0.63              0.69
                       E+label+S+D     36 -0.54    0.02  0.54              0.17
diffusion diff_full    E               36  0.06    0.37  0.62              0.89
                       E+label+S+D     36 -0.17    0.13  0.43              0.33
          diff_r095_d0 E               36  0.33    0.64  0.81              1.00
                       E+label+S+D     36 -0.31    0.24  0.48              0.56
```
