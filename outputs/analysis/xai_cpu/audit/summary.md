# fp16 vs fp32 forward and float16 storage audit (VAL subjects, native map)

```
     model                            comparison  n_bias  spearman_median  maxabs_rel_median  dice64_median  d_auroc_median  d_mass_median  d_signedmass_rel_median  spearman_min  d_auroc_absmax
r095_d0_s0                   amp vs fp32 forward      48           0.9848             0.0055         0.9922            -0.0         0.0001                  -0.0028        0.9824          0.0129
r095_d0_s0 float32 vs float16 storage (amp maps)      48           0.9929             0.0008         1.0000            -0.0         0.0002                  -0.0001        0.9918          0.0046
   full_s0                   amp vs fp32 forward      48           0.9775             0.0060         0.9844             0.0         0.0003                   0.0020        0.9747          0.0447
   full_s0 float32 vs float16 storage (amp maps)      48           0.9895             0.0010         1.0000            -0.0         0.0001                  -0.0003        0.9876          0.0058
```
