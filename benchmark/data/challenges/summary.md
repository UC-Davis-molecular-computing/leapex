# Challenge CRNs: run time vs n

| CRN                               |             n |   leapex (s) |   batss (s) |   rebop (s) |   leapex vs batss |   leapex vs rebop |   leapex reactions/batch |   leapex Gillespie-step fraction |
|:----------------------------------|--------------:|-------------:|------------:|------------:|------------------:|------------------:|-------------------------:|---------------------------------:|
| Stiff decaying dimerization (s=1) |           100 |    0.0007473 |   0.003435  |   0.0007805 |            4.597  |            1.044  |              nan         |                        1         |
| Stiff decaying dimerization (s=1) |          1000 |    0.01038   |   0.01594   |   0.007365  |            1.536  |            0.7096 |              nan         |                        1         |
| Stiff decaying dimerization (s=1) |         10000 |    0.03899   |   0.08709   |   0.05586   |            2.234  |            1.433  |               17.73      |                        3.719e-05 |
| Stiff decaying dimerization (s=1) |        100000 |    0.1349    |   0.7461    |   0.5878    |            5.529  |            4.356  |               54.68      |                        3.713e-06 |
| Stiff decaying dimerization (s=1) |       1000000 |    0.4348    |   7.265     |   5.779     |           16.71   |           13.29   |              171.3       |                        3.716e-07 |
| Stiff decaying dimerization (s=1) |      10000000 |    1.447     |  78.68      |  55.17      |           54.38   |           38.13   |              540.1       |                        3.715e-08 |
| Stiff decaying dimerization (s=1) |     100000000 |    4.107     | nan         | nan         |          nan      |          nan      |             1707         |                        3.715e-09 |
| Stiff decaying dimerization (s=1) |    1000000000 |   13.75      | nan         | nan         |          nan      |          nan      |             5396         |                        3.715e-10 |
| Stiff decaying dimerization (s=1) |   10000000000 |   44.94      | nan         | nan         |          nan      |          nan      |                1.706e+04 |                        3.715e-11 |
| Telegraph gene expression (g=1)   |           100 |    1.823e-05 |   7.824e-05 |   1.63e-05  |            4.292  |            0.8941 |              nan         |                        1         |
| Telegraph gene expression (g=1)   |          1000 |    0.0001403 |   0.000228  |   7.531e-05 |            1.625  |            0.5369 |              nan         |                        1         |
| Telegraph gene expression (g=1)   |         10000 |    0.0009977 |   0.001128  |   0.0006654 |            1.131  |            0.6669 |              nan         |                        1         |
| Telegraph gene expression (g=1)   |        100000 |    0.009498  |   0.009304  |   0.006571  |            0.9796 |            0.6918 |              nan         |                        1         |
| Telegraph gene expression (g=1)   |       1000000 |    0.1127    |   0.06771   |   0.06231   |            0.6006 |            0.5526 |              nan         |                        1         |
| Telegraph gene expression (g=1)   |      10000000 |    0.9005    |   0.5565    |   0.4672    |            0.6179 |            0.5188 |              nan         |                        1         |
| Telegraph gene expression (g=1)   |     100000000 |   10.47      |   6.397     |   3.962     |            0.6108 |            0.3783 |              nan         |                        1         |
| Telegraph gene expression (g=1)   |    1000000000 |   98.01      |  54.86      |  57.22      |            0.5597 |            0.5838 |              nan         |                        1         |
| Lattice diffusion (q=100)         |           100 |    8.11e-05  |   0.0007891 |   0.0001568 |            9.73   |            1.933  |              nan         |                        1         |
| Lattice diffusion (q=100)         |          1000 |    0.0007467 |   0.002251  |   0.0006467 |            3.015  |            0.8661 |              nan         |                        1         |
| Lattice diffusion (q=100)         |         10000 |    0.007129  |   0.007821  |   0.005649  |            1.097  |            0.7924 |              nan         |                        1         |
| Lattice diffusion (q=100)         |        100000 |    0.05154   |   0.03153   |   0.06703   |            0.6117 |            1.301  |               14.71      |                        0.000486  |
| Lattice diffusion (q=100)         |       1000000 |    0.2502    |   0.09118   |   0.577     |            0.3644 |            2.306  |               45.29      |                        4.844e-05 |
| Lattice diffusion (q=100)         |      10000000 |    1.068     |   0.3083    |   8.103     |            0.2885 |            7.584  |              141.7       |                        4.849e-06 |
| Lattice diffusion (q=100)         |     100000000 |    5.767     |   2.346     |  75.28      |            0.4068 |           13.06   |              447.2       |                        4.849e-07 |
| Lattice diffusion (q=100)         |    1000000000 |   23.92      |  11.36      | nan         |            0.4748 |          nan      |             1414         |                        4.848e-08 |
| Lattice diffusion (q=100)         |   10000000000 |  nan         |  90.3       | nan         |          nan      |          nan      |              nan         |                      nan         |
| Colloidal aggregation (q=20)      |           100 |    5.77e-05  |   0.0009233 |   0.0001823 |           16      |            3.159  |              nan         |                        1         |
| Colloidal aggregation (q=20)      |          1000 |    0.0006382 |   0.004233  |   0.0004039 |            6.632  |            0.6329 |              nan         |                        1         |
| Colloidal aggregation (q=20)      |         10000 |    0.005162  |   0.02182   |   0.004487  |            4.227  |            0.8692 |              nan         |                        1         |
| Colloidal aggregation (q=20)      |        100000 |    0.02074   |   0.2069    |   0.03378   |            9.979  |            1.629  |               13.42      |                        0.001377  |
| Colloidal aggregation (q=20)      |       1000000 |    0.06133   |   2.006     |   0.3522    |           32.7    |            5.743  |               39.85      |                        0.0001383 |
| Colloidal aggregation (q=20)      |      10000000 |    0.2312    |   4.218     |   3.43      |           18.24   |           14.84   |              122.4       |                        1.384e-05 |
| Colloidal aggregation (q=20)      |     100000000 |    0.8486    |  15.67      |  40.86      |           18.46   |           48.15   |              379.6       |                        1.384e-06 |
| Colloidal aggregation (q=20)      |    1000000000 |    3.931     | nan         | nan         |          nan      |          nan      |             1180         |                        1.383e-07 |
| Colloidal aggregation (q=20)      |   10000000000 |   11.75      | nan         | nan         |          nan      |          nan      |             3674         |                        1.383e-08 |
| Colloidal aggregation (q=20)      |  100000000000 |   35.92      | nan         | nan         |          nan      |          nan      |                1.146e+04 |                        1.383e-09 |
| Schlögl                           |           100 |    2.91e-05  |   0.0001251 |   8.6e-06   |            4.299  |            0.2955 |              nan         |                        1         |
| Schlögl                           |          1000 |    0.0001573 |   0.0003207 |   0.0001229 |            2.039  |            0.7813 |                6.803     |                        0.03712   |
| Schlögl                           |         10000 |    0.0006005 |   0.007993  |   0.0009355 |           13.31   |            1.558  |               20.82      |                        0.003156  |
| Schlögl                           |        100000 |    0.002263  |   0.02321   |   0.01048   |           10.26   |            4.63   |               65.49      |                        0.0003188 |
| Schlögl                           |       1000000 |    0.007487  |   0.1059    |   0.09238   |           14.14   |           12.34   |              208         |                        3.114e-05 |
| Schlögl                           |      10000000 |    0.02274   |   0.8426    |   0.7416    |           37.05   |           32.61   |              653.3       |                        3.148e-06 |
| Schlögl                           |     100000000 |    0.05571   |   8.371     |   7.86      |          150.3    |          141.1    |             2070         |                        3.142e-07 |
| Schlögl                           |    1000000000 |    0.1652    |  81.42      |  78.53      |          492.9    |          475.4    |             6560         |                        3.14e-08  |
| Schlögl                           |   10000000000 |    0.6224    | nan         | nan         |          nan      |          nan      |                2.073e+04 |                        3.14e-09  |
| Schlögl                           |  100000000000 |    1.619     | nan         | nan         |          nan      |          nan      |                6.56e+04  |                        3.14e-10  |
| Schlögl                           | 1000000000000 |    4.883     | nan         | nan         |          nan      |          nan      |                2.074e+05 |                        3.14e-11  |
| Leader-driven phase clock (m=7)   |           100 |    0.0002445 |   0.002687  |   0.0002629 |           10.99   |            1.075  |              nan         |                        1         |
| Leader-driven phase clock (m=7)   |          1000 |    0.00157   |   0.01082   |   0.001874  |            6.892  |            1.193  |              nan         |                        1         |
| Leader-driven phase clock (m=7)   |         10000 |    0.00926   |   0.04881   |   0.01276   |            5.271  |            1.378  |                8.562     |                        0.1392    |
| Leader-driven phase clock (m=7)   |        100000 |    0.02802   |   0.3691    |   0.09306   |           13.17   |            3.321  |               21.28      |                        0.0009521 |
| Leader-driven phase clock (m=7)   |       1000000 |    0.07541   |   3.201     |   0.8134    |           42.45   |           10.79   |               64.27      |                        0.0001081 |
| Leader-driven phase clock (m=7)   |      10000000 |    0.1948    |  38.6       |   9.735     |          198.2    |           49.97   |              198.3       |                        1.45e-05  |
| Leader-driven phase clock (m=7)   |     100000000 |    0.8913    | nan         |  86.61      |          nan      |           97.18   |              610.4       |                        1.585e-06 |
| Leader-driven phase clock (m=7)   |    1000000000 |    2.976     | nan         | nan         |          nan      |          nan      |             1890         |                        2.147e-07 |
| Leader-driven phase clock (m=7)   |   10000000000 |    8.865     | nan         | nan         |          nan      |          nan      |             6086         |                        2.16e-08  |
| Leader-driven phase clock (m=7)   |  100000000000 |   25.28      | nan         | nan         |          nan      |          nan      |                1.94e+04  |                        2.392e-09 |

* Telegraph gene expression: every run time (also in the parameter sweeps) is the mean of 10 independent runs; leapex's work columns are those of the last of them.
