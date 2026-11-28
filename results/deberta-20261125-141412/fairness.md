# Subgroup fairness

## DeBERTa test-2003, conditioned on human score  (n = 2003, overall QWK = 0.795)

| group | value | n | mean human | mean model | SMD [95% CI] | cond. bias (points) [95% CI] | MAE | QWK | flags |
|---|---|---|---|---|---|---|---|---|---|
| ell_status | No | 1701 | 3.02 | 3.07 | +0.051 [+0.020, +0.080] | +0.009 [-0.021, +0.036] | 0.393 | 0.796 |  |
| ell_status | Yes | 266 | 2.43 | 2.54 | +0.102 [+0.025, +0.181] | -0.080 [-0.153, -0.005] | 0.429 | 0.721 | SMD>0.10, cond.bias≠0 |
| gender | F | 950 | 3.05 | 3.14 | +0.081 [+0.041, +0.121] | +0.048 [+0.010, +0.086] | 0.419 | 0.773 | cond.bias≠0 |
| gender | M | 1053 | 2.84 | 2.88 | +0.040 [+0.003, +0.077] | -0.043 [-0.079, -0.008] | 0.376 | 0.809 | cond.bias≠0 |
| race_ethnicity | American Indian/Alaskan Native | 13 | 3.08 | 3.00 | -0.074 [-0.297, +0.148] | -0.176 [-0.404, +0.036] | 0.231 | 0.889 | n<30 |
| race_ethnicity | Asian/Pacific Islander | 110 | 3.15 | 3.33 | +0.175 [+0.035, +0.307] | +0.166 [+0.040, +0.284] | 0.527 | 0.770 | SMD>0.10, cond.bias≠0 |
| race_ethnicity | Black/African American | 364 | 2.75 | 2.72 | -0.029 [-0.093, +0.032] | -0.133 [-0.194, -0.074] | 0.371 | 0.763 | cond.bias≠0 |
| race_ethnicity | Hispanic/Latino | 615 | 2.87 | 2.95 | +0.078 [+0.033, +0.126] | +0.002 [-0.042, +0.046] | 0.354 | 0.812 |  |
| race_ethnicity | Two or more races/Other | 111 | 3.04 | 3.16 | +0.122 [+0.009, +0.235] | +0.078 [-0.035, +0.195] | 0.414 | 0.782 | SMD>0.10 |
| race_ethnicity | White | 790 | 3.04 | 3.10 | +0.064 [+0.021, +0.110] | +0.029 [-0.013, +0.073] | 0.423 | 0.789 |  |
| economically_disadvantaged | Economically disadvantaged | 1052 | 2.80 | 2.83 | +0.026 [-0.012, +0.064] | -0.068 [-0.102, -0.029] | 0.392 | 0.781 | cond.bias≠0 |
| economically_disadvantaged | Not economically disadvantaged | 625 | 3.11 | 3.20 | +0.090 [+0.043, +0.137] | +0.072 [+0.029, +0.119] | 0.374 | 0.813 | cond.bias≠0 |
| student_disability_status | Identified as having disability | 244 | 2.41 | 2.38 | -0.036 [-0.111, +0.044] | -0.215 [-0.286, -0.140] | 0.389 | 0.753 | cond.bias≠0 |
| student_disability_status | Not identified as having disability | 1433 | 3.00 | 3.07 | +0.064 [+0.032, +0.098] | +0.019 [-0.011, +0.050] | 0.385 | 0.794 |  |
