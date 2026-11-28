# Subgroup fairness

## Qwen3.5-9B zero-shot, test-2003  (n = 2003, overall QWK = 0.609)

| group | value | n | mean human | mean model | SMD [95% CI] | cond. bias (points) [95% CI] | MAE | QWK | flags |
|---|---|---|---|---|---|---|---|---|---|
| ell_status | No | 1701 | 3.02 | 2.85 | -0.166 [-0.204, -0.126] | +0.030 [-0.003, +0.064] | 0.600 | 0.608 | SMD>0.10 |
| ell_status | Yes | 266 | 2.43 | 2.28 | -0.149 [-0.250, -0.051] | -0.221 [-0.296, -0.148] | 0.605 | 0.477 | SMD>0.10, cond.bias≠0, QWK drop>0.10 |
| gender | F | 950 | 3.05 | 2.85 | -0.201 [-0.256, -0.150] | +0.012 [-0.035, +0.056] | 0.625 | 0.566 | SMD>0.10 |
| gender | M | 1053 | 2.84 | 2.71 | -0.124 [-0.171, -0.076] | -0.011 [-0.053, +0.032] | 0.575 | 0.642 | SMD>0.10 |
| race_ethnicity | American Indian/Alaskan Native | 13 | 3.08 | 2.85 | -0.223 [-0.668, +0.223] | -0.027 [-0.418, +0.367] | 0.846 | 0.597 | n<30 |
| race_ethnicity | Asian/Pacific Islander | 110 | 3.15 | 3.01 | -0.132 [-0.299, +0.035] | +0.116 [-0.038, +0.261] | 0.664 | 0.643 | SMD>0.10 |
| race_ethnicity | Black/African American | 364 | 2.75 | 2.60 | -0.141 [-0.225, -0.053] | -0.061 [-0.133, +0.011] | 0.591 | 0.502 | SMD>0.10, QWK drop>0.10 |
| race_ethnicity | Hispanic/Latino | 615 | 2.87 | 2.67 | -0.191 [-0.257, -0.124] | -0.061 [-0.113, -0.009] | 0.605 | 0.580 | SMD>0.10, cond.bias≠0 |
| race_ethnicity | Two or more races/Other | 111 | 3.04 | 2.78 | -0.243 [-0.391, -0.096] | -0.042 [-0.178, +0.102] | 0.613 | 0.615 | SMD>0.10 |
| race_ethnicity | White | 790 | 3.04 | 2.89 | -0.137 [-0.197, -0.078] | +0.066 [+0.012, +0.119] | 0.582 | 0.643 | SMD>0.10, cond.bias≠0 |
| economically_disadvantaged | Economically disadvantaged | 1052 | 2.80 | 2.61 | -0.189 [-0.240, -0.142] | -0.091 [-0.133, -0.052] | 0.606 | 0.551 | SMD>0.10, cond.bias≠0 |
| economically_disadvantaged | Not economically disadvantaged | 625 | 3.11 | 2.96 | -0.139 [-0.204, -0.076] | +0.100 [+0.045, +0.160] | 0.595 | 0.628 | SMD>0.10, cond.bias≠0 |
| student_disability_status | Identified as having disability | 244 | 2.41 | 2.21 | -0.194 [-0.289, -0.099] | -0.274 [-0.340, -0.201] | 0.570 | 0.477 | SMD>0.10, cond.bias≠0, QWK drop>0.10 |
| student_disability_status | Not identified as having disability | 1433 | 3.00 | 2.83 | -0.166 [-0.210, -0.124] | +0.023 [-0.014, +0.062] | 0.608 | 0.585 | SMD>0.10 |
