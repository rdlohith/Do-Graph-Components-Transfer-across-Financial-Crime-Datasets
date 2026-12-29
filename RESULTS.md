# Results

Written by `code/make_results.py` from the files in `results/`.

## Test PR-AUC

Mean over seeds with a 95% interval over clusters (sending entities, cards or time steps) and seeds.

| Model | HI-Small | LI-Small | TabFormer | Elliptic | Control |
|---|---|---|---|---|---|
| MLP | 0.069 [0.050, 0.095] | 0.0293 [0.0228, 0.0380] | 0.270 [0.231, 0.308] | 0.700 [0.441, 0.840] | 0.0430 [0.0424, 0.0435] |
| MLP+struct | 0.077 [0.054, 0.108] | 0.0295 [0.0229, 0.0387] | 0.317 [0.261, 0.374] | 0.674 [0.421, 0.818] | 0.0430 [0.0425, 0.0436] |
| GCN | 0.037 [0.030, 0.045] | 0.0246 [0.0190, 0.0327] | 0.019 [0.014, 0.026] | 0.591 [0.295, 0.776] | 0.0433 [0.0428, 0.0439] |
| GIN | 0.056 [0.041, 0.077] | 0.0254 [0.0198, 0.0329] | 0.109 [0.084, 0.139] | 0.582 [0.301, 0.755] | 0.0430 [0.0425, 0.0436] |
| GraphSAGE | 0.097 [0.072, 0.129] | 0.0277 [0.0216, 0.0364] | 0.226 [0.172, 0.277] | 0.593 [0.311, 0.750] | 0.0427 [0.0422, 0.0433] |
| SAGE-dir | 0.096 [0.071, 0.127] | 0.0282 [0.0220, 0.0364] | 0.247 [0.201, 0.300] | 0.589 [0.303, 0.741] | 0.0424 [0.0418, 0.0430] |
| GAT | 0.083 [0.060, 0.114] | 0.0282 [0.0219, 0.0366] | 0.271 [0.221, 0.321] | 0.658 [0.378, 0.797] | 0.0429 [0.0423, 0.0435] |
| GAT+struct | 0.086 [0.060, 0.118] | 0.0270 [0.0210, 0.0352] | 0.295 [0.236, 0.351] | 0.558 [0.260, 0.761] | 0.0429 [0.0424, 0.0435] |
| MAGAT | 0.085 [0.059, 0.117] | 0.0269 [0.0208, 0.0347] | 0.288 [0.249, 0.326] | 0.540 [0.234, 0.744] | 0.0430 [0.0424, 0.0436] |
| MAGAT-reach | 0.089 [0.062, 0.121] | 0.0265 [0.0207, 0.0346] | 0.292 [0.258, 0.326] | 0.517 [0.237, 0.726] | 0.0431 [0.0425, 0.0436] |
| MAGAT-motif4 | – | – | 0.290 [0.241, 0.337] | – | – |
| MAGAT-aux | 0.090 [0.063, 0.122] | 0.0281 [0.0216, 0.0372] | – | – | – |
| VGAT | 0.087 [0.061, 0.119] | 0.0260 [0.0202, 0.0339] | 0.307 [0.270, 0.344] | 0.589 [0.292, 0.755] | 0.0429 [0.0423, 0.0435] |
| XGBoost: attributes | 0.034 [0.028, 0.042] | 0.0096 [0.0072, 0.0134] | 0.284 [0.263, 0.305] | 0.716 [0.483, 0.829] | 0.0431 [0.0425, 0.0437] |
| XGBoost: + both | 0.063 [0.038, 0.094] | 0.0219 [0.0167, 0.0297] | 0.169 [0.148, 0.192] | 0.719 [0.490, 0.836] | 0.0428 [0.0422, 0.0434] |
| XGBoost: attributes, tuned | – | – | 0.324 [0.301, 0.346] | 0.765 [0.531, 0.878] | – |
| XGBoost: + both, tuned | 0.080 [0.049, 0.121] | 0.0224 [0.0170, 0.0301] | 0.220 [0.197, 0.244] | 0.771 [0.542, 0.880] | – |
| XGBoost: all 165 features, tuned | – | – | – | 0.784 [0.556, 0.890] | – |
| XGBoost: + patterns, tuned | 0.357 [0.304, 0.410] | 0.0438 [0.0285, 0.0662] | – | – | – |
| TabM: attributes | – | – | 0.230 [0.208, 0.253] | – | – |
| TabM: + both | 0.109 [0.078, 0.145] | 0.0335 [0.0257, 0.0443] | 0.228 [0.188, 0.272] | 0.760 [0.526, 0.870] | – |
| TabM: all 165 features | – | – | – | 0.748 [0.507, 0.861] | – |
| TabM: + patterns | 0.407 [0.348, 0.465] | 0.1117 [0.0759, 0.1575] | – | – | – |
| History transformer | 0.490 [0.422, 0.554] | 0.1589 [0.1092, 0.2193] | 0.480 [0.445, 0.515] | – | 0.0432 [0.0427, 0.0438] |
| History+patterns | 0.522 [0.453, 0.587] | 0.1694 [0.1149, 0.2351] | – | – | – |

## Paired comparisons

Difference in test PR-AUC (first model minus second) with its 95% interval and the *p*-value after Holm's adjustment over all comparisons.

| Dataset | Comparison | Difference | Seeds in favour | Adjusted p |
|---|---|---|---|---|
| HI-Small | GCN − MLP | -0.032 [-0.054, -0.016] | 0/10 | 0.013 |
| HI-Small | GIN − MLP | -0.013 [-0.032, +0.003] | 2/10 | 1.000 |
| HI-Small | GraphSAGE − MLP | +0.028 [+0.016, +0.042] | 10/10 | 0.013 |
| HI-Small | SAGE-dir − MLP | +0.027 [+0.011, +0.045] | 10/10 | 0.069 |
| HI-Small | GAT − MLP | +0.015 [+0.001, +0.031] | 8/10 | 1.000 |
| HI-Small | MLP+struct − MLP | +0.009 [-0.003, +0.022] | 10/10 | 1.000 |
| HI-Small | GAT+struct − GAT | +0.003 [-0.009, +0.014] | 5/10 | 1.000 |
| HI-Small | MAGAT − GAT+struct | -0.000 [-0.008, +0.007] | 3/10 | 1.000 |
| HI-Small | MAGAT-reach − GAT+struct | +0.003 [-0.004, +0.010] | 6/10 | 1.000 |
| HI-Small | VGAT − GAT+struct | +0.001 [-0.007, +0.009] | 6/10 | 1.000 |
| HI-Small | VGAT − MAGAT | +0.002 [-0.004, +0.008] | 7/10 | 1.000 |
| HI-Small | MAGAT-aux − MAGAT | +0.004 [-0.001, +0.010] | 8/10 | 1.000 |
| HI-Small | MAGAT − GAT | +0.002 [-0.008, +0.012] | 6/10 | 1.000 |
| HI-Small | VGAT − GAT | +0.004 [-0.009, +0.016] | 5/10 | 1.000 |
| HI-Small | GAT+struct − MLP+struct | +0.009 [-0.003, +0.020] | 9/10 | 1.000 |
| HI-Small | MAGAT − MLP+struct | +0.008 [-0.002, +0.019] | 8/10 | 1.000 |
| HI-Small | VGAT − MLP+struct | +0.010 [-0.002, +0.021] | 10/10 | 1.000 |
| HI-Small | MLP+struct − XGBoost: + both, tuned | -0.002 [-0.024, +0.013] | 5/10 | 1.000 |
| HI-Small | SAGE-dir − XGBoost: + both, tuned | +0.016 [-0.006, +0.033] | 10/10 | 1.000 |
| HI-Small | MAGAT − XGBoost: + both, tuned | +0.006 [-0.014, +0.019] | 9/10 | 1.000 |
| HI-Small | VGAT − XGBoost: + both, tuned | +0.008 [-0.012, +0.021] | 9/10 | 1.000 |
| HI-Small | TabM: + both − XGBoost: + both, tuned | +0.030 [+0.013, +0.043] | 10/10 | 0.062 |
| HI-Small | TabM: + patterns − XGBoost: + patterns, tuned | +0.050 [+0.034, +0.068] | 10/10 | 0.013 |
| HI-Small | History+patterns − XGBoost: + patterns, tuned | +0.165 [+0.133, +0.199] | 10/10 | 0.013 |
| HI-Small | XGBoost: + patterns, tuned − XGBoost: + both, tuned | +0.278 [+0.228, +0.325] | 10/10 | 0.013 |
| HI-Small | History transformer − MLP+struct | +0.413 [+0.351, +0.471] | 10/10 | 0.013 |
| HI-Small | History transformer − XGBoost: + patterns, tuned | +0.133 [+0.098, +0.169] | 10/10 | 0.013 |
| HI-Small | History+patterns − History transformer | +0.033 [+0.014, +0.053] | 10/10 | 0.052 |
| LI-Small | GCN − MLP | -0.0046 [-0.0081, -0.0013] | 0/10 | 0.737 |
| LI-Small | GIN − MLP | -0.0039 [-0.0080, -0.0002] | 0/10 | 1.000 |
| LI-Small | GraphSAGE − MLP | -0.0015 [-0.0038, +0.0010] | 3/10 | 1.000 |
| LI-Small | SAGE-dir − MLP | -0.0010 [-0.0035, +0.0008] | 2/10 | 1.000 |
| LI-Small | GAT − MLP | -0.0010 [-0.0038, +0.0013] | 3/10 | 1.000 |
| LI-Small | MLP+struct − MLP | +0.0003 [-0.0019, +0.0028] | 7/10 | 1.000 |
| LI-Small | GAT+struct − GAT | -0.0012 [-0.0040, +0.0021] | 2/10 | 1.000 |
| LI-Small | MAGAT − GAT+struct | -0.0002 [-0.0031, +0.0017] | 4/10 | 1.000 |
| LI-Small | MAGAT-reach − GAT+struct | -0.0005 [-0.0027, +0.0013] | 5/10 | 1.000 |
| LI-Small | VGAT − GAT+struct | -0.0011 [-0.0037, +0.0010] | 3/10 | 1.000 |
| LI-Small | VGAT − MAGAT | -0.0009 [-0.0023, +0.0010] | 3/10 | 1.000 |
| LI-Small | MAGAT-aux − MAGAT | +0.0012 [-0.0016, +0.0053] | 8/10 | 1.000 |
| LI-Small | MAGAT − GAT | -0.0014 [-0.0039, +0.0008] | 2/10 | 1.000 |
| LI-Small | VGAT − GAT | -0.0023 [-0.0047, +0.0004] | 1/10 | 1.000 |
| LI-Small | GAT+struct − MLP+struct | -0.0025 [-0.0062, +0.0008] | 1/10 | 1.000 |
| LI-Small | MAGAT − MLP+struct | -0.0027 [-0.0057, -0.0005] | 0/10 | 1.000 |
| LI-Small | VGAT − MLP+struct | -0.0035 [-0.0069, -0.0006] | 1/10 | 1.000 |
| LI-Small | MLP+struct − XGBoost: + both, tuned | +0.0071 [+0.0033, +0.0121] | 10/10 | 0.108 |
| LI-Small | SAGE-dir − XGBoost: + both, tuned | +0.0059 [+0.0018, +0.0102] | 10/10 | 0.635 |
| LI-Small | MAGAT − XGBoost: + both, tuned | +0.0045 [+0.0005, +0.0088] | 10/10 | 1.000 |
| LI-Small | VGAT − XGBoost: + both, tuned | +0.0036 [-0.0006, +0.0085] | 10/10 | 1.000 |
| LI-Small | TabM: + both − XGBoost: + both, tuned | +0.0111 [+0.0057, +0.0183] | 10/10 | 0.022 |
| LI-Small | TabM: + patterns − XGBoost: + patterns, tuned | +0.0679 [+0.0398, +0.1022] | 10/10 | 0.013 |
| LI-Small | History+patterns − XGBoost: + patterns, tuned | +0.1256 [+0.0784, +0.1808] | 10/10 | 0.013 |
| LI-Small | XGBoost: + patterns, tuned − XGBoost: + both, tuned | +0.0214 [+0.0063, +0.0420] | 10/10 | 0.367 |
| LI-Small | History transformer − MLP+struct | +0.1294 [+0.0819, +0.1871] | 10/10 | 0.013 |
| LI-Small | History transformer − XGBoost: + patterns, tuned | +0.1151 [+0.0712, +0.1671] | 10/10 | 0.013 |
| LI-Small | History+patterns − History transformer | +0.0105 [-0.0115, +0.0335] | 7/10 | 1.000 |
| TabFormer | GCN − MLP | -0.251 [-0.287, -0.212] | 0/10 | 0.013 |
| TabFormer | GIN − MLP | -0.161 [-0.204, -0.117] | 0/10 | 0.013 |
| TabFormer | GraphSAGE − MLP | -0.044 [-0.116, +0.024] | 5/10 | 1.000 |
| TabFormer | SAGE-dir − MLP | -0.023 [-0.068, +0.024] | 4/10 | 1.000 |
| TabFormer | GAT − MLP | +0.001 [-0.059, +0.067] | 4/10 | 1.000 |
| TabFormer | MLP+struct − MLP | +0.047 [-0.007, +0.116] | 5/10 | 1.000 |
| TabFormer | GAT+struct − GAT | +0.024 [-0.057, +0.100] | 6/10 | 1.000 |
| TabFormer | MAGAT − GAT+struct | -0.007 [-0.072, +0.057] | 6/10 | 1.000 |
| TabFormer | MAGAT-reach − GAT+struct | -0.003 [-0.066, +0.063] | 5/10 | 1.000 |
| TabFormer | MAGAT-motif4 − GAT+struct | -0.005 [-0.087, +0.076] | 5/10 | 1.000 |
| TabFormer | VGAT − GAT+struct | +0.012 [-0.029, +0.057] | 4/10 | 1.000 |
| TabFormer | VGAT − MAGAT | +0.019 [-0.016, +0.060] | 5/10 | 1.000 |
| TabFormer | MAGAT − GAT | +0.017 [-0.025, +0.060] | 6/10 | 1.000 |
| TabFormer | VGAT − GAT | +0.036 [-0.011, +0.077] | 7/10 | 1.000 |
| TabFormer | GAT+struct − MLP+struct | -0.021 [-0.113, +0.057] | 5/10 | 1.000 |
| TabFormer | MAGAT − MLP+struct | -0.028 [-0.086, +0.029] | 3/10 | 1.000 |
| TabFormer | VGAT − MLP+struct | -0.009 [-0.068, +0.045] | 6/10 | 1.000 |
| TabFormer | MLP+struct − XGBoost: + both, tuned | +0.097 [+0.042, +0.154] | 9/10 | 0.042 |
| TabFormer | SAGE-dir − XGBoost: + both, tuned | +0.027 [-0.020, +0.084] | 5/10 | 1.000 |
| TabFormer | MAGAT − XGBoost: + both, tuned | +0.068 [+0.033, +0.101] | 9/10 | 0.033 |
| TabFormer | VGAT − XGBoost: + both, tuned | +0.087 [+0.054, +0.121] | 10/10 | 0.013 |
| TabFormer | MLP+struct − XGBoost: attributes, tuned | -0.007 [-0.061, +0.048] | 4/10 | 1.000 |
| TabFormer | SAGE-dir − XGBoost: attributes, tuned | -0.076 [-0.122, -0.022] | 1/10 | 0.632 |
| TabFormer | MAGAT − XGBoost: attributes, tuned | -0.036 [-0.070, -0.002] | 1/10 | 1.000 |
| TabFormer | VGAT − XGBoost: attributes, tuned | -0.016 [-0.050, +0.018] | 3/10 | 1.000 |
| TabFormer | TabM: attributes − XGBoost: attributes, tuned | -0.094 [-0.108, -0.078] | 0/10 | 0.013 |
| TabFormer | TabM: + both − XGBoost: + both, tuned | +0.008 [-0.025, +0.043] | 7/10 | 1.000 |
| TabFormer | History transformer − XGBoost: attributes, tuned | +0.157 [+0.125, +0.188] | 10/10 | 0.013 |
| TabFormer | History transformer − MLP+struct | +0.164 [+0.093, +0.228] | 9/10 | 0.013 |
| Elliptic | GCN − MLP | -0.109 [-0.213, -0.037] | 1/10 | 0.144 |
| Elliptic | GIN − MLP | -0.118 [-0.238, -0.015] | 2/10 | 1.000 |
| Elliptic | GraphSAGE − MLP | -0.107 [-0.227, -0.024] | 1/10 | 1.000 |
| Elliptic | SAGE-dir − MLP | -0.111 [-0.258, -0.004] | 0/10 | 1.000 |
| Elliptic | GAT − MLP | -0.042 [-0.135, +0.017] | 1/10 | 1.000 |
| Elliptic | MLP+struct − MLP | -0.026 [-0.092, +0.031] | 3/10 | 1.000 |
| Elliptic | GAT+struct − GAT | -0.100 [-0.207, -0.009] | 1/10 | 1.000 |
| Elliptic | MAGAT − GAT+struct | -0.018 [-0.101, +0.069] | 3/10 | 1.000 |
| Elliptic | MAGAT-reach − GAT+struct | -0.040 [-0.115, +0.027] | 5/10 | 1.000 |
| Elliptic | VGAT − GAT+struct | +0.031 [-0.061, +0.123] | 5/10 | 1.000 |
| Elliptic | VGAT − MAGAT | +0.049 [-0.017, +0.121] | 7/10 | 1.000 |
| Elliptic | MAGAT − GAT | -0.118 [-0.223, -0.022] | 0/10 | 0.342 |
| Elliptic | VGAT − GAT | -0.069 [-0.159, -0.004] | 2/10 | 1.000 |
| Elliptic | GAT+struct − MLP+struct | -0.116 [-0.242, -0.009] | 1/10 | 1.000 |
| Elliptic | MAGAT − MLP+struct | -0.133 [-0.288, -0.013] | 2/10 | 1.000 |
| Elliptic | VGAT − MLP+struct | -0.084 [-0.211, -0.001] | 1/10 | 1.000 |
| Elliptic | MLP+struct − XGBoost: + both, tuned | -0.098 [-0.180, -0.034] | 0/10 | 0.062 |
| Elliptic | SAGE-dir − XGBoost: + both, tuned | -0.183 [-0.336, -0.086] | 0/10 | 0.033 |
| Elliptic | MAGAT − XGBoost: + both, tuned | -0.231 [-0.402, -0.088] | 0/10 | 0.033 |
| Elliptic | VGAT − XGBoost: + both, tuned | -0.182 [-0.340, -0.082] | 0/10 | 0.033 |
| Elliptic | MLP+struct − XGBoost: attributes, tuned | -0.092 [-0.173, -0.030] | 0/10 | 0.108 |
| Elliptic | SAGE-dir − XGBoost: attributes, tuned | -0.176 [-0.328, -0.078] | 0/10 | 0.062 |
| Elliptic | MAGAT − XGBoost: attributes, tuned | -0.225 [-0.395, -0.082] | 0/10 | 0.062 |
| Elliptic | VGAT − XGBoost: attributes, tuned | -0.176 [-0.334, -0.075] | 0/10 | 0.042 |
| Elliptic | TabM: + both − XGBoost: + both, tuned | -0.011 [-0.048, +0.014] | 0/10 | 1.000 |
| Elliptic | TabM: all 165 features − XGBoost: all 165 features, tuned | -0.037 [-0.089, -0.008] | 0/10 | 0.954 |
| Control | GCN − MLP | +0.0004 [-0.0001, +0.0008] | 7/10 | 1.000 |
| Control | GIN − MLP | +0.0000 [-0.0003, +0.0003] | 5/10 | 1.000 |
| Control | GraphSAGE − MLP | -0.0002 [-0.0006, +0.0001] | 2/10 | 1.000 |
| Control | SAGE-dir − MLP | -0.0006 [-0.0011, -0.0001] | 0/10 | 1.000 |
| Control | GAT − MLP | -0.0001 [-0.0004, +0.0002] | 4/10 | 1.000 |
| Control | MLP+struct − MLP | +0.0000 [-0.0003, +0.0003] | 4/10 | 1.000 |
| Control | GAT+struct − GAT | +0.0001 [-0.0002, +0.0004] | 5/10 | 1.000 |
| Control | MAGAT − GAT+struct | +0.0001 [-0.0001, +0.0003] | 6/10 | 1.000 |
| Control | MAGAT-reach − GAT+struct | +0.0001 [-0.0001, +0.0003] | 6/10 | 1.000 |
| Control | VGAT − GAT+struct | -0.0000 [-0.0002, +0.0002] | 4/10 | 1.000 |
| Control | VGAT − MAGAT | -0.0001 [-0.0003, +0.0001] | 3/10 | 1.000 |
| Control | MAGAT − GAT | +0.0001 [-0.0002, +0.0005] | 8/10 | 1.000 |
| Control | VGAT − GAT | +0.0000 [-0.0003, +0.0004] | 5/10 | 1.000 |
| Control | GAT+struct − MLP+struct | -0.0001 [-0.0004, +0.0002] | 4/10 | 1.000 |
| Control | MAGAT − MLP+struct | +0.0000 [-0.0003, +0.0003] | 4/10 | 1.000 |
| Control | VGAT − MLP+struct | -0.0001 [-0.0004, +0.0002] | 3/10 | 1.000 |
| Control | History transformer − MLP+struct | +0.0003 [-0.0001, +0.0008] | 3/3 | 1.000 |

## References added after the main experiment

`recent`: summary of the latest 64 transactions of both endpoints, the ones that the history transformer reads.

| Model | HI-Small | LI-Small | TabFormer | Elliptic |
|---|---|---|---|---|
| XGBoost: + both + patterns, tuned | 0.276 [0.223, 0.332] | 0.0464 [0.0291, 0.0729] | – | – |
| XGBoost: + recent transactions, tuned | 0.519 [0.448, 0.584] | 0.1606 [0.1100, 0.2219] | 0.717 [0.696, 0.737] | 0.751 [0.515, 0.863] |
| XGBoost: all inputs, tuned | 0.516 [0.444, 0.582] | 0.1260 [0.0856, 0.1777] | – | – |
| History transformer | 0.490 [0.421, 0.554] | 0.1589 [0.1091, 0.2211] | 0.480 [0.445, 0.515] | 0.485 [0.250, 0.694] |

Holm's adjustment within these comparisons and the direct tests below (26 in all), and jointly with the main family:

| Dataset | Comparison | Difference | Seeds in favour | Adjusted p | Jointly adjusted p |
|---|---|---|---|---|---|
| HI-Small | XGBoost: + both + patterns, tuned − XGBoost: + patterns, tuned | -0.081 [-0.118, -0.044] | 0/10 | 0.0026 | 0.0154 |
| HI-Small | XGBoost: + both + patterns, tuned − XGBoost: + both, tuned | +0.197 [+0.161, +0.230] | 10/10 | 0.0026 | 0.0154 |
| HI-Small | XGBoost: + recent transactions, tuned − XGBoost: + patterns, tuned | +0.161 [+0.127, +0.197] | 10/10 | 0.0026 | 0.0154 |
| HI-Small | History transformer − XGBoost: + both + patterns, tuned | +0.213 [+0.172, +0.258] | 10/10 | 0.0026 | 0.0154 |
| HI-Small | History transformer − XGBoost: + recent transactions, tuned | -0.029 [-0.050, -0.009] | 0/10 | 0.0408 | 0.5151 |
| HI-Small | History transformer − XGBoost: all inputs, tuned | -0.026 [-0.052, -0.001] | 0/10 | 0.1840 | 1.0000 |
| HI-Small | History+patterns − XGBoost: all inputs, tuned | +0.007 [-0.016, +0.029] | 8/10 | 1.0000 | 1.0000 |
| HI-Small | XGBoost: all inputs, tuned − XGBoost: + both + patterns, tuned | +0.239 [+0.203, +0.277] | 10/10 | 0.0026 | 0.0154 |
| LI-Small | XGBoost: + both + patterns, tuned − XGBoost: + patterns, tuned | +0.0026 [-0.0183, +0.0237] | 7/10 | 1.0000 | 1.0000 |
| LI-Small | XGBoost: + both + patterns, tuned − XGBoost: + both, tuned | +0.0240 [+0.0079, +0.0478] | 10/10 | 0.0060 | 0.0580 |
| LI-Small | XGBoost: + recent transactions, tuned − XGBoost: + patterns, tuned | +0.1168 [+0.0733, +0.1687] | 10/10 | 0.0026 | 0.0154 |
| LI-Small | History transformer − XGBoost: + both + patterns, tuned | +0.1125 [+0.0708, +0.1630] | 10/10 | 0.0026 | 0.0154 |
| LI-Small | History transformer − XGBoost: + recent transactions, tuned | -0.0017 [-0.0284, +0.0234] | 6/10 | 1.0000 | 1.0000 |
| LI-Small | History transformer − XGBoost: all inputs, tuned | +0.0329 [+0.0049, +0.0645] | 9/10 | 0.1337 | 1.0000 |
| LI-Small | History+patterns − XGBoost: all inputs, tuned | +0.0434 [+0.0139, +0.0772] | 10/10 | 0.0187 | 0.1802 |
| LI-Small | XGBoost: all inputs, tuned − XGBoost: + both + patterns, tuned | +0.0796 [+0.0515, +0.1149] | 10/10 | 0.0026 | 0.0154 |
| TabFormer | XGBoost: + recent transactions, tuned − XGBoost: attributes, tuned | +0.393 [+0.373, +0.413] | 10/10 | 0.0026 | 0.0154 |
| TabFormer | History transformer − XGBoost: + recent transactions, tuned | -0.236 [-0.268, -0.205] | 0/10 | 0.0026 | 0.0154 |
| Elliptic | XGBoost: + recent transactions, tuned − XGBoost: attributes, tuned | -0.014 [-0.025, -0.002] | 0/10 | 0.1572 | 1.0000 |
| Elliptic | History transformer − XGBoost: + recent transactions, tuned | -0.266 [-0.415, -0.103] | 0/10 | 0.0052 | 0.0476 |
| Elliptic | History transformer − XGBoost: attributes, tuned | -0.280 [-0.430, -0.119] | 0/10 | 0.0042 | 0.0372 |
| Elliptic | History transformer − XGBoost: all 165 features, tuned | -0.299 [-0.449, -0.136] | 0/10 | 0.0026 | 0.0154 |
| Elliptic | History transformer − MLP | -0.215 [-0.353, -0.067] | 2/10 | 0.0198 | 0.2288 |

## Direct tests of transfer

Effect on HI-Small minus the same effect on another dataset, in PR-AUC and as a log ratio of PR-AUC.

| Effect | Other dataset | Difference | p | Log ratio | p |
|---|---|---|---|---|---|
| GraphSAGE − MLP | LI-Small | +0.030 [+0.018, +0.044] | 0.0001 | +0.40 [+0.23, +0.56] | 0.0001 |
| GraphSAGE − MLP | TabFormer | +0.072 [+0.004, +0.145] | 0.0368 | +0.52 [+0.22, +0.87] | 0.0006 |
| GraphSAGE − MLP | Elliptic | +0.135 [+0.052, +0.256] | 0.0018 | +0.51 [+0.32, +0.83] | 0.0003 |
| SAGE-dir − MLP | LI-Small | +0.028 [+0.012, +0.047] | 0.0008 | +0.37 [+0.16, +0.58] | 0.0007 |
| SAGE-dir − MLP | TabFormer | +0.050 [+0.001, +0.098] | 0.0471 | +0.42 [+0.15, +0.69] | 0.0026 |
| SAGE-dir − MLP | Elliptic | +0.138 [+0.030, +0.287] | 0.0141 | +0.51 [+0.24, +0.89] | 0.0007 |
| GAT − MLP | LI-Small | +0.016 [+0.002, +0.032] | 0.0252 | +0.23 [+0.03, +0.44] | 0.0206 |
| GAT − MLP | TabFormer | +0.013 [-0.052, +0.074] | 0.6755 | +0.19 [-0.11, +0.48] | 0.2040 |
| GAT − MLP | Elliptic | +0.057 [-0.004, +0.150] | 0.0664 | +0.25 [+0.05, +0.51] | 0.0138 |
| GAT+struct − GAT | LI-Small | +0.004 [-0.008, +0.016] | 0.5970 | +0.08 [-0.11, +0.23] | 0.4592 |
| GAT+struct − GAT | TabFormer | -0.021 [-0.097, +0.061] | 0.5824 | -0.05 [-0.36, +0.27] | 0.6892 |
| GAT+struct − GAT | Elliptic | +0.103 [+0.010, +0.208] | 0.0137 | +0.20 [-0.03, +0.53] | 0.1145 |
| MAGAT − GAT+struct | LI-Small | -0.000 [-0.008, +0.007] | 0.9448 | +0.00 [-0.11, +0.13] | 0.9738 |
| MAGAT − GAT+struct | TabFormer | +0.007 [-0.058, +0.073] | 0.8485 | +0.02 [-0.23, +0.25] | 0.8864 |
| MAGAT − GAT+struct | Elliptic | +0.017 [-0.067, +0.101] | 0.5234 | +0.03 [-0.16, +0.25] | 0.6676 |
| VGAT − GAT+struct | LI-Small | +0.002 [-0.006, +0.010] | 0.6097 | +0.05 [-0.07, +0.18] | 0.4123 |
| VGAT − GAT+struct | TabFormer | -0.011 [-0.057, +0.031] | 0.6327 | -0.03 [-0.22, +0.13] | 0.7546 |
| VGAT − GAT+struct | Elliptic | -0.030 [-0.121, +0.062] | 0.7851 | -0.04 [-0.28, +0.16] | 0.8641 |

## Inductive and transductive evaluation

Windows used for the graph / for the node profiles; mean over five seeds.

| Dataset | Model | train/train | all/train | train/all | all/all |
|---|---|---|---|---|---|
| HI-Small | MLP | 0.069 | 0.069 | 0.257 | 0.257 |
| HI-Small | MLP+struct | 0.078 | 0.078 | 0.296 | 0.296 |
| HI-Small | GraphSAGE | 0.099 | 0.103 | 0.242 | 0.295 |
| HI-Small | SAGE-dir | 0.095 | 0.109 | 0.213 | 0.285 |
| HI-Small | GAT | 0.086 | 0.097 | 0.194 | 0.279 |
| HI-Small | GAT+struct | 0.089 | 0.097 | 0.219 | 0.314 |
| HI-Small | MAGAT | 0.084 | 0.102 | 0.221 | 0.311 |
| HI-Small | VGAT | 0.084 | 0.100 | 0.211 | 0.313 |
| HI-Small | XGBoost: + both | 0.063 | – | 0.199 | 0.199 |
| HI-Small | XGBoost: + both, tuned | 0.080 | – | 0.257 | 0.257 |
| LI-Small | MLP | 0.029 | 0.029 | 0.038 | 0.038 |
| LI-Small | MLP+struct | 0.029 | 0.029 | 0.057 | 0.057 |
| LI-Small | GraphSAGE | 0.027 | 0.030 | 0.039 | 0.047 |
| LI-Small | SAGE-dir | 0.028 | 0.031 | 0.037 | 0.048 |
| LI-Small | GAT | 0.029 | 0.029 | 0.038 | 0.060 |
| LI-Small | GAT+struct | 0.027 | 0.034 | 0.055 | 0.082 |
| LI-Small | MAGAT | 0.027 | 0.035 | 0.052 | 0.083 |
| LI-Small | VGAT | 0.027 | 0.034 | 0.056 | 0.083 |
| LI-Small | XGBoost: + both | 0.022 | – | 0.040 | 0.040 |
| LI-Small | XGBoost: + both, tuned | 0.021 | – | 0.041 | 0.041 |
| TabFormer | MLP | 0.255 | 0.255 | 0.243 | 0.243 |
| TabFormer | MLP+struct | 0.338 | 0.338 | 0.308 | 0.308 |
| TabFormer | GraphSAGE | 0.216 | 0.325 | 0.167 | 0.355 |
| TabFormer | SAGE-dir | 0.227 | 0.346 | 0.179 | 0.381 |
| TabFormer | GAT | 0.289 | 0.268 | 0.297 | 0.326 |
| TabFormer | GAT+struct | 0.259 | 0.176 | 0.233 | 0.300 |
| TabFormer | MAGAT | 0.304 | 0.236 | 0.203 | 0.292 |
| TabFormer | VGAT | 0.300 | 0.230 | 0.233 | 0.277 |
| TabFormer | XGBoost: + both | 0.169 | – | 0.250 | 0.250 |
| TabFormer | XGBoost: + both, tuned | 0.224 | – | 0.307 | 0.307 |

Difference between models under the same four settings:

| Dataset | Comparison | train/train | all/train | train/all | all/all |
|---|---|---|---|---|---|
| HI-Small | MAGAT − GAT | -0.003 [-0.013, +0.008] | +0.005 [-0.007, +0.017] | +0.028 [+0.007, +0.050] | +0.032 [+0.012, +0.054] |
| HI-Small | VGAT − GAT | -0.003 [-0.014, +0.008] | +0.003 [-0.009, +0.015] | +0.018 [-0.007, +0.040] | +0.034 [+0.016, +0.053] |
| HI-Small | GAT+struct − GAT | +0.002 [-0.008, +0.012] | -0.000 [-0.017, +0.014] | +0.025 [+0.003, +0.047] | +0.035 [+0.018, +0.054] |
| HI-Small | MAGAT − GAT+struct | -0.005 [-0.012, +0.001] | +0.006 [-0.003, +0.014] | +0.003 [-0.008, +0.014] | -0.003 [-0.015, +0.009] |
| HI-Small | VGAT − GAT+struct | -0.005 [-0.014, +0.002] | +0.003 [-0.004, +0.011] | -0.007 [-0.024, +0.010] | -0.001 [-0.013, +0.012] |
| HI-Small | MAGAT − MLP+struct | +0.005 [-0.006, +0.017] | +0.024 [+0.013, +0.037] | -0.074 [-0.096, -0.053] | +0.016 [-0.003, +0.035] |
| HI-Small | VGAT − MLP+struct | +0.005 [-0.007, +0.017] | +0.022 [+0.011, +0.035] | -0.084 [-0.112, -0.059] | +0.018 [-0.002, +0.038] |
| LI-Small | MAGAT − GAT | -0.002 [-0.005, +0.001] | +0.006 [+0.001, +0.014] | +0.014 [+0.006, +0.026] | +0.023 [+0.008, +0.041] |
| LI-Small | VGAT − GAT | -0.002 [-0.005, +0.002] | +0.004 [-0.001, +0.013] | +0.018 [+0.006, +0.034] | +0.023 [+0.005, +0.044] |
| LI-Small | GAT+struct − GAT | -0.002 [-0.005, +0.001] | +0.004 [-0.000, +0.013] | +0.017 [+0.007, +0.031] | +0.021 [+0.007, +0.040] |
| LI-Small | MAGAT − GAT+struct | +0.000 [-0.003, +0.003] | +0.002 [-0.004, +0.007] | -0.003 [-0.010, +0.003] | +0.001 [-0.006, +0.009] |
| LI-Small | VGAT − GAT+struct | +0.000 [-0.002, +0.003] | -0.000 [-0.005, +0.006] | +0.001 [-0.007, +0.010] | +0.002 [-0.013, +0.016] |
| LI-Small | MAGAT − MLP+struct | -0.003 [-0.006, +0.001] | +0.006 [+0.000, +0.013] | -0.005 [-0.018, +0.007] | +0.026 [+0.006, +0.049] |
| LI-Small | VGAT − MLP+struct | -0.003 [-0.007, +0.001] | +0.004 [-0.002, +0.013] | -0.001 [-0.015, +0.014] | +0.026 [+0.010, +0.047] |
| TabFormer | MAGAT − GAT | +0.015 [-0.042, +0.080] | -0.032 [-0.088, +0.025] | -0.094 [-0.124, -0.063] | -0.033 [-0.095, +0.033] |
| TabFormer | VGAT − GAT | +0.011 [-0.057, +0.074] | -0.038 [-0.092, +0.018] | -0.065 [-0.102, -0.030] | -0.049 [-0.078, -0.020] |
| TabFormer | GAT+struct − GAT | -0.030 [-0.146, +0.082] | -0.092 [-0.158, -0.034] | -0.065 [-0.099, -0.025] | -0.025 [-0.051, +0.001] |
| TabFormer | MAGAT − GAT+struct | +0.045 [-0.038, +0.123] | +0.061 [+0.016, +0.103] | -0.029 [-0.070, +0.012] | -0.008 [-0.066, +0.049] |
| TabFormer | VGAT − GAT+struct | +0.041 [-0.029, +0.111] | +0.054 [+0.008, +0.100] | +0.000 [-0.055, +0.044] | -0.024 [-0.052, +0.004] |
| TabFormer | MAGAT − MLP+struct | -0.033 [-0.103, +0.027] | -0.101 [-0.157, -0.052] | -0.105 [-0.145, -0.063] | -0.016 [-0.076, +0.032] |
| TabFormer | VGAT − MLP+struct | -0.037 [-0.120, +0.032] | -0.108 [-0.166, -0.052] | -0.075 [-0.132, -0.032] | -0.031 [-0.065, -0.009] |

## Rolling windows on TabFormer

`@nochip`: without the chip and swipe indicators.

| Model | Window 1 | Window 2 | Window 3 | Window 4 | Window 5 |
|---|---|---|---|---|---|
| MLP | 0.784 | 0.727 | 0.679 | 0.084 | 0.264 |
| MLP+struct | 0.786 | 0.746 | 0.705 | 0.110 | 0.317 |
| GraphSAGE | 0.709 | 0.685 | 0.624 | 0.089 | 0.140 |
| SAGE-dir | 0.751 | 0.712 | 0.649 | 0.116 | 0.172 |
| GAT | 0.734 | 0.714 | 0.669 | 0.163 | 0.237 |
| GAT+struct | 0.736 | 0.732 | 0.669 | 0.143 | 0.255 |
| MAGAT | 0.723 | 0.720 | 0.672 | 0.155 | 0.272 |
| VGAT | 0.726 | 0.716 | 0.674 | 0.196 | 0.288 |
| XGBoost: attributes, tuned | 0.635 | 0.718 | 0.719 | 0.031 | 0.066 |
| XGBoost: + both, tuned | 0.795 | 0.859 | 0.839 | 0.013 | 0.051 |
| XGBoost: + recent transactions, tuned | 0.949 | 0.955 | 0.907 | 0.395 | 0.354 |
| History transformer | 0.933 | 0.856 | 0.837 | 0.047 | 0.176 |
| XGBoost: attributes, tuned @nochip | 0.562 | 0.719 | 0.722 | 0.298 | 0.201 |
| XGBoost: + both, tuned @nochip | 0.753 | 0.859 | 0.841 | 0.101 | 0.245 |
| MLP @nochip | 0.793 | 0.807 | 0.758 | 0.202 | 0.368 |
| MLP+struct @nochip | 0.792 | 0.809 | 0.785 | 0.208 | 0.376 |
| SAGE-dir @nochip | 0.736 | 0.764 | 0.702 | 0.101 | 0.277 |
| GAT @nochip | 0.726 | 0.736 | 0.725 | 0.128 | 0.275 |
| GAT+struct @nochip | 0.721 | 0.767 | 0.734 | 0.131 | 0.348 |
| MAGAT @nochip | 0.714 | 0.760 | 0.747 | 0.178 | 0.322 |
| VGAT @nochip | 0.716 | 0.761 | 0.757 | 0.201 | 0.320 |
| History transformer @nochip | 0.928 | 0.941 | 0.896 | 0.359 | 0.582 |
| GraphSAGE @nochip | 0.691 | 0.726 | 0.672 | 0.095 | 0.209 |
| XGBoost: + recent transactions, tuned @nochip | 0.951 | 0.956 | 0.900 | 0.627 | 0.567 |

## Equal tuning

Shared configuration → after 30 trials per model.

| Dataset | Model | Test PR-AUC |
|---|---|---|
| Elliptic | MLP+struct | 0.674 → 0.631 |
| Elliptic | SAGE-dir | 0.589 → 0.605 |
| Elliptic | GAT+struct | 0.558 → 0.661 |
| Elliptic | MAGAT | 0.540 → 0.610 |
| Elliptic | VGAT | 0.589 → 0.635 |
| TabFormer | MLP+struct | 0.317 → 0.292 |
| TabFormer | SAGE-dir | 0.247 → 0.277 |
| TabFormer | GAT+struct | 0.295 → 0.261 |
| TabFormer | MAGAT | 0.288 → 0.354 |
| TabFormer | VGAT | 0.307 → 0.341 |
| HI-Small | MLP+struct | 0.077 → 0.069 |
| HI-Small | SAGE-dir | 0.096 → 0.086 |
| HI-Small | GAT+struct | 0.086 → 0.072 |
| HI-Small | MAGAT | 0.085 → 0.080 |
| HI-Small | VGAT | 0.087 → 0.062 |
| LI-Small | MLP+struct | 0.0295 → 0.0287 |
| LI-Small | SAGE-dir | 0.0282 → 0.0245 |
| LI-Small | GAT+struct | 0.0270 → 0.0279 |
| LI-Small | MAGAT | 0.0269 → 0.0265 |
| LI-Small | VGAT | 0.0260 → 0.0277 |

Differences between the tuned models, unadjusted intervals:

| Dataset | Comparison | Difference |
|---|---|---|
| Elliptic | MAGAT − GAT+struct | -0.052 [-0.138, +0.006] |
| Elliptic | VGAT − GAT+struct | -0.026 [-0.085, +0.022] |
| Elliptic | VGAT − MLP+struct | +0.004 [-0.097, +0.080] |
| Elliptic | MAGAT − MLP+struct | -0.021 [-0.149, +0.076] |
| Elliptic | SAGE-dir − MLP+struct | -0.026 [-0.139, +0.054] |
| Elliptic | MLP+struct − XGBoost: + both, tuned | -0.141 [-0.230, -0.062] |
| Elliptic | MLP+struct − XGBoost: attributes, tuned | -0.134 [-0.222, -0.058] |
| Elliptic | SAGE-dir − XGBoost: + both, tuned | -0.167 [-0.320, -0.076] |
| Elliptic | SAGE-dir − XGBoost: attributes, tuned | -0.160 [-0.313, -0.070] |
| Elliptic | GAT+struct − XGBoost: + both, tuned | -0.110 [-0.221, -0.043] |
| Elliptic | GAT+struct − XGBoost: attributes, tuned | -0.104 [-0.214, -0.036] |
| Elliptic | MAGAT − XGBoost: + both, tuned | -0.162 [-0.311, -0.061] |
| Elliptic | MAGAT − XGBoost: attributes, tuned | -0.156 [-0.305, -0.054] |
| Elliptic | VGAT − XGBoost: + both, tuned | -0.136 [-0.263, -0.062] |
| Elliptic | VGAT − XGBoost: attributes, tuned | -0.130 [-0.257, -0.056] |
| TabFormer | MAGAT − GAT+struct | +0.093 [+0.045, +0.140] |
| TabFormer | VGAT − GAT+struct | +0.080 [+0.049, +0.112] |
| TabFormer | VGAT − MLP+struct | +0.049 [+0.007, +0.091] |
| TabFormer | MAGAT − MLP+struct | +0.062 [+0.017, +0.111] |
| TabFormer | SAGE-dir − MLP+struct | -0.015 [-0.058, +0.025] |
| TabFormer | MLP+struct − XGBoost: + both, tuned | +0.072 [+0.039, +0.105] |
| TabFormer | MLP+struct − XGBoost: attributes, tuned | -0.032 [-0.065, +0.002] |
| TabFormer | SAGE-dir − XGBoost: + both, tuned | +0.057 [+0.009, +0.102] |
| TabFormer | SAGE-dir − XGBoost: attributes, tuned | -0.047 [-0.094, -0.002] |
| TabFormer | GAT+struct − XGBoost: + both, tuned | +0.041 [+0.014, +0.067] |
| TabFormer | GAT+struct − XGBoost: attributes, tuned | -0.063 [-0.093, -0.034] |
| TabFormer | MAGAT − XGBoost: + both, tuned | +0.134 [+0.089, +0.181] |
| TabFormer | MAGAT − XGBoost: attributes, tuned | +0.030 [-0.014, +0.077] |
| TabFormer | VGAT − XGBoost: + both, tuned | +0.121 [+0.089, +0.154] |
| TabFormer | VGAT − XGBoost: attributes, tuned | +0.017 [-0.021, +0.057] |
| HI-Small | MAGAT − GAT+struct | +0.008 [+0.001, +0.014] |
| HI-Small | VGAT − GAT+struct | -0.010 [-0.020, -0.001] |
| HI-Small | VGAT − MLP+struct | -0.007 [-0.019, +0.003] |
| HI-Small | MAGAT − MLP+struct | +0.010 [-0.003, +0.023] |
| HI-Small | SAGE-dir − MLP+struct | +0.017 [+0.002, +0.033] |
| HI-Small | MLP+struct − XGBoost: + both, tuned | -0.010 [-0.032, +0.006] |
| HI-Small | SAGE-dir − XGBoost: + both, tuned | +0.007 [-0.016, +0.023] |
| HI-Small | GAT+struct − XGBoost: + both, tuned | -0.008 [-0.028, +0.006] |
| HI-Small | MAGAT − XGBoost: + both, tuned | +0.000 [-0.020, +0.013] |
| HI-Small | VGAT − XGBoost: + both, tuned | -0.018 [-0.040, -0.002] |
| LI-Small | MAGAT − GAT+struct | -0.0014 [-0.0048, +0.0024] |
| LI-Small | VGAT − GAT+struct | -0.0002 [-0.0033, +0.0030] |
| LI-Small | VGAT − MLP+struct | -0.0010 [-0.0048, +0.0027] |
| LI-Small | MAGAT − MLP+struct | -0.0022 [-0.0063, +0.0018] |
| LI-Small | SAGE-dir − MLP+struct | -0.0042 [-0.0082, -0.0006] |
| LI-Small | MLP+struct − XGBoost: + both, tuned | +0.0063 [+0.0026, +0.0107] |
| LI-Small | SAGE-dir − XGBoost: + both, tuned | +0.0021 [-0.0022, +0.0070] |
| LI-Small | GAT+struct − XGBoost: + both, tuned | +0.0055 [+0.0018, +0.0097] |
| LI-Small | MAGAT − XGBoost: + both, tuned | +0.0041 [+0.0004, +0.0084] |
| LI-Small | VGAT − XGBoost: + both, tuned | +0.0053 [+0.0006, +0.0108] |

Gates on TabFormer with both models at the same tuned configuration:

| Gated model | Configuration selected for | Difference to GAT+struct |
|---|---|---|
| MAGAT | GAT+struct | +0.045 [+0.020, +0.072] |
| MAGAT | MAGAT | +0.016 [-0.023, +0.057] |
| MAGAT | VGAT | -0.004 [-0.056, +0.046] |
| VGAT | GAT+struct | +0.006 [-0.025, +0.041] |
| VGAT | MAGAT | -0.007 [-0.044, +0.036] |
| VGAT | VGAT | -0.001 [-0.041, +0.041] |

## Protocol on AMLworld

Minority-class F1 (%) and PR-AUC over five seeds, with the post-simulation tail removed or kept.

| Dataset | Graph, tail | Model | F1 | PR-AUC |
|---|---|---|---|---|
| HI-Small | frozen, without tail | MLP | 9.4 | 0.069 [0.049, 0.096] |
| HI-Small | frozen, without tail | MLP+struct | 10.6 | 0.078 [0.054, 0.109] |
| HI-Small | frozen, without tail | GraphSAGE | 14.1 | 0.099 [0.074, 0.131] |
| HI-Small | frozen, without tail | SAGE-dir | 13.6 | 0.095 [0.070, 0.127] |
| HI-Small | frozen, without tail | GAT | 13.1 | 0.086 [0.062, 0.118] |
| HI-Small | frozen, without tail | GAT+struct | 11.4 | 0.089 [0.062, 0.121] |
| HI-Small | frozen, without tail | MAGAT | 10.0 | 0.084 [0.058, 0.115] |
| HI-Small | frozen, without tail | VGAT | 10.8 | 0.084 [0.058, 0.114] |
| HI-Small | frozen, without tail | XGBoost: attributes | 8.3 | 0.034 [0.028, 0.042] |
| HI-Small | frozen, without tail | XGBoost: + both, tuned | 10.7 | 0.080 [0.049, 0.121] |
| HI-Small | frozen, without tail | XGBoost: + patterns, tuned | 42.6 | 0.355 [0.302, 0.408] |
| HI-Small | frozen, without tail | TabM: + patterns | 44.6 | 0.409 [0.350, 0.466] |
| HI-Small | frozen, without tail | History transformer | 51.2 | 0.489 [0.422, 0.552] |
| HI-Small | frozen, without tail | History+patterns | 53.4 | 0.526 [0.456, 0.590] |
| HI-Small | frozen, with tail | MLP | 13.1 | 0.103 [0.078, 0.134] |
| HI-Small | frozen, with tail | MLP+struct | 13.9 | 0.110 [0.083, 0.143] |
| HI-Small | frozen, with tail | GraphSAGE | 20.4 | 0.160 [0.130, 0.194] |
| HI-Small | frozen, with tail | SAGE-dir | 19.7 | 0.153 [0.122, 0.188] |
| HI-Small | frozen, with tail | GAT | 17.9 | 0.135 [0.105, 0.172] |
| HI-Small | frozen, with tail | GAT+struct | 13.7 | 0.120 [0.090, 0.154] |
| HI-Small | frozen, with tail | MAGAT | 11.9 | 0.114 [0.085, 0.148] |
| HI-Small | frozen, with tail | VGAT | 13.8 | 0.114 [0.086, 0.148] |
| HI-Small | frozen, with tail | XGBoost: attributes | 15.8 | 0.069 [0.059, 0.081] |
| HI-Small | frozen, with tail | XGBoost: + both, tuned | 12.2 | 0.105 [0.070, 0.152] |
| HI-Small | frozen, with tail | XGBoost: + patterns, tuned | 55.9 | 0.515 [0.460, 0.568] |
| HI-Small | frozen, with tail | TabM: + patterns | 58.0 | 0.574 [0.517, 0.626] |
| HI-Small | frozen, with tail | History transformer | 66.8 | 0.672 [0.613, 0.723] |
| HI-Small | frozen, with tail | History+patterns | 67.4 | 0.697 [0.636, 0.749] |
| HI-Small | daily, without tail | MLP | 16.0 | 0.104 [0.077, 0.139] |
| HI-Small | daily, without tail | MLP+struct | 15.2 | 0.106 [0.077, 0.142] |
| HI-Small | daily, without tail | GraphSAGE | 21.0 | 0.162 [0.127, 0.203] |
| HI-Small | daily, without tail | SAGE-dir | 20.3 | 0.154 [0.120, 0.194] |
| HI-Small | daily, without tail | GAT | 19.5 | 0.146 [0.109, 0.189] |
| HI-Small | daily, without tail | GAT+struct | 21.3 | 0.153 [0.117, 0.193] |
| HI-Small | daily, without tail | MAGAT | 22.3 | 0.166 [0.129, 0.206] |
| HI-Small | daily, without tail | VGAT | 21.0 | 0.154 [0.119, 0.192] |
| HI-Small | daily, with tail | MLP | 23.8 | 0.186 [0.146, 0.232] |
| HI-Small | daily, with tail | MLP+struct | 23.3 | 0.190 [0.150, 0.235] |
| HI-Small | daily, with tail | GraphSAGE | 30.7 | 0.275 [0.231, 0.322] |
| HI-Small | daily, with tail | SAGE-dir | 30.0 | 0.261 [0.219, 0.305] |
| HI-Small | daily, with tail | GAT | 29.6 | 0.251 [0.203, 0.303] |
| HI-Small | daily, with tail | GAT+struct | 30.4 | 0.256 [0.211, 0.302] |
| HI-Small | daily, with tail | MAGAT | 32.5 | 0.279 [0.232, 0.326] |
| HI-Small | daily, with tail | VGAT | 31.2 | 0.265 [0.223, 0.310] |
| HI-Small | transaction, without tail | Transaction GNN, frozen graph | 11.9 | 0.103 [0.070, 0.141] |
| HI-Small | transaction, without tail | Transaction GNN, daily updates | 22.6 | 0.205 [0.154, 0.260] |
| HI-Small | transaction, without tail | Transaction GNN, benchmark protocol | 43.6 | 0.436 [0.367, 0.502] |
| HI-Small | transaction, with tail | Transaction GNN, frozen graph | 12.4 | 0.114 [0.083, 0.150] |
| HI-Small | transaction, with tail | Transaction GNN, daily updates | 38.5 | 0.382 [0.325, 0.439] |
| HI-Small | transaction, with tail | Transaction GNN, benchmark protocol | 57.4 | 0.595 [0.537, 0.650] |
| LI-Small | frozen, without tail | MLP | 8.3 | 0.029 [0.023, 0.038] |
| LI-Small | frozen, without tail | MLP+struct | 8.5 | 0.029 [0.023, 0.039] |
| LI-Small | frozen, without tail | GraphSAGE | 8.1 | 0.027 [0.021, 0.036] |
| LI-Small | frozen, without tail | SAGE-dir | 8.1 | 0.028 [0.022, 0.036] |
| LI-Small | frozen, without tail | GAT | 8.3 | 0.029 [0.022, 0.037] |
| LI-Small | frozen, without tail | GAT+struct | 8.0 | 0.027 [0.021, 0.035] |
| LI-Small | frozen, without tail | MAGAT | 8.2 | 0.027 [0.021, 0.035] |
| LI-Small | frozen, without tail | VGAT | 7.8 | 0.027 [0.021, 0.035] |
| LI-Small | frozen, without tail | XGBoost: attributes | 2.9 | 0.010 [0.007, 0.013] |
| LI-Small | frozen, without tail | XGBoost: + both, tuned | 6.7 | 0.021 [0.015, 0.029] |
| LI-Small | frozen, without tail | XGBoost: + patterns, tuned | 9.1 | 0.045 [0.028, 0.070] |
| LI-Small | frozen, without tail | TabM: + patterns | 16.0 | 0.111 [0.075, 0.158] |
| LI-Small | frozen, without tail | History transformer | 21.7 | 0.164 [0.113, 0.226] |
| LI-Small | frozen, without tail | History+patterns | 22.4 | 0.174 [0.117, 0.242] |
| LI-Small | frozen, with tail | MLP | 8.2 | 0.031 [0.024, 0.039] |
| LI-Small | frozen, with tail | MLP+struct | 8.4 | 0.030 [0.023, 0.038] |
| LI-Small | frozen, with tail | GraphSAGE | 8.0 | 0.028 [0.022, 0.036] |
| LI-Small | frozen, with tail | SAGE-dir | 8.2 | 0.029 [0.023, 0.037] |
| LI-Small | frozen, with tail | GAT | 8.3 | 0.030 [0.024, 0.037] |
| LI-Small | frozen, with tail | GAT+struct | 8.1 | 0.028 [0.022, 0.038] |
| LI-Small | frozen, with tail | MAGAT | 8.2 | 0.028 [0.022, 0.036] |
| LI-Small | frozen, with tail | VGAT | 8.0 | 0.028 [0.022, 0.037] |
| LI-Small | frozen, with tail | XGBoost: attributes | 4.1 | 0.015 [0.011, 0.020] |
| LI-Small | frozen, with tail | XGBoost: + both, tuned | 6.9 | 0.022 [0.016, 0.030] |
| LI-Small | frozen, with tail | XGBoost: + patterns, tuned | 12.5 | 0.073 [0.047, 0.107] |
| LI-Small | frozen, with tail | TabM: + patterns | 25.0 | 0.200 [0.141, 0.265] |
| LI-Small | frozen, with tail | History transformer | 32.4 | 0.263 [0.191, 0.342] |
| LI-Small | frozen, with tail | History+patterns | 33.5 | 0.286 [0.206, 0.373] |
| LI-Small | daily, without tail | MLP | 8.6 | 0.032 [0.025, 0.041] |
| LI-Small | daily, without tail | MLP+struct | 8.9 | 0.033 [0.025, 0.043] |
| LI-Small | daily, without tail | GraphSAGE | 9.1 | 0.035 [0.027, 0.046] |
| LI-Small | daily, without tail | SAGE-dir | 8.6 | 0.033 [0.026, 0.044] |
| LI-Small | daily, without tail | GAT | 8.8 | 0.032 [0.025, 0.042] |
| LI-Small | daily, without tail | GAT+struct | 8.5 | 0.036 [0.028, 0.050] |
| LI-Small | daily, without tail | MAGAT | 8.4 | 0.034 [0.026, 0.045] |
| LI-Small | daily, without tail | VGAT | 8.2 | 0.036 [0.026, 0.050] |
| LI-Small | daily, with tail | MLP | 9.2 | 0.036 [0.028, 0.046] |
| LI-Small | daily, with tail | MLP+struct | 9.4 | 0.037 [0.029, 0.048] |
| LI-Small | daily, with tail | GraphSAGE | 10.0 | 0.042 [0.032, 0.056] |
| LI-Small | daily, with tail | SAGE-dir | 9.2 | 0.041 [0.031, 0.055] |
| LI-Small | daily, with tail | GAT | 9.5 | 0.039 [0.031, 0.051] |
| LI-Small | daily, with tail | GAT+struct | 9.7 | 0.046 [0.034, 0.063] |
| LI-Small | daily, with tail | MAGAT | 9.7 | 0.043 [0.032, 0.058] |
| LI-Small | daily, with tail | VGAT | 9.8 | 0.049 [0.034, 0.072] |
| LI-Small | transaction, without tail | Transaction GNN, frozen graph | 8.5 | 0.043 [0.027, 0.069] |
| LI-Small | transaction, without tail | Transaction GNN, daily updates | 9.0 | 0.047 [0.030, 0.074] |
| LI-Small | transaction, without tail | Transaction GNN, benchmark protocol | 12.4 | 0.073 [0.045, 0.110] |
| LI-Small | transaction, with tail | Transaction GNN, frozen graph | 9.7 | 0.051 [0.034, 0.077] |
| LI-Small | transaction, with tail | Transaction GNN, daily updates | 12.7 | 0.081 [0.054, 0.117] |
| LI-Small | transaction, with tail | Transaction GNN, benchmark protocol | 18.3 | 0.118 [0.078, 0.168] |

## Planted leak in the control

| Model and leak | Test PR-AUC | Gain |
|---|---|---|
| `mlp` | 0.0431 [0.0424, 0.0437] | – |
| `sage` | 0.0427 [0.0421, 0.0433] | – |
| `gat` | 0.0428 [0.0422, 0.0434] | – |
| `vgat` | 0.0428 [0.0422, 0.0435] | – |
| `mlp@graph1` | 0.0384 [0.0378, 0.0390] | -0.0046 [-0.0053, -0.0039] |
| `sage@graph1` | 0.2275 [0.2235, 0.2317] | +0.1848 [+0.1809, +0.1888] |
| `gat@graph1` | 0.2128 [0.2091, 0.2167] | +0.1700 [+0.1666, +0.1737] |
| `vgat@graph1` | 0.2158 [0.2100, 0.2222] | +0.1729 [+0.1674, +0.1792] |
| `mlp@profile0.01` | 0.0465 [0.0458, 0.0474] | +0.0035 [+0.0028, +0.0042] |
| `sage@profile0.01` | 0.0462 [0.0455, 0.0471] | +0.0035 [+0.0029, +0.0042] |
| `gat@profile0.01` | 0.0465 [0.0457, 0.0473] | +0.0037 [+0.0030, +0.0044] |
| `vgat@profile0.01` | 0.0465 [0.0457, 0.0474] | +0.0037 [+0.0031, +0.0043] |
| `mlp@profile0.1` | 0.0692 [0.0675, 0.0711] | +0.0262 [+0.0245, +0.0280] |
| `sage@profile0.1` | 0.0688 [0.0672, 0.0705] | +0.0260 [+0.0246, +0.0277] |
| `gat@profile0.1` | 0.0694 [0.0679, 0.0711] | +0.0266 [+0.0252, +0.0283] |
| `vgat@profile0.1` | 0.0689 [0.0674, 0.0706] | +0.0261 [+0.0246, +0.0276] |
| `mlp@profile1` | 0.3393 [0.3350, 0.3438] | +0.2963 [+0.2920, +0.3006] |
| `sage@profile1` | 0.3826 [0.3773, 0.3883] | +0.3399 [+0.3347, +0.3455] |
| `gat@profile1` | 0.3838 [0.3781, 0.3895] | +0.3410 [+0.3353, +0.3467] |
| `vgat@profile1` | 0.3775 [0.3725, 0.3828] | +0.3347 [+0.3298, +0.3399] |
| `mlp@graph0.1` | 0.0420 [0.0414, 0.0427] | -0.0011 [-0.0017, -0.0004] |
| `sage@graph0.1` | 0.0629 [0.0616, 0.0643] | +0.0202 [+0.0190, +0.0215] |
| `gat@graph0.1` | 0.0647 [0.0633, 0.0662] | +0.0219 [+0.0206, +0.0233] |
| `vgat@graph0.1` | 0.0643 [0.0629, 0.0658] | +0.0214 [+0.0202, +0.0228] |

## Planted follow-up transactions in the control

`@futureX_W`: the frauds of a share X are followed by three unlabelled transfers of the sender; graph and profiles from window W.

| Model and windows | Test PR-AUC | Gain over the training window |
|---|---|---|
| `mlp` | 0.0431 [0.0424, 0.0437] | – |
| `sage` | 0.0427 [0.0421, 0.0433] | – |
| `gat` | 0.0428 [0.0422, 0.0434] | – |
| `vgat` | 0.0428 [0.0422, 0.0435] | – |
| `mlp@all` | 0.0431 [0.0425, 0.0437] | +0.0000 [-0.0006, +0.0006] |
| `sage@all` | 0.0432 [0.0426, 0.0438] | +0.0005 [+0.0001, +0.0009] |
| `gat@all` | 0.0432 [0.0426, 0.0438] | +0.0004 [-0.0001, +0.0009] |
| `vgat@all` | 0.0433 [0.0427, 0.0440] | +0.0005 [-0.0000, +0.0010] |
| `mlp@future1_all` | 0.0859 [0.0843, 0.0875] | +0.0428 [+0.0414, +0.0443] |
| `sage@future1_all` | 0.0858 [0.0842, 0.0875] | +0.0431 [+0.0417, +0.0445] |
| `gat@future1_all` | 0.0860 [0.0845, 0.0877] | +0.0432 [+0.0419, +0.0447] |
| `vgat@future1_all` | 0.1051 [0.1033, 0.1070] | +0.0623 [+0.0607, +0.0639] |
| `mlp@future1_train` | 0.0385 [0.0379, 0.0391] | -0.0046 [-0.0050, -0.0041] |
| `sage@future1_train` | 0.0385 [0.0380, 0.0391] | -0.0042 [-0.0047, -0.0037] |
| `gat@future1_train` | 0.0383 [0.0377, 0.0389] | -0.0045 [-0.0051, -0.0039] |
| `vgat@future1_train` | 0.0380 [0.0374, 0.0386] | -0.0049 [-0.0053, -0.0044] |
| `mlp@future0.1_all` | 0.0459 [0.0451, 0.0466] | +0.0028 [+0.0023, +0.0033] |
| `sage@future0.1_all` | 0.0459 [0.0452, 0.0467] | +0.0032 [+0.0027, +0.0038] |
| `gat@future0.1_all` | 0.0456 [0.0449, 0.0463] | +0.0028 [+0.0023, +0.0033] |
| `vgat@future0.1_all` | 0.0476 [0.0469, 0.0484] | +0.0048 [+0.0042, +0.0055] |
| `mlp@future0.01_all` | 0.0432 [0.0425, 0.0438] | +0.0001 [-0.0005, +0.0006] |
| `sage@future0.01_all` | 0.0433 [0.0427, 0.0440] | +0.0006 [+0.0002, +0.0010] |
| `gat@future0.01_all` | 0.0432 [0.0426, 0.0438] | +0.0004 [-0.0000, +0.0009] |
| `vgat@future0.01_all` | 0.0432 [0.0426, 0.0439] | +0.0004 [-0.0001, +0.0009] |

## Stopping rule and skip connection on TabFormer

`@p40`: patience of 40 instead of 200 gradient steps. `@epoch`: batches of 32,768 with ten legitimate rows per fraud and a patience of six epochs (42 steps). `@noskip`: attention layer without its skip connection.

| Model | Test PR-AUC | Range | Change |
|---|---|---|---|
| `mlp` | 0.270 [0.232, 0.308] | 0.166–0.353 | – |
| `gat` | 0.271 [0.222, 0.320] | 0.150–0.368 | – |
| `gat_struct` | 0.295 [0.236, 0.351] | 0.126–0.394 | – |
| `magat` | 0.288 [0.249, 0.326] | 0.194–0.328 | – |
| `vgat` | 0.307 [0.271, 0.345] | 0.255–0.369 | – |
| `mlp@p40` | 0.283 [0.228, 0.331] | 0.094–0.379 | +0.013 [-0.037, +0.052] |
| `gat@p40` | 0.309 [0.271, 0.349] | 0.236–0.383 | +0.038 [+0.010, +0.070] |
| `gat_struct@p40` | 0.314 [0.268, 0.360] | 0.224–0.395 | +0.018 [-0.023, +0.053] |
| `magat@p40` | 0.301 [0.266, 0.337] | 0.230–0.340 | +0.013 [-0.012, +0.041] |
| `vgat@p40` | 0.303 [0.259, 0.346] | 0.163–0.369 | -0.004 [-0.041, +0.020] |
| `gat@noskip` | 0.050 [0.012, 0.102] | 0.009–0.208 | -0.221 [-0.289, -0.148] |
| `gat_struct@noskip` | 0.040 [0.016, 0.077] | 0.007–0.180 | -0.255 [-0.318, -0.187] |
| `magat@noskip` | 0.122 [0.059, 0.190] | 0.010–0.289 | -0.167 [-0.226, -0.108] |
| `vgat@noskip` | 0.250 [0.185, 0.314] | 0.093–0.409 | -0.058 [-0.127, +0.011] |
| `mlp@epoch` | 0.283 [0.242, 0.327] | 0.198–0.373 | +0.013 [-0.025, +0.054] |
| `gat@epoch` | 0.293 [0.258, 0.331] | 0.235–0.369 | +0.022 [-0.027, +0.074] |
| `gat_struct@epoch` | 0.297 [0.237, 0.351] | 0.112–0.376 | +0.002 [-0.078, +0.076] |
| `magat@epoch` | 0.271 [0.228, 0.313] | 0.152–0.356 | -0.017 [-0.064, +0.025] |
| `vgat@epoch` | 0.309 [0.275, 0.344] | 0.224–0.356 | +0.002 [-0.036, +0.040] |

## Daily updates on TabFormer

| Model | Frozen after training | Updated daily | Change |
|---|---|---|---|
| MLP | 0.255 [0.205, 0.299] | 0.330 [0.303, 0.357] | +0.075 [+0.041, +0.113] |
| MLP+struct | 0.338 [0.273, 0.412] | 0.344 [0.302, 0.389] | +0.006 [-0.073, +0.093] |
| GraphSAGE | 0.216 [0.128, 0.296] | 0.356 [0.317, 0.392] | +0.140 [+0.052, +0.233] |
| SAGE-dir | 0.227 [0.181, 0.280] | 0.370 [0.339, 0.401] | +0.144 [+0.082, +0.199] |
| GAT | 0.290 [0.222, 0.354] | 0.352 [0.309, 0.390] | +0.062 [-0.019, +0.135] |
| GAT+struct | 0.259 [0.177, 0.344] | 0.329 [0.293, 0.364] | +0.069 [-0.027, +0.153] |
| MAGAT | 0.304 [0.272, 0.337] | 0.325 [0.297, 0.353] | +0.020 [-0.006, +0.046] |
| VGAT | 0.300 [0.259, 0.343] | 0.318 [0.274, 0.357] | +0.017 [-0.039, +0.071] |
