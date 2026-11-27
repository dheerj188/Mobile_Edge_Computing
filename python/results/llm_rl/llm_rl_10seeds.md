| policy | return | seeds: min - max | vs best rule (95% CI) | vs myopic oracle | vs LLM policy alone |
|---|---|---|---|---|---|
| best rule (triage:edge) | 1267.1 | - | | | |
| myopic oracle (oracle:edge) | 1274.9 | - | | | |
| LLM policy alone | 1285.3 | - | | | |
| TD3 | 1208.2 | 1186.2 - 1229.3 | -59.0 [-68.0, -50.4] | -66.7 [-76.7, -57.0] | -77.1 [-84.1, -70.2] |
| TD3 + LLM shaping | 1218.5 | 1203.8 - 1239.7 | -48.6 [-58.5, -38.3] | -56.4 [-67.4, -45.2] | -66.8 [-73.7, -59.6] |
| TD3 anchored to the best rule | 1261.5 | 1257.4 - 1264.7 | -5.6 [-8.3, -2.9] | -13.4 [-18.8, -9.0] | -23.7 [-28.2, -19.2] |
| TD3 anchored to the LLM policy | 1279.7 | 1277.6 - 1283.0 | +12.6 [+6.6, +19.1] | +4.8 [-3.1, +12.3] | -5.5 [-7.5, -3.6] |
| TD3 anchored to the LLM policy + shaping | 1280.3 | 1278.3 - 1282.5 | +13.1 [+7.6, +19.1] | +5.4 [-1.4, +12.1] | -5.0 [-7.3, -3.0] |
