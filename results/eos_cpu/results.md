# samples: 202925 (15x15x13 grid + 200000 random), all inputs float-exact

## Specific volume, relative error |v_T - v_ref| / |v_ref|

| type | median | p99 | max |
|---|---|---|---|
| double  (decimal coefs) | 1.30e-16 | 3.76e-16 | 5.46e-16 |
| float   (decimal coefs) | 4.72e-08 | 1.65e-07 | 2.71e-07 |
| ff      (decimal coefs) | 1.81e-15 | 7.95e-15 | 1.45e-14 |
| dd      (decimal coefs) | 8.19e-33 | 3.29e-32 | 6.17e-32 |
| float   (double-rounded coefs) | 4.72e-08 | 1.65e-07 | 2.71e-07 |
| ff      (double-rounded coefs) | 1.84e-15 | 8.04e-15 | 1.45e-14 |
| dd      (double-rounded coefs) | 1.27e-16 | 1.55e-16 | 1.60e-16 |
| quad    (double-rounded coefs) | 1.27e-16 | 1.55e-16 | 1.60e-16 |

## Difference case: dCt=1e-2 K   (median |dv_ref| = 2.615e-09 m3/kg, median |dv|/v = 2.61e-06)

| type | median rel err of dv | p99 rel err | max abs err / median|dv_ref| |
|---|---|---|---|
| double  (decimal coefs) | 3.23e-11 | 5.31e-10 | 2.10e-10 |
| float   (decimal coefs) | 1.73e-02 | 3.04e-01 | 1.16e-01 |
| ff      (decimal coefs) | 7.20e-10 | 1.35e-08 | 6.05e-09 |
| dd      (decimal coefs) | 3.20e-27 | 5.69e-26 | 2.42e-26 |
| float   (double-rounded coefs) | 1.73e-02 | 3.04e-01 | 1.16e-01 |
| ff      (double-rounded coefs) | 7.25e-10 | 1.36e-08 | 6.39e-09 |
| dd      (double-rounded coefs) | 5.34e-16 | 4.37e-15 | 1.23e-15 |
| quad    (double-rounded coefs) | 5.34e-16 | 4.37e-15 | 1.23e-15 |

## Difference case: dCt=1e-3 K   (median |dv_ref| = 2.614e-10 m3/kg, median |dv|/v = 2.61e-07)

| type | median rel err of dv | p99 rel err | max abs err / median|dv_ref| |
|---|---|---|---|
| double  (decimal coefs) | 3.22e-10 | 5.45e-09 | 2.14e-09 |
| float   (decimal coefs) | 1.70e-01 | 1.71e+00 | 1.18e+00 |
| ff      (decimal coefs) | 7.13e-09 | 1.32e-07 | 6.40e-08 |
| dd      (decimal coefs) | 3.20e-26 | 5.68e-25 | 2.72e-25 |
| float   (double-rounded coefs) | 1.70e-01 | 1.71e+00 | 1.18e+00 |
| ff      (double-rounded coefs) | 7.21e-09 | 1.32e-07 | 6.40e-08 |
| dd      (double-rounded coefs) | 5.34e-16 | 4.37e-15 | 1.23e-15 |
| quad    (double-rounded coefs) | 5.34e-16 | 4.37e-15 | 1.23e-15 |

## Difference case: dSa=1e-2 g/kg   (median |dv_ref| = 6.947e-09 m3/kg, median |dv|/v = 6.95e-06)

| type | median rel err of dv | p99 rel err | max abs err / median|dv_ref| |
|---|---|---|---|
| double  (decimal coefs) | 1.33e-11 | 4.98e-11 | 9.44e-11 |
| float   (decimal coefs) | 7.12e-03 | 2.69e-02 | 4.70e-02 |
| ff      (decimal coefs) | 3.55e-10 | 1.51e-09 | 2.86e-09 |
| dd      (decimal coefs) | 1.43e-27 | 5.95e-27 | 1.10e-26 |
| float   (double-rounded coefs) | 7.12e-03 | 2.69e-02 | 4.70e-02 |
| ff      (double-rounded coefs) | 3.56e-10 | 1.51e-09 | 2.86e-09 |
| dd      (double-rounded coefs) | 1.38e-15 | 1.80e-15 | 1.76e-15 |
| quad    (double-rounded coefs) | 1.38e-15 | 1.80e-15 | 1.76e-15 |

## Difference case: dP=1e3 Pa (0.1 dbar)   (median |dv_ref| = 3.958e-10 m3/kg, median |dv|/v = 3.96e-07)

| type | median rel err of dv | p99 rel err | max abs err / median|dv_ref| |
|---|---|---|---|
| double  (decimal coefs) | 1.77e-10 | 6.85e-10 | 1.05e-09 |
| float   (decimal coefs) | 9.89e-02 | 3.91e-01 | 5.33e-01 |
| ff      (decimal coefs) | 4.18e-09 | 2.08e-08 | 4.10e-08 |
| dd      (decimal coefs) | 1.43e-26 | 7.06e-26 | 1.33e-25 |
| float   (double-rounded coefs) | 9.89e-02 | 3.91e-01 | 5.33e-01 |
| ff      (double-rounded coefs) | 4.18e-09 | 2.08e-08 | 4.04e-08 |
| dd      (double-rounded coefs) | 1.80e-16 | 2.32e-16 | 2.70e-16 |
| quad    (double-rounded coefs) | 1.80e-16 | 2.32e-16 | 2.70e-16 |

## Difference case: dP=10 Pa   (median |dv_ref| = 4.104e-12 m3/kg, median |dv|/v = 4.10e-09)

| type | median rel err of dv | p99 rel err | max abs err / median|dv_ref| |
|---|---|---|---|
| double  (decimal coefs) | 1.78e-08 | 7.28e-08 | 9.97e-08 |
| float   (decimal coefs) | 1.00e+00 | 2.58e+01 | 5.57e+01 |
| ff      (decimal coefs) | 3.53e-07 | 2.22e-06 | 4.33e-06 |
| dd      (decimal coefs) | 1.45e-24 | 7.40e-24 | 1.40e-23 |
| float   (double-rounded coefs) | 1.00e+00 | 2.58e+01 | 5.57e+01 |
| ff      (double-rounded coefs) | 3.53e-07 | 2.23e-06 | 4.33e-06 |
| dd      (double-rounded coefs) | 1.80e-16 | 2.32e-16 | 2.65e-16 |
| quad    (double-rounded coefs) | 1.80e-16 | 2.32e-16 | 2.65e-16 |

## Cross-check of double result

test state Sa=30 g/kg, Ct=10 degC, P=1e7 Pa
  Omega-poly double : 9.7328196277226674e-04
  GSW-C gsw_specvol : 9.7328196277226620e-04
  quad reference    : 9.7328196277226654e-04
  EosTest expected  : 9.7328196279999999e-04 (12 sig digits as printed)
  rel diff double vs EosTest : 2.849e-11 (EosTest RTol = 1e-10)
  rel diff GSW-C vs EosTest  : 2.850e-11
  rel diff double vs GSW-C   : 5.570e-16
  rel diff quad vs GSW-C     : 3.457e-16
  rel diff quad vs EosTest   : 2.849e-11

Over all 202925 samples:
  |Omega-double - GSW-C|/v : median 6.58e-16  max 5.34e-15
  |GSW-C - quad ref|/v     : median 7.15e-16  max 5.26e-15
