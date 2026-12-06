# Selected validation log excerpts

Only evaluation lines from one historical log per method are included, rather than complete logs. Hashes identify the original source files, which are retained outside this repository.

## Pure EL2N

Source: `result/el2n_ipc10_hard_bs128/el2n_ipc10_hard_bs128_full.log`

SHA-256: `c4df23e9e115f19273142cc92573b78e7c8a1529a83db182dc7014d7047f3835`

```text
TEST Iter 0: loss = 7.098170,	Top-1 err = 99.792000,	Top-5 err = 98.692000,	val_time = 310.421938
TEST Iter 50: loss = 10.212664,	Top-1 err = 90.616000,	Top-5 err = 79.194000,	val_time = 305.444787
TEST Iter 100: loss = 11.062585,	Top-1 err = 89.806000,	Top-5 err = 78.122000,	val_time = 309.325318
TEST Iter 150: loss = 11.582659,	Top-1 err = 88.958000,	Top-5 err = 77.138000,	val_time = 311.677160
TEST Iter 200: loss = 10.964182,	Top-1 err = 88.534000,	Top-5 err = 76.404000,	val_time = 308.829476
TEST Iter 250: loss = 10.670032,	Top-1 err = 88.080000,	Top-5 err = 75.990000,	val_time = 110.902463
TEST Iter 299: loss = 10.586485,	Top-1 err = 87.958000,	Top-5 err = 75.836000,	val_time = 114.725908
```

## EL2N100 -> K-Means10

Source: `result/el2n_kmeans_ipc10_hard_bs128/train_full.log`

SHA-256: `9c407b6e95bebd359a986fe477e4cfac48551b13a027864d90b3c0efc54f8af8`

```text
TEST Iter 0: loss = 6.890494,	Top-1 err = 99.764000,	Top-5 err = 98.834000,	val_time = 158.827086
TEST Iter 50: loss = 9.416880,	Top-1 err = 90.564000,	Top-5 err = 78.614000,	val_time = 119.472954
TEST Iter 100: loss = 10.409043,	Top-1 err = 89.980000,	Top-5 err = 77.820000,	val_time = 135.519038
TEST Iter 150: loss = 10.758063,	Top-1 err = 89.214000,	Top-5 err = 76.990000,	val_time = 134.272843
TEST Iter 200: loss = 10.646444,	Top-1 err = 89.348000,	Top-5 err = 77.034000,	val_time = 112.889514
TEST Iter 250: loss = 10.304713,	Top-1 err = 88.808000,	Top-5 err = 76.676000,	val_time = 112.801848
TEST Iter 299: loss = 10.158822,	Top-1 err = 88.710000,	Top-5 err = 76.444000,	val_time = 112.223791
```

## K-Means100 -> EL2N10

Source: `result/kmeans100_el2n_ipc10_hard_bs128/kmeans100_el2n_ipc10_hard_bs128_e300_full.txt`

SHA-256: `10d33a5fe283330adc87ec807850d62f52995fdfba5de31059c72b7b864adc4e`

```text
TEST Iter 0: loss = 6.989097,	Top-1 err = 99.714000,	Top-5 err = 98.614000,	val_time = 120.494908
TEST Iter 50: loss = 9.867924,	Top-1 err = 91.610000,	Top-5 err = 80.570000,	val_time = 129.527482
TEST Iter 100: loss = 10.954871,	Top-1 err = 90.544000,	Top-5 err = 78.798000,	val_time = 116.578650
TEST Iter 150: loss = 11.108083,	Top-1 err = 90.002000,	Top-5 err = 78.416000,	val_time = 141.907884
TEST Iter 200: loss = 10.782638,	Top-1 err = 89.604000,	Top-5 err = 77.868000,	val_time = 120.799958
TEST Iter 250: loss = 10.390885,	Top-1 err = 89.450000,	Top-5 err = 77.466000,	val_time = 142.214736
TEST Iter 299: loss = 10.429823,	Top-1 err = 89.324000,	Top-5 err = 77.482000,	val_time = 135.199561
```

## EL2N100 -> K-Center10

Source: `result/el2n_kcenter_ipc10_hard_bs128/train_full.log`

SHA-256: `c2b5bc3e88c1645a681922635fcd0d071befbf9a360a3aa8db98c1aa8e2db2d0`

```text
TEST Iter 0: loss = 8.856203,	Top-1 err = 99.810000,	Top-5 err = 99.326000,	val_time = 107.882092
TEST Iter 50: loss = 9.264563,	Top-1 err = 92.586000,	Top-5 err = 81.876000,	val_time = 121.191916
TEST Iter 100: loss = 10.269764,	Top-1 err = 91.122000,	Top-5 err = 80.178000,	val_time = 111.684716
TEST Iter 150: loss = 10.637425,	Top-1 err = 91.100000,	Top-5 err = 80.236000,	val_time = 114.836784
TEST Iter 200: loss = 10.543742,	Top-1 err = 90.758000,	Top-5 err = 79.420000,	val_time = 103.868109
TEST Iter 250: loss = 10.245016,	Top-1 err = 90.498000,	Top-5 err = 79.172000,	val_time = 151.151970
TEST Iter 299: loss = 10.220529,	Top-1 err = 90.458000,	Top-5 err = 79.048000,	val_time = 161.198287
```

## Pure K-Means

Source: `result/pure_kmeans_ipc10_hard_bs128/pure_kmeans_ipc10_hard_bs128_e300_full.txt`

SHA-256: `5ebb0f41672451bcf9caea3741586c0814e8ad3db2592bc79da05b8ed9e1aa98`

```text
TEST Iter 0: loss = 6.926034,	Top-1 err = 99.804000,	Top-5 err = 99.080000,	val_time = 131.208622
TEST Iter 50: loss = 9.186088,	Top-1 err = 93.542000,	Top-5 err = 83.784000,	val_time = 131.303878
TEST Iter 100: loss = 10.427784,	Top-1 err = 93.132000,	Top-5 err = 83.322000,	val_time = 152.290470
TEST Iter 150: loss = 10.825500,	Top-1 err = 93.144000,	Top-5 err = 83.176000,	val_time = 145.035697
TEST Iter 200: loss = 10.550874,	Top-1 err = 92.760000,	Top-5 err = 82.900000,	val_time = 111.552943
TEST Iter 250: loss = 10.261296,	Top-1 err = 92.636000,	Top-5 err = 82.758000,	val_time = 107.546859
TEST Iter 299: loss = 10.227426,	Top-1 err = 92.582000,	Top-5 err = 82.782000,	val_time = 108.341579
```

## K-Center100 -> EL2N10

Source: `result/kcenter100_el2n_ipc10_hard_bs128/kcenter100_el2n_ipc10_hard_bs128_e300_full.txt`

SHA-256: `27ab0f346148056ddd26d3f28dd101ca4509d23e16c5cbd34a3fafe696539eef`

```text
TEST Iter 0: loss = 6.924333,	Top-1 err = 99.816000,	Top-5 err = 99.188000,	val_time = 132.410344
TEST Iter 50: loss = 9.326132,	Top-1 err = 96.084000,	Top-5 err = 88.748000,	val_time = 125.337215
TEST Iter 100: loss = 11.434202,	Top-1 err = 95.532000,	Top-5 err = 88.526000,	val_time = 118.043757
TEST Iter 150: loss = 11.710456,	Top-1 err = 95.632000,	Top-5 err = 88.364000,	val_time = 116.871475
TEST Iter 200: loss = 11.631070,	Top-1 err = 95.394000,	Top-5 err = 88.014000,	val_time = 118.989110
TEST Iter 250: loss = 11.299278,	Top-1 err = 95.088000,	Top-5 err = 87.632000,	val_time = 136.016761
TEST Iter 299: loss = 11.181368,	Top-1 err = 95.088000,	Top-5 err = 87.588000,	val_time = 117.851598
```

## Pure K-Center

Source: `result/pure_kcenter_ipc10_hard_bs128/pure_kcenter_ipc10_hard_bs128_e300_full.txt`

SHA-256: `6b9e66db954acb6da6bd3b8befaf9e73cb002181c7196a66aac1d18ea1c46532`

```text
TEST Iter 0: loss = 7.051906,	Top-1 err = 99.812000,	Top-5 err = 99.362000,	val_time = 115.332346
TEST Iter 50: loss = 10.406188,	Top-1 err = 99.270000,	Top-5 err = 97.216000,	val_time = 132.874728
TEST Iter 100: loss = 13.199088,	Top-1 err = 99.208000,	Top-5 err = 96.826000,	val_time = 125.203656
TEST Iter 150: loss = 13.629235,	Top-1 err = 99.136000,	Top-5 err = 96.808000,	val_time = 138.202635
TEST Iter 200: loss = 13.958724,	Top-1 err = 99.110000,	Top-5 err = 96.722000,	val_time = 162.349749
TEST Iter 250: loss = 13.663056,	Top-1 err = 99.048000,	Top-5 err = 96.644000,	val_time = 122.764533
TEST Iter 299: loss = 13.628396,	Top-1 err = 99.040000,	Top-5 err = 96.614000,	val_time = 126.659358
```
