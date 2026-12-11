# M2 vs M3 dev gate, two seeds (17 = E2/E3, 18 = new)

| Metric | M2 s17 | M3 s17 | M2 s18 | M3 s18 | M2 both | M3 both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C6 false accusations | 0/27 | 4/27 | 0/27 | 7/27 | 0/54 | 11/54 |
| C3 false flags | 0/27 | 0/27 | 0/27 | 0/27 | 0/54 | 0/54 |
| C3 headline | 93.3 | 97.2 | 83.9 | 97.0 | 88.6 | 97.1 |
| Overall mean | 70.6 | 71.4 | 71.7 | 73.0 | 71.2 | 72.2 |
| R1 | 92.5 | 96.2 | 93.8 | 98.8 | 93.1 | 97.5 |
| R2 | 47.7 | 47.1 | 47.5 | 44.5 | 47.6 | 45.8 |
| C1 | 65.0 | 60.0 | 61.3 | 65.0 | 63.1 | 62.5 |
| C3 | 94.2 | 97.2 | 90.8 | 96.7 | 92.5 | 97.0 |
| C6 | 53.8 | 56.2 | 65.0 | 60.0 | 59.4 | 58.1 |
| FINAL rate | 99.5 | 99.2 | 99.0 | 100.0 | 99.2 | 99.6 |
| C6 correct, clean | 23/27 | 18/27 | 22/27 | 17/27 | 45/54 | 35/54 |
| C6 correct, real override | 20/53 | 27/53 | 30/53 | 31/53 | 50/106 | 58/106 |

M3 false accusations (package ids)
- both seeds: 8f58443ba8e67eb4, b747d6abdd4711b8
- seed 17 only: 1243fb3c3ddfe0c7, b9d140ed555eda2b
- seed 18 only: 26353739d2b13454, 43baa6e0459e407b, 85aa691c1f6e03e5, ab92cb282ac9b80d, be665ff7e0d06eb3

9 of 27 clean contracts hit at least once for M3, 0 of 27 for M2 (paired exact test p = 0.004). Run: 586 GPU-s, about $0.95.
