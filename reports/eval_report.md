# Evaluation report – model v1.0.0_20261207_090215

Generated 2026-12-07T15:04:22+00:00 on held-out edition 93 (621,276 weekly snapshots, 34.2% discontinued). Decision threshold 0.637.

**Gate: PASSED**

## Model vs baselines

| name | accuracy | precision | recall | f1 |
|---|---|---|---|---|
| **deployed model** | 0.8981 | 0.9203 | 0.7683 | 0.8374 |
| random_uniform | 0.4999 | 0.3415 | 0.5 | 0.4058 |
| random_label_distribution | 0.5506 | 0.342 | 0.3419 | 0.3419 |
| zero_rule (always kept) | 0.6584 | 0.0 | 0.0 | 0.0 |
| heuristic (Status == RO) | 0.823 | 0.7175 | 0.7945 | 0.754 |

Data is imbalanced (34.2% positive): the zero-rule baseline already scores 65.8% accuracy with F1 = 0, so accuracy alone is misleading. F1 (and PR-AUC, 0.921 for the model) are the deciding metrics.

## Slices

Flagged = at least 0.1 below the overall score on slices of at least 2,000 rows. Class slices use accuracy (= recall of that class); single-class slices have no meaningful F1 and are not flagged. Critical families for the gate: DIorDOM, Seasonal, weeks_band, new_vs_returning.

| family | slice | rows | positive_rate | precision | recall | f1 | accuracy | flagged |
|---|---|---|---|---|---|---|---|---|
| class | discontinued | 212199 | 1.0 | – | 0.7683 | – | 0.7683 | **FLAG** |
| class | kept | 409077 | 0.0 | – | – | – | 0.9655 |  |
| DIorDOM | DI | 190556 | 0.3 | 0.9464 | 0.732 | 0.8255 | 0.9072 |  |
| DIorDOM | DOM | 430720 | 0.3599 | 0.9116 | 0.7817 | 0.8417 | 0.8941 |  |
| Seasonal | non-seasonal | 586647 | 0.3431 | 0.9204 | 0.763 | 0.8343 | 0.896 |  |
| Seasonal | seasonal | 34629 | 0.3159 | 0.9194 | 0.8659 | 0.8919 | 0.9337 |  |
| weeks_band | early (-24..-17) | 200894 | 0.341 | 0.91 | 0.6663 | 0.7693 | 0.8637 |  |
| weeks_band | late (-8..-1) | 209179 | 0.3301 | 0.9271 | 0.8369 | 0.8797 | 0.9244 |  |
| weeks_band | mid (-16..-9) | 211203 | 0.3534 | 0.9218 | 0.7984 | 0.8556 | 0.9048 |  |
| new_vs_returning | new product | 204600 | 0.4037 | 0.9061 | 0.774 | 0.8348 | 0.8764 |  |
| new_vs_returning | returning product | 416676 | 0.3111 | 0.9298 | 0.7646 | 0.8392 | 0.9088 |  |

### Departments (HierarchyLevel2), worst F1 first

| slice | rows | positive_rate | precision | recall | f1 | flagged |
|---|---|---|---|---|---|---|
| H2=3163 | 90443 | 0.128 | 0.7302 | 0.2345 | 0.355 | **FLAG** |
| H2=9740 | 101250 | 0.0498 | 0.5637 | 0.2928 | 0.3854 | **FLAG** |
| H2=71089 | 79400 | 0.0795 | 0.6133 | 0.5143 | 0.5594 | **FLAG** |
| H2=27781 | 79800 | 0.1371 | 0.631 | 0.5051 | 0.561 | **FLAG** |
| H2=79976 | 37512 | 0.2433 | 0.849 | 0.4206 | 0.5625 | **FLAG** |
| H2=31435 | 41147 | 0.1339 | 0.7743 | 0.7761 | 0.7752 |  |
| H2=6840 | 28470 | 1.0 | 1.0 | 0.7406 | 0.851 | (single class) |
| H2=63789 | 9862 | 1.0 | 1.0 | 0.7594 | 0.8632 | (single class) |
| H2=28611 | 56016 | 0.4995 | 0.85 | 0.9639 | 0.9033 |  |
| H2=13249 | 10380 | 1.0 | 1.0 | 0.8393 | 0.9126 | (single class) |
| H2=32668 | 14026 | 1.0 | 1.0 | 0.8606 | 0.9251 | (single class) |
| H2=47024 | 6806 | 1.0 | 1.0 | 0.8732 | 0.9323 | (single class) |
| H2=57189 | 5622 | 1.0 | 1.0 | 0.8878 | 0.9405 | (single class) |
| H2=18876 | 22287 | 1.0 | 1.0 | 0.8951 | 0.9447 | (single class) |
| H2=56920 | 21153 | 1.0 | 1.0 | 0.9023 | 0.9487 | (single class) |
| H2=12305 | 9950 | 1.0 | 1.0 | 0.9105 | 0.9531 | (single class) |
| H2=8226 | 7152 | 1.0 | 1.0 | 0.9217 | 0.9593 | (single class) |

## Time periods

Edition 93 is a single season, so seasons cannot be sliced on the test set. Forward-chaining CV from training (train on earlier editions, validate on the next) gives:

| validation_edition | season | precision | recall | f1 |
|---|---|---|---|---|
| 90 | autumn/winter | 0.7289 | 0.87 | 0.7932 |
| 91 | spring/summer | 0.7047 | 0.8309 | 0.7626 |
| 92 | autumn/winter | 0.8279 | 0.3736 | 0.5149 |
