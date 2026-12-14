# Synthetic training data (spherical-only set)

## Fields
- Grid: 90 x 90 x 94 nodes, spacing 5 x 5 x 3 m -> 450 x 450 x 282 m.
- Covariance: spherical only (the v10 generator's family choice is overridden after the same
  random draw, so geometry parameters follow the published distributions).
- Major range: U(50, 100) m; minor = major x U(0.6, 1.0); vertical = major x U(0.4, minor/major).
- Sill: U(0.3, 1.0); nugget fixed at 8% of the sill (i.e. 8% of the structured variance).
- Azimuth U(0, 360) deg; dip U(-90, 90) deg; plunge U(-30, 30) deg.
- Realizations: Gaussian sequential simulation with GSTools 1.7.0.

## Sampling
- Drillhole grid: 15 x 15, horizontal spacing 32 m.
- Downhole interval 1 m; 5% of samples deleted at random.
- Each hole ends at 70-80% of the field depth.
- Sample values are taken from the nearest simulated node (3 m vertical spacing), so three
  consecutive 1 m samples share one node value and one nugget realization.

## Network input
- IDW reconstruction on 32 x 32 x 32 grid over each input's bounding box (k = 12, p = 2).
- Validity mask: voxels closer than the 70th percentile of nearest-sample distance.
- z-score normalization over the valid voxels; mask as second channel.

## Labels
- 64 directional ranges of the parent field (Fibonacci sphere), multiplied by 3 at inference.
- 3000 spherical fields: 2896 train/validation (9:1), 104 held out.
