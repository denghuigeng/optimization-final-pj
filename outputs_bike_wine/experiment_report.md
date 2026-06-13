# LASSO sparse regression multi-algorithm experiment report

## Experiment design

Model: minimize 0.5/m * ||Ax-b||_2^2 + lambda * ||x||_1.
Synthetic data measure both prediction and true sparse support recovery; Bike Sharing and Wine Quality measure prediction, sparsity, and selected real-world features.

## Lambda selection

Lambda is selected by validation MSE over ratios {0.005, 0.01, 0.02, 0.05, 0.1, 0.2} times lambda_max.

## Best test MSE per dataset/seed

- real_bike_sharing seed=0: CoordinateDescent test_mse=3.7248e-01, objective=3.0311e-01, nnz=48.
- real_wine_quality seed=0: FISTA test_mse=5.3602e-01, objective=2.5275e-01, nnz=43.
- synthetic_correlated seed=0: SmoothedLBFGS test_mse=2.1272e+00, objective=1.8306e+00, nnz=298.
- synthetic_correlated seed=1: FISTA test_mse=2.5357e+00, objective=4.3840e+00, nnz=130.
- synthetic_correlated seed=2: CoordinateDescent test_mse=2.6628e+00, objective=5.2912e+00, nnz=101.
- synthetic_gaussian seed=0: ADMM test_mse=1.0392e+00, objective=2.5128e+00, nnz=112.
- synthetic_gaussian seed=1: FISTA test_mse=1.4560e+00, objective=2.3412e+00, nnz=114.
- synthetic_gaussian seed=2: SmoothedLBFGS test_mse=1.5297e+00, objective=3.4552e+00, nnz=167.
- synthetic_noisy_correlated seed=0: SmoothedLBFGS test_mse=2.0791e+01, objective=9.1549e+00, nnz=293.
- synthetic_noisy_correlated seed=1: FISTA test_mse=2.6119e+01, objective=1.3490e+01, nnz=142.
- synthetic_noisy_correlated seed=2: CoordinateDescent test_mse=2.6087e+01, objective=1.5507e+01, nnz=119.

## Synthetic support recovery

- FISTA: mean support F1 = 0.398
- CoordinateDescent: mean support F1 = 0.397
- ADMM: mean support F1 = 0.395
- ISTA: mean support F1 = 0.394
- SmoothedLBFGS: mean support F1 = 0.254
- Subgradient: mean support F1 = 0.126

## Mean runtime

- SmoothedLBFGS: 0.038s
- ISTA: 0.075s
- Subgradient: 0.077s
- FISTA: 0.080s
- ADMM: 0.152s
- CoordinateDescent: 0.285s

## Suggested presentation conclusion

- Subgradient is a useful non-smooth baseline but is usually slow.
- ISTA is stable and simple; FISTA improves early objective decrease through Nesterov acceleration.
- Coordinate descent is strong for medium-size LASSO because each coordinate has a closed-form soft-threshold update.
- ADMM connects directly to augmented Lagrangian theory and exposes primal/dual residuals; rho tuning matters.
- Smoothed L-BFGS can reduce a smooth surrogate quickly, but exact sparsity is weaker because |x| is approximated.

## Output files

- results_summary.csv: final metrics.
- lambda_selection.csv: validation grid.
- traces.csv: convergence traces.
- selected_features_*.csv: selected features on each real dataset.
- figures/*.png: convergence and summary plots.