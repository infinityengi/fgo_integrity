import numpy as np

from fgo_integrity.araim import woodbury_downdate


def test_woodbury_matches_full_hessian_inverse_single_and_dual_exclusion() -> None:
    rng = np.random.default_rng(123)
    m, dim = 9, 4  # 3D ENU position + receiver clock bias
    H = np.hstack([rng.normal(size=(m, 3)), np.ones((m, 1))])
    sigmas = rng.uniform(0.6, 2.5, size=m)
    R = np.diag(sigmas**2)
    Lambda_prior = np.diag([0.2, 0.2, 0.1, 0.05])
    x_prior = rng.normal(size=dim)
    z = H @ rng.normal(size=dim) + rng.normal(scale=sigmas)

    Lambda0 = Lambda_prior + H.T @ np.linalg.solve(R, H)
    P0 = np.linalg.inv(Lambda0)
    x0 = np.linalg.solve(Lambda0, Lambda_prior @ x_prior + H.T @ np.linalg.solve(R, z))
    res0 = H @ x0 - z  # SPEC convention: e = h(x_hat) - z

    # Single-satellite exclusions
    for i in range(m):
        mask = np.ones(m, dtype=bool)
        mask[i] = False
        Lambda_k = Lambda_prior + H[mask].T @ np.linalg.solve(R[np.ix_(mask, mask)], H[mask])
        P_exact = np.linalg.inv(Lambda_k)
        x_exact = np.linalg.solve(
            Lambda_k,
            Lambda_prior @ x_prior + H[mask].T @ np.linalg.solve(R[np.ix_(mask, mask)], z[mask]),
        )

        P_w, dx_w, ok = woodbury_downdate(
            P0, H[i : i + 1], R[i : i + 1, i : i + 1], res0[i : i + 1]
        )
        assert ok
        assert np.max(np.abs(P_w - P_exact)) < 1e-10
        assert np.max(np.abs((x0 + dx_w) - x_exact)) < 1e-10

    # Dual-satellite exclusion
    drop = [1, 5]
    mask = np.ones(m, dtype=bool)
    mask[drop] = False
    Lambda_k = Lambda_prior + H[mask].T @ np.linalg.solve(R[np.ix_(mask, mask)], H[mask])
    P_exact = np.linalg.inv(Lambda_k)
    x_exact = np.linalg.solve(
        Lambda_k,
        Lambda_prior @ x_prior + H[mask].T @ np.linalg.solve(R[np.ix_(mask, mask)], z[mask]),
    )
    P_w, dx_w, ok = woodbury_downdate(P0, H[drop], R[np.ix_(drop, drop)], res0[drop])
    assert ok
    assert np.max(np.abs(P_w - P_exact)) < 1e-10
    assert np.max(np.abs((x0 + dx_w) - x_exact)) < 1e-10
