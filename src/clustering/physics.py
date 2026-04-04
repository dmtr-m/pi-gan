import math
import numpy as np

def weizsacker_formula(A: int, Z: int) -> float:
    """
    Weizsäcker semi-empirical mass formula: total nuclear binding energy in MeV.

    B(A, Z) = a_1·A − a_2·A^(2/3) − a_3·Z²/A^(1/3) − a_4·(A/2−Z)²/A + δ·A^(−3/4)

    Terms: volume (a_1), surface (a_2), Coulomb (a_3), asymmetry (a_4), pairing (δ).
    Pairing δ = +34 MeV for even-even nuclei, −34 MeV for odd-odd, 0 otherwise.

    :param A: mass number (protons + neutrons), must be > 0
    :param Z: atomic number (protons)
    :return: binding energy in MeV
    """
    a_1 = 15.75  # MeV
    a_2 = 17.80  # MeV
    a_3 = 0.711  # MeV
    a_4 = 23.70  # MeV
    a_5 = 0
    if A % 2 == 0 and Z % 2 == 0:
        a_5 = 34
    if A % 2 == 1 and Z % 2 == 1:
        a_5 = - 34

    assert A > 0

    weizsacker_energy = (
        a_1 * A
        - a_2 * np.pow(A, 2 / 3)
        - a_3 * Z**2 / np.pow(A, 1 / 3)
        - a_4 * (A / 2 - Z) ** 2 / A
        + a_5 * np.pow(A, - 3 / 4)
    )

    return weizsacker_energy


# QMD potential constants (matching BindingEnergyLoss in physics_loss_v9)
_ALPHA = 0.1152        # fm^-2
_T1 = -84.5            # MeV fm^3  (two-body Skyrme)
_V0_YUK = -85.1        # MeV fm    (Yukawa)
_GAMMA_Y = 1.0         # fm
_E_SQ = 1.4399644      # MeV * fm  (e² / 4πε₀ in natural units)
_V0_PAULI = 98.95      # MeV
_Q0 = 2.16             # fm
_P0 = 120.0            # MeV/c
_HBAR_C = 197.3269804  # MeV * fm  (ℏc)


def _boost_nucleon(p: np.ndarray, E: float, r: np.ndarray, beta_vec: np.ndarray):
    """Lorentz-boost nucleon (p, E, r) by velocity beta_vec."""
    beta_sq = min(float(np.dot(beta_vec, beta_vec)), 1.0 - 1e-8)
    beta = math.sqrt(beta_sq)
    beta_hat = beta_vec / max(beta, 1e-10)
    gamma = 1.0 / math.sqrt(1.0 - beta_sq)

    p_par = float(np.dot(p, beta_hat))
    p_prime = (p - p_par * beta_hat) + gamma * (p_par - beta * E) * beta_hat

    r_par = float(np.dot(r, beta_hat))
    r_prime = (r - r_par * beta_hat) + gamma * r_par * beta_hat

    return p_prime, r_prime


def binding_energy(
    cluster_p: np.ndarray,
    cluster_r: np.ndarray,
    cluster_E: np.ndarray,
    cluster_type: np.ndarray,
) -> float:
    """
    Calculate pairwise QMD potential energy for a set of nucleons.

    Each pair is evaluated in their pairwise CM frame. Includes:
    Skyrme (two-body) + Yukawa + Coulomb (p-p) + Pauli (same isospin).

    :param cluster_p:    momenta  (N, 3)  MeV/c
    :param cluster_r:    coords   (N, 3)  fm
    :param cluster_E:    energies (N,)    MeV
    :param cluster_type: types    (N,)    1=proton, -1=neutron
    :return: total potential energy in MeV
    """
    N = len(cluster_type)
    if N < 2:
        return 0.0

    total = 0.0
    pauli_prefactor = _V0_PAULI * (_HBAR_C / (_Q0 * _P0)) ** 3

    for i in range(N):
        for j in range(i + 1, N):
            E_sum = max(float(cluster_E[i] + cluster_E[j]), 1e-8)
            beta_vec = (cluster_p[i] + cluster_p[j]) / E_sum

            p_i_prime, r_i_prime = _boost_nucleon(cluster_p[i], cluster_E[i], cluster_r[i], beta_vec)
            p_j_prime, r_j_prime = _boost_nucleon(cluster_p[j], cluster_E[j], cluster_r[j], beta_vec)

            dr = r_i_prime - r_j_prime
            dp = p_i_prime - p_j_prime
            dist_r_sq = float(np.dot(dr, dr))
            dist_p_sq = float(np.dot(dp, dp))
            dist_r = math.sqrt(dist_r_sq)

            skyrme = _T1 * (_ALPHA / math.pi) ** 1.5 * math.exp(-_ALPHA * dist_r_sq)
            yukawa = _V0_YUK * math.exp(-dist_r / _GAMMA_Y) / max(dist_r, 1e-8)

            coulomb = 0.0
            if cluster_type[i] == 1 and cluster_type[j] == 1:
                coulomb = _E_SQ / max(dist_r, 1e-8)

            pauli = 0.0
            if cluster_type[i] == cluster_type[j]:
                pauli = pauli_prefactor * math.exp(
                    -dist_r_sq / (2 * _Q0 ** 2) - dist_p_sq / (2 * _P0 ** 2)
                )

            total += skyrme + yukawa + coulomb + pauli

    return total
