import numpy as np

def weizsacker_formula(A: int, Z: int):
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
        # a_1 * A
        # - a_2 * np.pow(A, 2 / 3)
        - a_3 * Z**2 / np.pow(A, 1 / 3)
        - a_4 * (A / 2 - Z) ** 2 / A
        # + a_5 * np.pow(A, - 3 / 4)
    )

    return weizsacker_energy