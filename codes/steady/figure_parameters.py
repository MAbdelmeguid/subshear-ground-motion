"""Dimensional source parameters shared by all current manuscript figures."""

T_SECONDS = 15.0
TAU_S_SECONDS = 0.4
TAU_R_SECONDS = T_SECONDS - 2 * TAU_S_SECONDS
TAU_S_OVER_T = TAU_S_SECONDS / T_SECONDS
TAU_R_OVER_T = TAU_R_SECONDS / T_SECONDS
ACCELERATION_FACTOR = 1.3  # Tinti's approximate T_acc/tau_s, used in Figure 3.
L_OVER_vT = ACCELERATION_FACTOR * TAU_S_OVER_T
vT_OVER_L = 1 / L_OVER_vT


def physical_parameters():
    return {
        "T_seconds": T_SECONDS,
        "tau_s_seconds": TAU_S_SECONDS,
        "tau_R_seconds": TAU_R_SECONDS,
        "tau_s_over_T": TAU_S_OVER_T,
        "tau_R_over_T": TAU_R_OVER_T,
        "L_over_vT": L_OVER_vT,
        "manuscript_length_definition": "L=1.3*v*tau_s",
    }
