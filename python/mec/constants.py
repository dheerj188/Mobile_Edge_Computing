"""Constants and util functions (port of constants_and_utils.jl)."""
import math

ALPHA = 3.75  # Path loss exponent
N0 = 10 ** (-17.4)  # In mW/Hz
EPSILON = 0.25  # power control factor
D0 = 500  # Reference distance for path loss in meters
GAIN = 3
P_TR = 200  # Transmit power in mW
W = 180e3  # Bandwidth of a resource block in Hz


def gen_snr(lv, brb):
    p_recv = P_TR * GAIN * ((lv / D0) ** (ALPHA * (EPSILON - 1)))
    # Note: W * 180e3 (bandwidth counted twice) is kept as in the Julia code.
    p_noise = N0 * W * 180e3
    return p_recv / p_noise


def transmit_rate(lv, brb):
    snr = gen_snr(lv, brb)
    return brb * W * math.log2(1 + snr)
