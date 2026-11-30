"""Spectrum checks quoted in Chapter 4 (calibration and stability text).

1. The calibrated SOA matrix is block triangular: the mining accelerator rows receive nothing from the
   downstream stocks, so the complex pair is that of the accelerator alone.
2. Raising gamma from 0.3 to 0.6 shortens the oscillation period (26.4 -> 18.8 yr).
3. Substituting the Chapter 3 estimates alpha3 = 20.06, alpha8 = 105.1 and alpha9 = 0.02696 (in-use
   dissipation 3e-4) leaves the oscillatory pair and the slowest mode unchanged.
4. The slowest mode, -0.010 /yr, belongs to the terminal slag and landfill stocks (also in the basic system).
Matrix as in NumPy_Analytical_ODE_Solver.ipynb (copper_soa_params).
"""
import numpy as np

BASE = dict(alpha2=11.2, alpha3=0.6, alpha5=0.01, alpha6=0.33, alpha7=0.0, alpha8=11.8, alpha9=0.02,
            alpha10=0.0, alpha11=1.8, alpha12=0.0, alpha13=0.7, alpha14=1.4, alpha15=0.01, alpha16=0.01,
            alpha17=0.01, alpha18=0.01, alpha19=0.01, alpha20=0.01, alpha21=0.01, alpha22=0.01)


def soa_matrix(gamma=0.6, beta=0.2, rho=1.0, b=0.6, c=0.15, **kw):
    p = dict(BASE, **kw); a = lambda k: p[f"alpha{k}"]; d = 1 - b - c
    return np.array([
        [-gamma * (1 - beta * rho / d), -beta * gamma * (1 - a(15) * rho / d), 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0],
        [b / d, b * a(15) / d, -a(2) - a(6) - a(16), a(3), 0, a(14), 0, a(7), 0],
        [0, 0, a(2), -a(3) - a(8) - a(10) - a(17), 0, a(13), 0, 0, 0],
        [0, 0, 0, a(8), -a(9) - a(18), 0, 0, 0, 0],
        [0, 0, 0, a(10), a(9), -a(11) - a(13) - a(14) - a(19), 0, 0, a(12)],
        [c / d, c * a(15) / d, 0, 0, 0, 0, -a(5) - a(20), 0, 0],
        [0, 0, a(6), 0, 0, 0, 0, -a(7) - a(21), 0],
        [0, 0, 0, 0, 0, a(11), 0, 0, -a(12) - a(22)]])


def report(label, A):
    ev = np.linalg.eigvals(A); pair = ev[ev.imag > 1e-9][0]
    print(f"{label:28s} pair {pair.real:+.4f} {pair.imag:+.4f}i  period {2*np.pi/pair.imag:5.1f} yr  "
          f"slowest {max(ev.real):+.4f}")


A = soa_matrix()
print("upstream rows receive no downstream feedback:", np.allclose(A[:2, 2:], 0))
for g in (0.3, 0.6):
    report(f"gamma = {g}", soa_matrix(gamma=g))
report("Chapter 3 alpha3, alpha8, alpha9", soa_matrix(alpha3=20.06, alpha8=105.1, alpha9=0.02696, alpha18=3e-4))
