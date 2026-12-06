import numpy as np
import matplotlib.pyplot as plt

def H(Y): 

    H0 = 1
    H = H0 + Y**2

    return H

def Pd(Y,Hb):

    Z = Y/H(Y)
    Pd = np.sqrt(2)*((1/2-3*Hb/8)*(np.arctan(Y)+Z)-Z/4*(Hb/H(Y)))

    return Pd


def analytical_solution(X,Hb):

    Y = X/np.sqrt(2)
    Yb = np.ones_like(Y)*np.sqrt(Hb-1)
    P = Pd(Y,Hb)- Pd(Yb,Hb)

    return P

# Hb = 1.201
# Xa =  -3
# Xb = np.sqrt(2*(Hb-1))
# X = np.linspace(Xa,Xb)

# P = analytical_solution(X,Hb)
# plt.plot(X,P)
# plt.show()