import numpy as np

def optimize(a0, eps, eta_0, c, beta, J, M):
    """1. a0 is the starting guess for the vector a
       2. eps is the central difference step size for gradient
       3. eta_0 is the first trial step size for line search in every iteration
       4. c is the constant used for the backtracking line search (Armijo condition)
       5. beta is the decay rate of eta for backtracking
       6. J is the objective
       7  M is the total number of iterations for the gradient descent (will add stopping condition in the future)
       The function returns the final optimized a and the history of J
       """
    a = np.array(a0, dtype=float)
    Jnew = J(a0)
    Jhistory = [Jnew]

    for m in range(M):
        g=gradient(J,a,eps)
        eta = eta_0
        d = -g
        Jcurrent = Jnew
        Jnew = J(a+eta*d)
        dotgd = np.dot(g, d)
        while not (Jnew - Jcurrent <= c*eta*dotgd):
            eta = beta*eta
            Jnew = J(a+eta*d)
        anew = a - eta*g
        Jhistory.append(Jnew)
        a = anew
    return a, Jhistory

def gradient(J,a,eps):
    """ Takes the vector a and finds central difference gradient of J at a for step size eps"""
    g=np.zeros(len(a))
    for k in range(len(a)):
        ek = np.zeros(len(a))
        ek[k] = 1
        g[k] = (J(a+ek*eps) - J(a-ek*eps))/2/eps
    return g