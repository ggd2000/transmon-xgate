import numpy as np

def optimize(a0, eps, eta_0, c, beta, J, M, Amax = None):
    """1. a0 is the starting guess for the vector a
       2. eps is the central difference step size for gradient
       3. eta_0 is the first trial step size for line search in every iteration
       4. c is the constant used for the backtracking line search (Armijo condition)
       5. beta is the decay rate of eta for backtracking
       6. J is the objective
       7. M is the total number of iterations for the gradient descent (will add stopping condition in the future)
       8. Amax is the bound on the heights (None means no bound)
       The function returns the final optimized a and the history of J
       """
    a = project(np.array(a0, dtype=float), Amax)
    Jnew = J(a)
    Jhistory = [Jnew]

    for m in range(M):
        g=gradient(J,a,eps)
        eta = eta_0
        d = -g
        Jcurrent = Jnew
        Jnew = J(project(a+eta*d,Amax))
        s = project((a+eta*d), Amax)-a
        while not (Jnew - Jcurrent <= c*np.dot(g,s)):
            eta = beta*eta
            s = project((a+eta*d), Amax)-a
            Jnew = J(project((a+eta*d), Amax))
        anew = project(a - eta*g,Amax)
        Jhistory.append(Jnew)
        a = anew
    return a, Jhistory

def optimize_ncg(a0, eps, eta_0, c, beta, J, M, Amax = None):
    """Non linear conjugate gradient method with the Polak-Ribiere criterion. Inputs and ouputs the same as optimize()"""
    a = project(np.array(a0, dtype=float), Amax)
    Jnew = J(a)
    Jhistory = [Jnew]
    anew = a
    g = gradient(J, a, eps)
    d = -g
    heights_not_projected=True
    for m in range(M):
        gold = g.copy()
        eta = eta_0
        dold = d.copy()
        g = gradient(J, anew, eps)
        PRfactor = 0 if np.dot(g, (g - gold))/np.dot(gold, gold) <= 0 else np.dot(g, (g - gold))/np.dot(gold, gold)
        d = -g + PRfactor*dold if np.dot(-g + PRfactor*dold, g) < 0 and heights_not_projected else -g
        Jcurrent = Jnew
        Jnew = J(project(a + eta*d,Amax))
        s = project((a+eta*d), Amax)-a
        while not (Jnew - Jcurrent <= c*np.dot(g,s)):
            eta = beta*eta
            s = project((a+eta*d), Amax)-a
            Jnew = J(project((a+eta*d), Amax))
        anew = project(a + eta*d,Amax)
        heights_not_projected = np.all(anew == a + eta*d)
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

def project(a, Amax):
    if Amax is None:
        return a
    a = a.copy()
    mask1 = a > abs(Amax)
    mask2 = a < -abs(Amax)
    a[mask1] = abs(Amax)
    a[mask2] = -abs(Amax)
    return a