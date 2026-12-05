import numpy as np
from .quadrature import _scaled_gauss_hermite
'''This file contains the an explicit RK method.'''

c = np.array([0,1/18,1/12,1/8,5/16,3/8,59/400,93/200,5490023248/9719169821,13/20,1201146811/1299019798,1,1])
A = np.zeros((13,13))
A[1,:1] = [1/18]
A[2,:2] = [1/48,1/16]
A[3,:3] = [1/32,0,3/32]
A[5,:5] = [3/80,0,0,3/16,3/20]
A[4,:4] = [5/16,0,-75/64,75/64]
A[6,:6] = [29443841/614563906, 0,0, 77736538/692538347,-28693883/1125000000, 23124283/1800000000]
A[7,:7] = [16016141/946692911,0,0,61564180/158732637,22789713/633445777,545815736/2771057229,-180193667/1043307555]
A[8,:8] = [39632708/573591083,0,0,-433636366/683701615,-421739975/2616292301,100302831/723423059,790204164/839813087,800635310/3783071287]
A[9,:9] = [246121993/1340847787,0,0,-37695042795/15268766246,-309121744/1061227803,-12992083/490766935,6005943493/2108947869,393006217/1396673457,123872331/1001029789]
A[10,:10] = [-1028468189/846180014,0,0,8478235783/508512852,1311729495/1432422823,-10304129995/1701304382,-48777925059/3047939560,15336726248/1032824649,-45442868181/3398467696,3065993473/597172653]
A[11,:11] = [185892177/718116043,0,0,-3185094517/667107341,-477755414/1098053517,-703635378/230739211,5731566787/1027545527,5232866602/850066563,-4093664535/808688257,3962137247/1805957418,65686358/487910083]
A[12,:12] = [403863854/491063109,0,0,-5068492393/434740067,-411421997/543043805,652783627/914296604,11173962825/925320556,-13158990841/6184727034,3936647629/1978049680,-160528059/685178525,248638103/1413531060,0]
b8 = np.array([14005451/335480064,0,0,0,0,-59238493/1068277825,181606767/758867731,561292985/797845732,-1041891430/1371343529,760417239/1151165299,118820643/751138087,-528747749/2220607170,1/4])
b7 = np.array([13451932/455176623,0,0,0,0,-808719846/976000145,1757004468/5645159321,656045339/265891186,-3867574721/1518517206,465885868/322736535,53011238/667516719,2/45,0])
d7 = b8-b7

def solve_ivp(H0, N, pulse, psi0, noise,dt, rtol=None, atol=None, T=None):
    '''Solve IVP from a intial state and a time dependent piece with 
    time steps given, also given noise model.
    H0,N : (M,M) matrices for the initial hamiltonian and the charge noise offset.
    pulse(t) is the full scalar function for the time dependent pulse.
    psi0 : initial state vector / density matrix
    noise : (xi, weights, edges) for noise model, where xi(s,t) is the noise function weights that multiply N from t to t+dt,
    and weights are weights for the gaussian quadrature for sample s, and edges are the t to t+dt. This can also be used for more coarse noise distributions.
    dt : time step for the integration
    T: final time
    return psi of shape (M,M): the final state after propagation. It will call the quadrature function to integrate
    over all states to output the average density matrix.

    It can then be used to get fidelity and pass into the optimizer.
    
    '''
    H0 = np.asarray(H0, dtype=complex)
    N = np.asarray(N,dtype=complex)
    psi0 = np.asarray(psi0,dtype=complex)
    h = dt
    M = H0.shape[0]#H0 is square
    
    #if psi0 is pure state convert
    if psi0.shape in [(M,),(M,1)]:
        psi0 = psi0.reshape(M)
        rho0 = np.outer(psi0,psi0.conj())
    elif psi0.shape == (M,M):
        rho0 = psi0.copy()
    else:
        raise ValueError("Invalid Initial State")
    xi,weights,edges = noise

    S= len(weights)
    L = len(edges)-1
    states = np.zeros((S,M,M),dtype=complex)
    for s in range(S):
        rho = rho0.copy()
        for j in range(L):
            amplitude = xi[s,j]
            def f(t,rho):
                H = H0 + (pulse(t)+amplitude)*N
                return -1j*(H@rho - rho@H)
            _,solutions = rk8_7(f,t0=edges[j],T=edges[j+1],psi0=rho,dt=dt,rtol=rtol,atol=atol)
            rho = solutions[-1]
        states[s] = rho
    rho_avg = np.zeros((M,M),dtype=complex)
    for s in range(S):
        rho_avg+=weights[s]*states[s]
    return rho_avg
  
    
def rk8_7(f,t0,T,psi0,dt,rtol = None,atol=None):
    def rk8_7_step(f,t,psi,h,adaptive=False):
            psi = np.asarray(psi,dtype=complex)
            K = np.zeros((13,*psi0.shape),dtype=complex)
            for i in range(13):
                ti = t + c[i]*h
                psi_i = psi.copy()
                for j in range(i):
                    psi_i += h*A[i,j]*K[j]
                K[i] = f(ti,psi_i)
            psi8 = psi.copy()
            for i in range(13):
                psi8+=h*b8[i]*K[i]
            if not adaptive:
                return psi8,None
            error = np.zeros_like(psi)
            for i in range(13):
                error+=h*d7[i]*K[i]
            return psi8,error
    adapt = rtol is not None or atol is not None
    if adapt:
        rtol = 0.0 if rtol is None else rtol
        atol = 0.0 if atol is None else atol
        if not np.all(np.isfinite([rtol,atol])):
            raise ValueError("Nonfinite tolerances")
        if rtol<0 or atol<0 or rtol+atol ==0:
            raise ValueError("Invalid tolerances")
    t = float(t0)
    h=dt
    psi = np.asarray(psi0,dtype=complex).copy()
    times =[t]
    sol = [psi.copy()]
    safe = 0.9
    min_factor = 0.2
    max_factor = 10.0
    rejected = False
    n=0
    while t<T:
        if adapt:
            target = min(t+h,T)
        else:
            target = min(t0+(n+1)*dt,T)
        h = target-t
        if h <=0:
            raise RuntimeError("Step width too small")
        psi8,error = rk8_7_step(f,t,psi,h,adapt)
        if not adapt:
            if not np.all(np.isfinite(psi8)):
                raise FloatingPointError("Nonfinite solution")
            t = target
            psi = psi8
            times.append(t)
            sol.append(psi.copy())
            n+=1
            continue
        if np.all(np.isfinite(psi8)):
            scale = atol +rtol*np.maximum(np.abs(psi),np.abs(psi8))
            ratio = np.zeros_like(scale,dtype=float)
            E = np.sqrt(np.mean(np.abs(error/scale)**2))#normalize
            if E<= 1:
                t = target
                psi = psi8
                times.append(t)
                sol.append(psi.copy())
                if E ==0:
                    factor = max_factor
                else:
                    factor = np.clip(safe*E**(-1/8),min_factor,max_factor)
                if rejected:
                    factor = min(factor,1.0)
                h*=factor
                rejected = False
            else:
                factor = max(min_factor, safe*E**(-1/8))
                h*=factor
                rejected=True
        else:
            # nonfinite trial step: reject and shrink h maximally
            h*=min_factor
            rejected=True
    return np.array(times), np.array(sol)
    


def rk3_2(f,T,psi0,dt, rtol=None, atol=None):
    """
    I solved for this by hand to ensure I understand how the rk8(7) method was calculated
    and used considering it was not covered in class extensively. 
    rk8(7) will be coded using values from the paper.
    I will test this against an exact solution.

    f: function passed in f(t,y)
    T: final time
    dt: time step sizes
    psi0: initial value

    return list of size round(T/dt) with values at time points
    specified by time steps dt. 
    """
    A = np.array([[0,0,0],[1/2,0,0],[-1,2,0]])
    c = np.array([0,1/2,1])
    b3 = np.array([1/6,2/3,1/6])
    b2 = np.array([0,1,0])
    d2 = b3-b2
    adapt = rtol is not None or atol is not None
    if adapt:
        rtol = 0.0 if rtol is None else rtol
        atol = 0.0 if atol is None else atol
    t=0.0
    psi = np.asarray(psi0,dtype=complex).copy()
    h = dt
    times = [t]
    sol = [psi.copy()]
    K = np.zeros((3,*psi.shape),dtype=complex)#initiate the K that will hold the 
    while t<T:
        h = min(h,T-t)
        for i in range(3):
            ti = t + c[i]*h
            psi_i = psi.copy()
            for j in range(i):
                psi_i += h*A[i,j]*K[j]
            K[i] = f(ti,psi_i)
        psi3 = psi.copy()
        for i in range(3):
            psi3 += h * b3[i]*K[i]

        if not adapt:
            t +=h
            psi = psi3
            times.append(t)
            sol.append(psi.copy())
            continue
        error = np.zeros_like(psi) 
        """
        E(h) = Ch^(q+1)
        then 
        h_new = h_old(E_new/E_old)^(1/(q+1))
        """
        for i in range(3):
            error += h*d2[i]*K[i]

        scale = atol + rtol*np.maximum(np.abs(psi),np.abs(psi3))
        E = np.sqrt(np.mean(np.abs(error/scale)**2))#normalize
        if E <=1:
            t+=h
            psi = psi3
            times.append(t)
            sol.append(psi.copy())
        factor = np.clip(0.9*E**(-1/3), 0.2,10.0)
        h *= factor
    return np.array(times), np.array(sol)

        

def no_noise(times):
    return np.zeros((1,1)), np.ones(1), np.array([times[0],times[-1]])

def white_noise(D, times, n_traj,seed):
    """ <xi(t) xi(t')> = 2 D delta(t-t'): vairance on each segment is 2 D/dt.
    Also the seed is for reproducibility of the random numbers."""
    times = np.asarray(times,float)
    z = np.random.default_rng(seed).standard_normal((n_traj, len(times)-1))
    return z * np.sqrt(2 * D / np.diff(times)), np.full(n_traj, 1/n_traj), times


def quasistatic_noise(sigma, n_nodes,times):
    """
    xi - N(0,sigma^2), and is constant during the gate because of long correlation times
    we have one noise sample per Gauss-Hermite node, with the nodes and weights from quadrature.py.
    """
    nodes, weights = _scaled_gauss_hermite(n_nodes,sigma)
    return nodes[:,None], weights,np.array([times[0],times[-1]])