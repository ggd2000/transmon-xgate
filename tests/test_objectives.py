"""Unit tests for the objective function J using a stub evaluate function
checked against hand calculated values."""
from pytest import approx
from src.objectives import J
asquare=[0.25,0.25,0.25,0.25,0.25]
aregular=[0.1,0.2,0.3,0.2,0.1]
lambda_s, lambda_l, edgeswitch, T=0.2,0.5,1,20
def evaluate(a,T,flag):
    """Stub for the physics function evaluate. Not a real physics implementation."""
    if flag == "white":
        Fwhite= 0.8*sum(x**2 for x in a)*T
        Pleakwhite=0.2*sum(x**2 for x in a)*T
        return Fwhite, Pleakwhite
    if flag == "QS":
        Fqs=0.9*sum(x**2 for x in a)*T
        Pleakqs=0.1*sum(x**2 for x in a)*T
        return Fqs, Pleakqs
def test_Jregular():
    """J with alpha = 0.4, so both noise models are called."""
    Jreg=J(0.4,lambda_s,lambda_l,edgeswitch,T,evaluate,0)
    assert Jreg(asquare)==approx(-3.7250,abs=0.0001)
    assert Jreg(aregular)==approx(-1.8760,abs=0.0001)
def test_Jwhite():
    """J with alpha = 0, so only the white noise model is called."""
    Jwhite=J(0,lambda_s,lambda_l,edgeswitch,T,evaluate,0)
    assert Jwhite(asquare)==approx(-3.3500,abs=0.0001)
    assert Jwhite(aregular)==approx(-1.6480,abs=0.0001)
def test_Jqs():
    """J with alpha = 1, so only the quasistatic noise model is called."""
    Jqs=J(1,lambda_s,lambda_l,edgeswitch,T,evaluate,0)
    assert Jqs(asquare)==approx(-4.2875,abs=0.0001)
    assert Jqs(aregular)==approx( -2.2180,abs=0.0001)
