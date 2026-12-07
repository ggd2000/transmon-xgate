from src.pulse import pulse
from pytest import approx

a = [10, 9, 6, 1] #Test heights matching the function Height = 10-t^2
T = 3 #Test duration of pulse
funcpulse = pulse(a, T)

def test_allnodes():
    """Test to check if all the heights given by the cubic spline from pulse.py match the actual heights at the node times."""
    ylist = []
    for i in range(len(a)):
        ylist.append(funcpulse(i))
    assert ylist == approx(a)

def test_quadratic():
    """Test to check if the cubic spline exactly matches the assumed test curve Height=10-t^2."""
    t = 2.5
    actualval = 3.75
    assert funcpulse(t) == approx(actualval)