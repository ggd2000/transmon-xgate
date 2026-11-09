from src.pulse import pulse

a = [0.10, 0.20, 0.25, 0.094]
def test_height1():
    assert pulse(a,3,20)==0.1
def test_height2():
    assert pulse(a,12,20)==0.25
def test_height3():
    assert pulse(a,20,20)==0.094
