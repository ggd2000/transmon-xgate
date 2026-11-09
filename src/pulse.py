import math

def pulse(a, t, T):
    """a is the vector of discrete heights of the pulse. t is the time at which height is to be found and T is the total time period of pulse."""
    heightindex = math.floor(len(a)*t/T) if t < T else len(a) - 1 # greatest integer function to find the interval in which a given time lies. 
                                                                  # else is for the edge case of t=T.
    height = a[heightindex]
    return height