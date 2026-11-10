class J:

    """
    Objective function for the pulse heights a.

    1.  alpha is the weight for the quasistatic objective and 1-alpha the weight
        for the white noise objective. alpha must be between 0 and 1, both inclusive.
    2.  lambda_s and lambda_l are the weights for the smoothing and leakage
        penalties respectively.
    3.  edgeswitch says if the ends of the envelope curve are to be included in
        the smoothing penalty: 0 leaves them out, 1 includes them.
    4.  T is the total duration of the pulse.
    5.  evaluate is the function that runs the physics. It takes (a, T, noise),
        with noise either "white" or "QS", and returns (F, Pleak) in that order
        for that noise.
    6.  counter is the number of times the objective function (here objects of
        this class) is called.

    """

    def __init__(self, alpha, lambda_s, lambda_l, edgeswitch, T, evaluate, counter=0):

        self.alpha = alpha
        self.lambda_s = lambda_s
        self.lambda_l = lambda_l
        self.edgeswitch = edgeswitch
        self.evaluate = evaluate
        self.counter = counter
        self.T = T

    def R(self, a):
        """Smoothing penalty: sum of the squared jumps between neighbouring
        heights in a, plus a[0]**2 + a[-1]**2 when edgeswitch is 1."""
        additionalterms = 0 if self.edgeswitch == 0 else a[0]**2 + a[-1]**2
        Rval = 0
        for i in range(0, len(a)-1):
            Rval = Rval + (a[i+1]-a[i])**2
        Rval = Rval + additionalterms
        return Rval

    def __call__(self, a):
        """Returns the value of the objective for the height vector 'a'"""
        if 0 < self.alpha < 1:
            Fwhite, Pleakwhite = self.evaluate(a, self.T, "white")
            FQs, PleakQs = self.evaluate(a, self.T, "QS")
            self.counter = self.counter + 1
            return (self.alpha*(1-FQs) + (1-self.alpha)*(1-Fwhite)
                    + self.lambda_l*(self.alpha*(PleakQs)
                    + (1-self.alpha)*Pleakwhite) + self.lambda_s*self.R(a))

        elif self.alpha == 0:
            Fwhite, Pleakwhite = self.evaluate(a, self.T, "white")
            self.counter = self.counter + 1
            return ((1-Fwhite)
                    + self.lambda_l*(Pleakwhite) + self.lambda_s*self.R(a))
        elif self.alpha == 1:
            FQs, PleakQs = self.evaluate(a, self.T, "QS")
            self.counter = self.counter + 1
            return ((1-FQs)
                    + self.lambda_l*(PleakQs) + self.lambda_s*self.R(a))
        else:
            raise ValueError("Value of alpha must be between 0 and 1 both inclusive.")