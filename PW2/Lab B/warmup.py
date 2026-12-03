import numpy as np
from scipy.optimize import newton, minimize


def f(x):
    return (x - 3)**2 + 1


def df(x):
    return 2 * (x - 3)


def ddf(x):
    return 2


# gradient descent
x = 0
learning_rate = 0.1

for i in range(100):
    x = x - learning_rate * df(x)

print("Gradient descent:", x)

# newton's method
x_newton = newton(df, x0=0, fprime=ddf)
print("Newton's method:", x_newton)

# SLSQP
result = minimize(f, x0=[0], method="SLSQP")
print("SLSQP:", result.x[0])
# part 2B: harder function

def g(x):
    return x**4 - 3*x**2 + x + 5


def dg(x):
    return 4*x**3 - 6*x + 1


def ddg(x):
    return 12*x**2 - 6


# starting point x0 = 0
x = 0
for i in range(100):
    x = x - 0.01 * dg(x)
print("Gradient descent from 0:", x)

x_newton = newton(dg, x0=0, fprime=ddg)
print("Newton from 0:", x_newton)

result = minimize(g, x0=[0], method="SLSQP")
print("SLSQP from 0:", result.x[0])
# Starting point x0 = 2

x = 2
for i in range(100):
    x = x - 0.01 * dg(x)
print("Gradient descent from 2:", x)

x_newton = newton(dg, x0=2, fprime=ddg)
print("Newton from 2:", x_newton)

result = minimize(g, x0=[2], method="SLSQP")
print("SLSQP from 2:", result.x[0])