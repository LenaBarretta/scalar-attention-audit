"""Emit the coordinates used in the ordered two-row illustration. Standard library."""
from math import exp
def f(m,x):
    if x==0:return 1.
    if x==1:return 0.
    lo,hi=0.,1.
    for i in range(80):
        u=(lo+hi)/2
        if u**(1-x)+(m-1)*(1-x)*u<x:lo=u
        else:hi=u
    return (m-1)*(u**x-u)/(1+(m-2)*u**x+u)
if __name__=='__main__':
    for m in (7,8):
        print(m)
        for i in range(101):
            x=i/100
            print('(%.2f,%.7f)'%(x,f(m,x)+f(m,1-x)))

