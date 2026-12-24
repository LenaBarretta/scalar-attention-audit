"""Table for the plot of the limiting family with the optimal constant h."""
import math
lo,hi=2.,3.
for _ in range(70):
    h=(lo+hi)/2
    if (h-2)*math.exp(h)<4:lo=h
    else:hi=h
C=h*h/(2+math.exp(h))
print(f'% h={h:.14f}, C={C:.14f}, y-axis scaled by 50 after subtracting 0.34')
print(r'\draw[teal,line width=1.12pt] plot coordinates {')
for i in range(4,81):
    A=i/2
    T2=A+math.log1p(-math.exp(-A))+math.log1p(math.exp(h))
    z=h*h/T2
    Y=math.expm1(z)/(1+math.exp(z)+math.exp(h))
    print(f'({A:.1f},{50*(A*Y-.34):.7f})',end='\n' if i%5==0 else ' ')
print('};')

