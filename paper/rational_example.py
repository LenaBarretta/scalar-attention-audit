"""Check the four-token example with Python 3 and no third-party packages."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, combinations, product
from math import gcd


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def outer(x):
    return [[F(a)*b for b in x] for a in x]


v = (-3, 1, 2, 3)
w = (F(-9, 4), F(3, 4), F(3, 2), 4)
a, b = v[:3] + (4,), v[:3] + (-4,)
M = outer(v)
M[3][3] += 7
for i, j in product(range(4), repeat=2):
    require(8*M[i][j] == 7*outer(a)[i][j] + outer(b)[i][j], 'mean Gram')
    require(M[i][j] == outer(v if i < 3 else w)[i][j], 'row Gram')
    require(M[i][j].denominator == 1, 'nonintegral exponent')
require(all(abs(t) <= 4 for u in (v, w, a, b) for t in u), 'box')


def restriction(indices):
    rows = []
    for i in indices:
        row = [F(2)**int(M[i][j]) for j in indices]
        rows += [x/sum(row) for x in row]
    return tuple(rows)


P = restriction(range(4))
from ordered import violations
ordered_rows=[P[i:i+4] for i in range(0,16,4)]
require(max(violations(ordered_rows,range(4)))<0,'fixed order interior')
slack = (P[10]-P[9] - F(74,1000) - 2*(1-P[0]+P[4]+1-P[15]) - P[8])
require(F(4819, 100000) < slack < F(4820, 100000), 'separation')
print('Cut violation', slack)


def check_simplex(n, points, target):
    """Use d independent row coordinates and one affine coordinate."""
    d = n*(n-1)
    require(len(points) == d+1, 'simplex size')
    rows = [[F(p[i]) for p in points] + [target[i]]
            for i in range(n*n) if i % n != n-1]
    rows.append([F(1)]*(d+2))
    for i in range(d+1):
        pivot = next((j for j in range(i, d+1) if rows[j][i]), None)
        require(pivot is not None, 'affine dependence')
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [x/rows[i][i] for x in rows[i]]
        for j in range(d+1):
            if j != i:
                rows[j] = [x-rows[j][i]*y for x,y in zip(rows[j], rows[i])]
    weights = [row[-1] for row in rows]
    require(min(weights)>0 and sum(weights)==1, 'barycentric coordinates')
    for i in range(n*n):
        require(sum(z*p[i] for z,p in zip(weights,points)) == target[i], 'equality')
    common = 1
    for z in weights:
        common = common*z.denominator//gcd(common,z.denominator)
    print('Dimension', d, 'minimum weight', min(weights))
    print('Numerators', [int(common*z) for z in weights], 'over', common)
    return weights


# Key order, consecutive gap exponents, signed row codes.
independent = [
    ('1324','132',( 2, 1,-1, 1)), ('1423','132',( 2, 0,-1, 1)),
    ('2143','123',(-2,-1, 1, 1)), ('1234','123',(-1, 1, 1, 1)),
    ('1234','132',(-1, 2, 1, 1)), ('1234','132',(-1, 2, 2, 1)),
    ('1243','321',(-1, 3, 2, 1)), ('1243','312',(-1, 3,-1, 1)),
    ('1324','132',(-1, 2, 1, 1)), ('1324','321',(-1, 2, 3, 1)),
    ('1432','123',(-1, 1,-2, 1)), ('1432','123',(-1, 1,-2,-3)),
    ('1234','132',(-1,-2, 2, 1))]


def decode(spec):
    order, powers, codes = spec
    require(sorted(order) == list('1234') and sorted(powers) == list('123'), 'order')
    flat = []
    for c in codes:
        require(abs(c)<4, 'row code')
        perm, gaps = (order,powers) if c<0 else (order[::-1],powers[::-1])
        if c:
            s = abs(c)
            require(all(t<gaps[s-1] for t in gaps[:s-1]), 'dominant boundary')
            perm = perm[:s]
        flat += [F(int(j in perm), len(perm)) for j in '1234']
    return tuple(flat)


weights = check_simplex(4, list(map(decode, independent)), P)
require(min(weights) == F(1,11197099), 'minimum')
letters = dict(A=(2,0,0), B=(1,1,0), D=(0,1,1), E=(0,0,2))
ternary = sorted({tuple(F(letters[word[i]][j],2) for i in order for j in order)
                  for order in permutations(range(3))
                  for word in ('EEE','AEE','BEE','DEE','ADE')})
require(len(ternary) == 27, 'three-token dictionary')
supports = [(0,7,14,16,17,18,24), (6,10,14,15,23,24,26),
            (6,10,14,15,17,24,26), (0,3,4,6,8,15,17)]
for indices, supp in zip(combinations(range(4),3), supports):
    print('Tokens', tuple(i+1 for i in indices))
    check_simplex(3, [ternary[i] for i in supp], restriction(indices))


# Rational upper bound on g(h,L)-2/(1+exp(L)).
GRID = 1 << 26
UNIT = 1 << 96


@lru_cache(None)
def exp_floor(a,b=GRID):
    """Return an integer lower bound for UNIT*exp(a/b)."""
    require(b>0, 'denominator')
    z = max(0, UNIT+(a*UNIT)//(b<<28))
    for _ in range(28):
        z = z*z//UNIT
    return z


def certify():
    require(exp_floor(4,1)>48*UNIT and exp_floor(2,1)>7*UNIT, 'tails')
    stack = [(0,4*GRID,0,32*GRID)]
    count = 0
    while stack:
        h,k,l,r = stack.pop()
        count += 1
        if h >= r:
            continue
        z = exp_floor(-k*k,GRID*(l-k)) if l>k else 0
        num = UNIT-z
        den = UNIT+exp_floor(h)+z
        y = exp_floor(-r)
        if (1000*num-74*den)*(UNIT+y) <= 2000*y*den:
            continue
        require(max(k-h,r-l)>1, 'subdivision exhausted')
        if k-h>r-l:
            mid = (h+k)//2
            stack.extend(((h,mid,l,r),(mid,k,l,r)))
        else:
            mid = (l+r)//2
            stack.extend(((h,k,l,mid),(h,k,mid,r)))
    return count


print('Boxes visited', certify())
print('All checks passed')

# A valid tied mixture with an infeasible renormalized principal triple.
def tied_row(u,i):
    r=[2**(u[i]*v) for v in u]
    return [F(x,sum(r)) for x in r]
for i in (0,1):
    row=[(x+y)/2 for x,y in zip(tied_row([1,3,0,4],i),tied_row([3,1,0,4],i))]
    assert row[1-i]/sum(row[:3])==F(688,1201)>F(1,2)
print('PASS: separately normalized triple fails for a two-head tied mixture.')
