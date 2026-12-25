import numpy as np
from geometry import Wall, paths, unit

eq = np.testing.assert_allclose
rng = np.random.default_rng(114)
for _ in range(100):
    w = Wall(rng.normal(size=3), rng.normal(size=3), rng.normal(size=3), 50, 50)
    s = w.c + 7*w.n + rng.normal()*w.u
    p = w.c + 3*w.n + rng.normal()*w.v
    v = rng.normal(size=3)
    q = w.hit(s,p)
    eq(w.image(w.image(p)),p,atol=1e-12)
    eq(unit(p-q),w.M @ unit(q-s),atol=1e-12)
    y = paths(w,s,p,v)
    eq(y['RR'][0],np.linalg.norm(s-q)+np.linalg.norm(p-q))
    eq(y['DR'][:2],y['RD'][:2])
    eq(y['RR'][0]**2-y['DD'][0]**2,84)
    dt = 1e-5
    plus, minus = [paths(w,s,p+t*v,v) for t in (dt,-dt)]
    for key in ('DD','DR','RD','RR'):
        eq(y[key][1],(plus[key][0]-minus[key][0])/(2*dt),atol=1e-8)
    for vec in rng.normal(size=(3,3)):
        eq(np.linalg.norm(w.M @ vec),np.linalg.norm(vec))
w = Wall([0,0,0],[1,0,0],[0,1,0],1,1)
assert w.hit([2,3,0],[1,3,0]) is None
assert w.hit([2,0,0],[-1,0,0]) is None
print('PASS: 100 oblique walls, four path derivatives, edge and side rejection')
