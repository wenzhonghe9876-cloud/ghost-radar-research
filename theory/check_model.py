"""Constructive counterexample, not a dataset performance measurement."""
import numpy as np
from geometry import Wall, paths, observation

wall = Wall([0,0,10],[1,0,0],[0,1,0],5,10)
stations = np.array([[30,y,z] for y,z in
                     [(6,4),(-7,5),(8,4),(-6,4),(7,5),(-8,5),(6,5),(-7,4)]],float)


def clear(a,b):
    # Opaque screen at x=20. No segment in this example lies in its plane.
    if a[0] == b[0]:
        return True
    f = (20-a[0])/(b[0]-a[0])
    y,z = (a+f*(b-a))[1:]
    return not (0 <= f <= 1 and abs(y)<=4.2 and 0<=z<=9)


for n in (3,5,8):
    peaks = np.zeros(3)
    for t in np.arange(200)*.05:
        p = np.array([10,.1*np.sin(t),10+.1*np.cos(t)])
        v = np.array([0,.1*np.cos(t),-.1*np.sin(t)])
        image = np.array([-10,p[1],p[2]])
        for s in stations[:n]:
            y = paths(wall,s,p,v,clear)
            assert set(y)=={'RR'}
            q = wall.hit(s,p)
            # Independent physical broken-ray length, speed and arrival bearing.
            measured = np.r_[np.linalg.norm(s-q)+np.linalg.norm(q-p),
                             (p-q)@v/np.linalg.norm(p-q),(q-s)/np.linalg.norm(q-s)]
            ref = observation(s,image,v)
            np.testing.assert_allclose(y['RR'],measured,atol=1e-12,rtol=0)
            diff = np.abs(measured-ref)
            peaks = np.maximum(peaks,[diff[0],diff[1],diff[2:].max()])
            np.testing.assert_allclose(s+measured[0]*measured[2:],image,atol=1e-12,rtol=0)
    assert max(peaks)<1e-12
    print(n,'stations, 200 frames, max range / speed / bearing-component error',peaks)
# A central station loses both paths. Removing the screen restores all four.
assert not paths(wall,np.array([30.,0.,4.]),p,v,clear)
assert len(paths(wall,stations[0],p,v))==4
assert wall.hit(np.array([30.,25.,4.]),p) is None
print('PASS: screen, visibility and finite-wall negative controls')
