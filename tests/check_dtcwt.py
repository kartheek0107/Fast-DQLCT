"""Compare the C++ filter bank against the dtcwt 0.14.0 toolbox."""
from pathlib import Path
import subprocess
import numpy as np
import dtcwt

# dtcwt 0.14 calls the removed NumPy 1.x conversion API. This shim only
# restores that dtype conversion when checking against NumPy >= 2.
if not hasattr(np, 'asfarray'):
    np.asfarray = lambda x, dtype=np.float64: np.asarray(x, dtype=dtype if np.issubdtype(dtype, np.inexact) else np.float64)
root = Path(__file__).resolve().parents[1]
subprocess.run(['g++','-std=c++23','-O2','-I'+str(root/'include'),
                str(root/'tests/check_dtcwt.cpp'),'-o',str(root/'build/check_dtcwt')],check=True)
rng=np.random.default_rng(294)
cases=[]; expected=[]
t=dtcwt.Transform1d(biort='near_sym_a',qshift='qshift_a')
for n in (1,2,6,17,32,126,896,1024):
    for levels in (1,2,4):
        for kind in ('noise','impulse','constant'):
            x=rng.normal(size=n) if kind=='noise' else np.ones(n) if kind=='constant' else np.eye(1,n,n//2).ravel()
            for threshold in (0.,0.3,-1.):
                p=t.forward(np.pad(x,(0,n%2),mode='edge'),levels)
                lam=threshold
                if lam<0:
                    finest=p.highpasses[0]
                    lam=np.median(np.abs(np.r_[finest.real.ravel(),finest.imag.ravel()]))/0.6745*np.sqrt(2*np.log(n))
                hi=tuple(h*np.maximum(0,1-lam/np.maximum(np.abs(h),1e-300)) for h in p.highpasses)
                y=t.inverse(dtcwt.Pyramid(p.lowpass,hi))[:n]
                if threshold==0: np.testing.assert_allclose(y,x,atol=1e-12)
                cases.append(f'{n} {levels} {threshold} '+' '.join(map(str,x)))
                expected.append(y)
out=subprocess.run([str(root/'build/check_dtcwt')],input='\n'.join(cases)+'\n',text=True,capture_output=True,check=True)
for actual,y in zip(out.stdout.splitlines(),expected,strict=True):
    np.testing.assert_allclose(np.fromstring(actual,sep=' '),y,atol=2e-12,rtol=2e-12)
print(f'PASS: {len(cases)} toolbox comparisons, including zero-threshold round trips')

import pywt
expected=[]
for case in cases:
    values=np.fromstring(case,sep=' ');n,levels=map(int,values[:2]);threshold=values[2];x=values[3:]
    N=2**int(np.ceil(np.log2(n)))
    levels=min(levels,int(np.log2(N)))
    coeffs=pywt.wavedec(np.pad(x,(0,N-n)),'db4',mode='periodization',level=levels)
    if levels:
        if threshold<0: threshold=np.median(np.abs(coeffs[-1]))/.6745*np.sqrt(2*np.log(n))
        coeffs=[coeffs[0]]+[h*np.maximum(0,1-threshold/np.maximum(np.abs(h),1e-300)) for h in coeffs[1:]]
    expected.append(pywt.waverec(coeffs,'db4',mode='periodization')[:n])
out=subprocess.run([str(root/'build/check_dtcwt'),'wavelet'],input='\n'.join(cases)+'\n',text=True,capture_output=True,check=True)
for actual,y in zip(out.stdout.splitlines(),expected,strict=True):
    np.testing.assert_allclose(np.fromstring(actual,sep=' '),y,atol=2e-12,rtol=2e-12)
print(f'PASS: {len(cases)} db4 comparisons against PyWavelets')
