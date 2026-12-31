clear all
set more off
import delimited panel.csv, clear asdouble
quietly summarize id
mata:
n=st_numscalar("r(max)")
y=colshape(st_data(.,"y"),rows(st_data(.,"y"))/n)'
x=colshape(st_data(.,"x"),rows(y))'
end
timer clear 1
timer on 1
mata:
x=x:-mean(x)
y=y:-mean(y)
w=(y[.,(2,1..(n-1))]+y[.,(2..n,n-1)])/2
xx=sum(x:*x)
b0=sum(x:*y)/xx
b1=sum(x:*w)/xx
e=y-b0*x
f=w-b1*x
a=sum(e:*e)
b=sum(e:*f)
c=sum(f:*f)
ev=cos(pi()*(0..(n-1))/(n-1))
lo=-1
hi=1
for (j=1;j<=53;j++){
    r=(lo+hi)/2
    tr=sum(ev:/(1:-r*ev))
    if (n*(b-r*c)>tr*(a-r*(2*b-r*c))) lo=r
    else hi=r
}
st_numscalar("rho",(lo+hi)/2)
st_numscalar("beta",b0-b1*(lo+hi)/2)
end
timer off 1
timer list 1
file open result using score.txt, write replace
file write result %21.15g (1000*r(t1)) " " %24.17g (beta) " " %24.17g (rho) " " %12.0f (_N) _n
file close result
