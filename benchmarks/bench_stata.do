clear all
set more off
set type double
import delimited panel.csv, clear asdouble
xtset id time
spset id
quietly summarize id
mata: n=st_numscalar("r(max)"); ids=(1::n); W=(abs(ids*J(1,n,1) - J(n,1,1)*ids'):==1)
spmatrix spfrommata W = W ids, normalize(row)
timer clear 1
timer on 1
spxtregress y x, fe dvarlag(W) nolog
timer off 1
matrix list e(b)
timer list 1
file open result using stata.txt, write replace
file write result %21.15g (1000*r(t1)) " " %24.17g (el(e(b),1,1)) " " %24.17g (el(e(b),1,2)) " " %12.0f (e(N)) " " (c(stata_version)) " " (c(flavor)) _n
file close result
