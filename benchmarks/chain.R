library(data.table)
d <- fread("panel.csv", nThread=1)
n <- max(d$id)
tt <- max(d$time)
x <- matrix(d$x, tt)
y <- matrix(d$y, tt)
start <- Sys.time()
x <- sweep(x, 2, colMeans(x))
y <- sweep(y, 2, colMeans(y))
w <- (y[,c(2,1:(n-1))] + y[,c(2:n,n-1)]) / 2
xx <- sum(x*x)
b0 <- sum(x*y)/xx
b1 <- sum(x*w)/xx
e <- y - b0*x
f <- w - b1*x
a <- sum(e*e)
b <- sum(e*f)
cc <- sum(f*f)
ev <- cos(pi*(0:(n-1))/(n-1))
score <- function(r) n*(b-r*cc)/(a-2*r*b+r*r*cc) - sum(ev/(1-r*ev))
rho <- uniroot(score, c(-1+1e-12,1-1e-12), tol=1e-15)$root
beta <- b0 - rho*b1
ms <- as.numeric(difftime(Sys.time(),start,units="secs"))*1000
cat(sprintf("%.17g %.17g %.17g %d\n", ms,beta,rho,n*tt))
