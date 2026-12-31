// Unit-major within SAR. Same path spectrum, moments and root tolerance as Rust.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double mean(const double *x, int t) {
    double a[8] = {0}, s = 0;
    int j = 0;
    for (; j+8 <= t; j += 8)
        for (int k = 0; k < 8; k++) a[k] += x[j+k];
    for (; j < t; j++) s += x[j];
    for (int j = 0; j < 8; j++) s += a[j];
    return s / t;
}

typedef double pair_t __attribute__((ext_vector_type(2)));

static inline pair_t load_pair(const double *src) {
    pair_t v;
    __builtin_memcpy(&v,src,sizeof v);
    return v;
}

int main(void) {
    FILE *in = fopen("panel.csv", "r");
    char buf[256];
    if (!in || !fgets(buf, sizeof buf, in)) return 1;
    int count = 0, n = 0, t = 0;
    while (fgets(buf, sizeof buf, in)) count++;
    rewind(in);
    double *y = malloc(sizeof(double)*count), *x = malloc(sizeof(double)*count);
    if (!x || !y || !fgets(buf,sizeof buf,in)) return 1;
    for (int i = 0; i < count; i++) {
        char *p = buf;
        if (!fgets(buf, sizeof buf, in)) return 1;
        n = strtol(p,&p,10);
        t = strtol(p+1,&p,10);
        y[i] = strtod(p+1,&p);
        x[i] = strtod(p+1,&p);
    }
    fclose(in);
    if (n < 2 || t < 2 || count != n*t) return 1;
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    double *m = malloc(sizeof(double)*n), *ev = malloc(sizeof(double)*n);
    if (!m || !ev) return 1;
    for (int i = 0; i < n; i++) m[i] = mean(y+i*t,t);
    double s[6] = {0};
    for (int i = 0; i < n; i++) {
        int l = i ? i-1 : 1, r = i+1 < n ? i+1 : i-1;
        double mx = mean(x+i*t,t), mw = (m[l]+m[r])*0.5;
        pair_t a[6][2] = {0};
        int block = 0;
        for (; block+4 <= t; block += 4) {
            for (int h = 0; h < 2; h++) {
                int j = block+2*h;
                pair_t u = load_pair(x+i*t+j)-mx;
                pair_t v = load_pair(y+i*t+j)-m[i];
                pair_t w = (load_pair(y+l*t+j)+load_pair(y+r*t+j))*0.5-mw;
                a[0][h] = __builtin_elementwise_fma(u,u,a[0][h]);
                a[1][h] = __builtin_elementwise_fma(u,v,a[1][h]);
                a[2][h] = __builtin_elementwise_fma(u,w,a[2][h]);
                a[3][h] = __builtin_elementwise_fma(v,v,a[3][h]);
                a[4][h] = __builtin_elementwise_fma(v,w,a[4][h]);
                a[5][h] = __builtin_elementwise_fma(w,w,a[5][h]);
            }
        }
        for (int j = block; j < t; j++) {
            double u = x[i*t+j]-mx, v = y[i*t+j]-m[i];
            double w = (y[l*t+j]+y[r*t+j])*0.5-mw;
            s[0] += u*u; s[1] += u*v; s[2] += u*w;
            s[3] += v*v; s[4] += v*w; s[5] += w*w;
        }
        for (int k=0; k<6; k++) s[k] += a[k][0][0]+a[k][0][1]+a[k][1][0]+a[k][1][1];
    }
    double a=s[3]-s[1]*s[1]/s[0], b=s[4]-s[1]*s[2]/s[0], c=s[5]-s[2]*s[2]/s[0];
    for (int i=0; i<n; i++) ev[i] = cos(M_PI*i/(n-1));
    double lo=-1, hi=1;
    for (int j=0; j<53; j++) {
        double r=(lo+hi)*0.5, tr=0;
        for (int i=0; i<n; i++) tr+=ev[i]/(1-r*ev[i]);
        if (n*(b-r*c)>tr*(a-r*(2*b-r*c))) lo=r;
        else hi=r;
    }
    double rho=(lo+hi)*0.5, beta=(s[1]-rho*s[2])/s[0];
    free(m);
    free(ev);
    clock_gettime(CLOCK_MONOTONIC, &end);
    printf("%.17g %.17g %.17g %d\n", (end.tv_sec-start.tv_sec)*1e3+(end.tv_nsec-start.tv_nsec)*1e-6,beta,rho,count);
    free(x);
    free(y);
}
