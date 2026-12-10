#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
extern "C" { int pool_build(int,int,unsigned); void pool_ref(double*,double*); void pool_meta(double*,double*,double*,double*,int*); double eos_deriv_check(); }
int main(){
  printf("eos deriv check (rel, analytic vs quad FD): %.3e\n", eos_deriv_check());
  for(int N: {32,60}){
    int M=512; int R=pool_build(N,M,1234);
    std::vector<double> hi(N*M),lo(N*M),dep(M),st(M),ge(M),dt(M); std::vector<int> cat(M);
    pool_ref(hi.data(),lo.data()); pool_meta(dep.data(),st.data(),ge.data(),dt.data(),cat.data());
    double mx[3]={0,0,0}; double mn[3]={1e9,1e9,1e9};
    for(int m=0;m<M;m++){ double v=0; for(int k=0;k<N;k++) v=std::max(v,std::fabs(hi[k*M+m])); mx[cat[m]]=std::max(mx[cat[m]],v); }
    printf("N=%d rows=%d max|Tend_ref| gate=%.3e resting-step=%.3e baroclinic=%.3e\n",N,R,mx[0],mx[1],mx[2]);
  }
}
