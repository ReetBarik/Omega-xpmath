#include "pgf_core.hpp"
using namespace pgf;
int main(){
  for(double grad: {0.0,1.0,25.0,100.0,200.0}){
    auto pf = makeParams<float>(32,4000,grad*4*1e4,0,0,false,false);
    auto pq = cvtParams<quad>(pf);
    auto Sf = buildState<float>(pf); auto Sq = buildState<quad>(pq);
    printf("grad %5.0f dPfloor: c0 %+.3f Pa  c1 %+.3f Pa | Zfloor err: c0 %+.3e c1 %+.3e m | Zsurf err c0 %+.3e c1 %+.3e\n", grad,
      (double)((quad)Sf.PI[0][32]-Sq.PI[0][32]),(double)((quad)Sf.PI[1][32]-Sq.PI[1][32]),
      (double)((quad)Sf.Z[0][32]-Sq.Z[0][32]),(double)((quad)Sf.Z[1][32]-Sq.Z[1][32]),
      (double)((quad)Sf.Z[0][0]-Sq.Z[0][0]),(double)((quad)Sf.Z[1][0]-Sq.Z[1][0]));
  }
  auto pg = makeParams<float>(32,4000,0,7.5e6,0,true,true); auto pgq=cvtParams<quad>(pg);
  auto Sf=buildState<float>(pg); auto Sq=buildState<quad>(pgq);
  printf("gate: PI floor err c0 %+.3f c1 %+.3f ; PI floor values %.1f %.1f\n",(double)((quad)Sf.PI[0][32]-Sq.PI[0][32]),(double)((quad)Sf.PI[1][32]-Sq.PI[1][32]),(double)Sf.PI[0][32],(double)Sf.PI[1][32]);
}
