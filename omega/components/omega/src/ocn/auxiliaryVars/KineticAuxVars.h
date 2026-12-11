#ifndef OMEGA_AUX_KINETIC_H
#define OMEGA_AUX_KINETIC_H

#include "DataTypes.h"
#include "HorzMesh.h"
#include "OmegaKokkos.h"
#include "VertCoord.h"

#include <string>

#if defined(OMEGA_ENABLE_XPMATH) && !defined(OMEGA_SINGLE_PRECISION)
#ifndef OMEGA_AUXSTATE_XPMATH
#define OMEGA_AUXSTATE_XPMATH 1
#include "AuxiliaryStateXpmath.h"
namespace OMEGA {
using AuxStateXp::AuxStateCompute;
static_assert(sizeof(AuxStateCompute) == sizeof(Real) &&
                  alignof(AuxStateCompute) == alignof(Real),
              "AuxStateCompute must match Real scratch size and alignment");
using ScratchArray1DAuxCompute = ScratchArray1D<AuxStateCompute>;
} // namespace OMEGA
#endif
#endif

namespace OMEGA {

class KineticAuxVars {
 public:
   Array2DReal KineticEnergyCell;
   Array2DReal VelocityDivCell;

   KineticAuxVars(const std::string &AuxStateSuffix, const HorzMesh *Mesh,
                  const VertCoord *VCoord);

   KOKKOS_FUNCTION void
   computeVarsOnCell(const TeamMember &Team, int ICell,
                     const Array2DReal &NormalVelEdge) const {

#ifdef OMEGA_AUXSTATE_XPMATH
      const AuxStateCompute InvAreaCell =
          AuxStateXp::invScalar<AuxStateCompute>(AreaCell(ICell));

      ScratchArray1DAuxCompute KineticEnergyCellTmp(teamScratch(Team),
                                                    NVertLayers);
      ScratchArray1DAuxCompute VelocityDivCellTmp(teamScratch(Team),
                                                  NVertLayers);

      parallelForInner(
          Team, NVertLayers, INNER_LAMBDA(int K) {
             KineticEnergyCellTmp(K) = AuxStateCompute(0.0f);
             VelocityDivCellTmp(K)   = AuxStateCompute(0.0f);
          });

      const int KMin = MinLayerCell(ICell);
      const int KMax = MaxLayerCell(ICell);

      for (int J = 0; J < NEdgesOnCell(ICell); ++J) {
         const int JEdge = EdgesOnCell(ICell, J);
         AuxStateCompute KeFactor, DivFactor;
         AuxStateXp::kineticEdgeFactors<AuxStateCompute>(
             DvEdge(JEdge), DcEdge(JEdge), EdgeSignOnCell(ICell, J),
             InvAreaCell, KeFactor, DivFactor);
         parallelForInner(
             Team, Range{KMin, KMax}, INNER_LAMBDA(int K) {
                AuxStateXp::kineticAccum<AuxStateCompute>(
                    KineticEnergyCellTmp(K), VelocityDivCellTmp(K), KeFactor,
                    DivFactor, NormalVelEdge(JEdge, K));
             });
      }

      parallelForInner(
          Team, Range{KMin, KMax}, INNER_LAMBDA(int K) {
             KineticEnergyCell(ICell, K) =
                 AuxStateXp::toDouble<AuxStateCompute>(KineticEnergyCellTmp(K));
             VelocityDivCell(ICell, K) =
                 AuxStateXp::toDouble<AuxStateCompute>(VelocityDivCellTmp(K));
          });
#else
      const Real InvAreaCell = 1._Real / AreaCell(ICell);

      ScratchArray1DReal KineticEnergyCellTmp(teamScratch(Team), NVertLayers);
      ScratchArray1DReal VelocityDivCellTmp(teamScratch(Team), NVertLayers);

      parallelForInner(
          Team, NVertLayers, INNER_LAMBDA(int K) {
             KineticEnergyCellTmp(K) = 0;
             VelocityDivCellTmp(K)   = 0;
          });

      const int KMin = MinLayerCell(ICell);
      const int KMax = MaxLayerCell(ICell);

      for (int J = 0; J < NEdgesOnCell(ICell); ++J) {
         const int JEdge     = EdgesOnCell(ICell, J);
         const Real AreaEdge = 0.5_Real * DvEdge(JEdge) * DcEdge(JEdge);
         parallelForInner(
             Team, Range{KMin, KMax}, INNER_LAMBDA(int K) {
                KineticEnergyCellTmp(K) += AreaEdge * 0.5_Real * InvAreaCell *
                                           NormalVelEdge(JEdge, K) *
                                           NormalVelEdge(JEdge, K);
                VelocityDivCellTmp(K) -= DvEdge(JEdge) * InvAreaCell *
                                         EdgeSignOnCell(ICell, J) *
                                         NormalVelEdge(JEdge, K);
             });
      }

      parallelForInner(
          Team, Range{KMin, KMax}, INNER_LAMBDA(int K) {
             KineticEnergyCell(ICell, K) = KineticEnergyCellTmp(K);
             VelocityDivCell(ICell, K)   = VelocityDivCellTmp(K);
          });
#endif
   }

   void registerFields(const std::string &AuxGroupName,
                       const std::string &MeshName) const;
   void unregisterFields() const;

 private:
   Array1DI4 NEdgesOnCell;
   Array2DI4 EdgesOnCell;
   Array2DReal EdgeSignOnCell;
   Array1DReal DcEdge;
   Array1DReal DvEdge;
   Array1DReal AreaCell;
   I4 NVertLayers;
   Array1DI4 MinLayerCell;
   Array1DI4 MaxLayerCell;
};

} // namespace OMEGA
#endif
