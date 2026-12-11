# Tendencies Kernel Inventory (xpmath Float-Float Conversion)

Three functions in `omega/components/omega/src/ocn/Tendencies.cpp` (with functor bodies in `TendencyTerms.h`), totaling **23 launches/step** in the QU240 60-step benchmark (~1350 us/step FP64 baseline).

## 1. `computePseudoThicknessTendenciesOnly` (2 launches/step in QU240, ~34 us/step)

| Launch | Functor / Location | Active in QU240 | Inputs | Arithmetic | Outputs |
| --- | --- | --- | --- | --- | --- |
| 1 | Zero init (`Tendencies.cpp:826`) | Yes (1/step) | `MinLayerCell`, `MaxLayerCell` | Zero fill (`= 0`) | `PseudoThicknessTend(ICell, K)` |
| 2 | `PseudoThicknessFluxDivOnCell` (`TendencyTerms.h:40`) | Yes (1/step) | `AreaCell`, `DvEdge`, `EdgeSignOnCell`, `FluxPseudoThickEdge`, `NormalTransportVelocity` | `InvAreaCell = 1 / AreaCell`; edge gather `DivTmp(K) -= DvEdge * EdgeSignOnCell * ThickFlux * Vel * InvAreaCell`; `Tend -= DivTmp` | `PseudoThicknessTend(ICell, K)` |
| — | `SfcThicknessForcingOnCell` (`TendencyTerms.h:515`) | No | `SnowFlux`, `RainFlux`, `EvaporationFlux`, `SeaIceFreshWaterFlux`, `IceRunoffFlux`, `RiverRunoffFlux`, `SeaIceSaltFlux`, `RhoSw` | Sum freshwater + salt fluxes, divide by `RhoSw`, accumulate at `KTop` | `PseudoThicknessTend(ICell, KTop)` |

*(Note: `VAdv->computePseudoThicknessVAdvTend` is in `VertAdv`, not `Tendencies`.)*

## 2. `computeVelocityTendenciesOnly` (4 launches/step in QU240, ~286 us/step)

| Launch | Functor / Location | Active in QU240 | Inputs | Arithmetic | Outputs |
| --- | --- | --- | --- | --- | --- |
| 1 | `PotentialVortHAdvOnEdge` (`TendencyTerms.h:99,137`) | Yes (1/step) | `NormRVortEdge`, `NormFEdge` (PVFlux mode), `FluxPseudoThickEdge`, `NormalVelEdge`, `WeightsOnEdge`, `EdgeMask` | Edge-on-edge gather: `NormVort = 0.5 * (RV(I)+F(I)+RV(J)+F(J))`; `VortTmp += Weights * Thick * Vel * NormVort`; `Tend += EdgeMask * VortTmp` | `NormalVelocityTend(IEdge, K)` |
| 2 | `KEGradOnEdge` (`TendencyTerms.h:255`) | Yes (1/step) | `KECell`, `DcEdge`, `EdgeMask` | `InvDcEdge = 1 / DcEdge`; `Tend -= EdgeMask * (KE(c1) - KE(c0)) * InvDcEdge` | `NormalVelocityTend(IEdge, K)` |
| 3 | `VelocityDiffusionOnEdge` (`TendencyTerms.h:334`) | Yes (1/step) | `DivCell`, `RVortVertex`, `DcEdge`, `DvEdge`, `ViscDel2`, `MeshScalingDel2`, `EdgeMask` | `Del2U = (Div(c1)-Div(c0))/Dc - (RV(v1)-RV(v0))/Dv`; `Tend += EdgeMask * ViscDel2 * Scale * Del2U` | `NormalVelocityTend(IEdge, K)` |
| 4 | `VelocityHyperDiffOnEdge` (`TendencyTerms.h:388`) | Yes (1/step) | `Del2DivCell`, `Del2RVortVertex`, `DcEdge`, `DvEdge`, `ViscDel4`, `DivFactor`, `MeshScalingDel4`, `EdgeMask` | `Del2U = DivFactor*(D2Div(c1)-D2Div(c0))/Dc - (D2RV(v1)-D2RV(v0))/Dv`; `Tend -= EdgeMask * ViscDel4 * Scale * Del2U` | `NormalVelocityTend(IEdge, K)` |
| — | `SSHGradOnEdge` (`TendencyTerms.h:294`) | No | `SshCell`, `DcEdge`, `Gravity`, `EdgeMask` | `Tend -= EdgeMask * Gravity * (Ssh(c1) - Ssh(c0)) / DcEdge` | `NormalVelocityTend(IEdge, K)` |
| — | `SfcStressForcingOnEdge` (`TendencyTerms.h:441`) | No | `NormalStressEdge`, `MeanPseudoThickEdge`, `RhoSw`, `EdgeMask` | At `K == KMin`: `Tend += EdgeMask * (1 / Thick) * Stress / RhoSw` | `NormalVelocityTend(IEdge, KMin)` |
| — | `BottomDragOnEdge` (`TendencyTerms.h:476`) | No | `NormalVelEdge`, `KECell`, `MeanPseudoThickEdge`, `Coeff`, `EdgeMask` | At `KBot`: `VelNorm = sqrt(KE(c0) + KE(c1))`; `Tend -= EdgeMask * Coeff * VelNorm * (1 / Thick) * Vel` | `NormalVelocityTend(IEdge, KBot)` |

*(Note: `VCoord->zeroEdgeField`, `VAdv->computeVelocityVAdvTend`, `PGrad->computeBarotropicPressureGrad`, and `PGrad->computePressureGrad` belong to `VertCoord`, `VertAdv`, and `PressureGrad`.)*

## 3. `computeTracerTendenciesOnly` (17 launches/step in QU240, ~1030 us/step)

| Launch | Functor / Location | Active in QU240 | Inputs | Arithmetic | Outputs |
| --- | --- | --- | --- | --- | --- |
| 1 | `Tend:LocTracerTend.init` (`Tendencies.cpp:1133`) | Yes (1/step) | `MinLayerCell`, `MaxLayerCell` | Zero fill (`= 0`) | `TracerTend(L, ICell, K)` |
| 2 | `FCTProvisionaLayerThicknesses` (`TendencyTerms.h:741`) | Yes (1/step) | `LayerThickness`, `AreaCell`, `DvEdge`, `EdgeSignOnCell`, `FluxPseudoThickEdge`, `NormalTransportVelocity`, `TotalVerticalTransportPseudoVelocity`, `Dt` | Edge gather `HProv = H + sum((Dt/Area)*Dv*Sign*Thick*Vel)`; `HProvInv = 1/HProv`; `HNewInv = 1/(HProv - Dt*W(K) + Dt*W(K+1))` | `HProv`, `HProvInv`, `HNewInv` |
| 3–4 | `FCTTracerCurFill` (`TendencyTerms.h:783`) | Yes (2/step, L=0,1) | `TracerArray` | Copy `TracerArray` into `TracerCur`, `TracerMin`, `TracerMax` | `TracerCur`, `TracerMin`, `TracerMax` |
| 5–6 | `FCTTracerMinMax` (`TendencyTerms.h:799`) | Yes (2/step, L=0,1) | `TracerCur`, `CellsOnCell` | Neighbor min/max comparisons | `TracerMin`, `TracerMax` |
| 7–8 | `FCTHighAndLowOrderFlux` (`TendencyTerms.h:819`) | Yes (2/step, L=0,1) | `FluxPseudoThickEdge`, `NormalTransportVelocity`, `AdvCoefs`, `AdvCoefs3rd`, `Coef3rdOrder`, `AdvMaskHighOrder`, `DvEdge`, `TracerCur` | Stencil gather of 3rd/4th-order flux + 2nd-order boundary blend; upwind `LowOrderFlx`; `HighOrderFlx -= LowOrderFlx` | `HighOrderFlx`, `LowOrderFlx` |
| 9–10 | `FCTFluxInOut` (`TendencyTerms.h:874`) | Yes (2/step, L=0,1) | `AreaCell`, `EdgeSignOnCell`, `LowOrderFlx`, `HighOrderFlx`, `TracerCur`, `LayerThickness`, `HProvInv`, `TracerMin`, `TracerMax`, `Dt`, `Eps` | Edge gather `WorkTend`, `FlxIn`, `FlxOut`; upwind update `TracerUpwindNew`; FCT limiter ratios clamped to `[0, 1]` | `WorkTend`, `FlxIn`, `FlxOut` |
| 11–12 | `FCTRescaleHighOrderFlux` (`TendencyTerms.h:933`) | Yes (2/step, L=0,1) | `HighOrderFlx`, `FlxIn`, `FlxOut` | Rescale `HighOrderFlx` by `min(FlxOut(c1), FlxIn(c2))` or `min(FlxIn(c1), FlxOut(c2))` | `HighOrderFlx` |
| 13–14 | `FCTAccumulateHighOrderFlux` (`TendencyTerms.h:953`) | Yes (2/step, L=0,1) | `AreaCell`, `EdgeSignOnCell`, `HighOrderFlx`, `WorkTend`, `TracerCur`, `LayerThickness`, `HProvInv`, `Dt` | Edge gather `WorkTend += (Sign/Area)*HighOrderFlx`; provisional `TracerCur`; `TracerTend += WorkTend` | `WorkTend`, `TracerCur`, `TracerTend(L, ICell, K)` |
| 15 | `Tend:ProvTracers` (`Tendencies.cpp:1265`) | Yes (1/step) | `TracerArray`, `PseudoThickCell`, `TracerTend`, `ProvPseudoThick`, `Dt` | `(Tracer * H + Dt * Tend) / ProvH` | `ProvTracers(L, ICell, K)` |
| 16 | `TracerDiffOnCell` (`TendencyTerms.h:1100`) | Yes (1/step) | `TracerArray`, `MeanPseudoThickEdge`, `AreaCell`, `DvEdge`, `DcEdge`, `MeshScalingDel2`, `EdgeSignOnCell`, `EdgeMask`, `EddyDiff2` | Edge gather `DiffTmp -= Mask*Sign*(Scale*Dv/Dc)*H*dT`; `Tend += EddyDiff2 * DiffTmp / Area` | `TracerTend(L, ICell, K)` |
| 17 | `TracerHyperDiffOnCell` (`TendencyTerms.h:1199`) | Yes (1/step) | `Del2TracersCell`, `AreaCell`, `DvEdge`, `DcEdge`, `MeshScalingDel4`, `EdgeSignOnCell`, `EdgeMask`, `EddyDiff4` | Edge gather `HypTmp -= Mask*Sign*(Scale*Dv/Dc)*d(Del2T)`; `Tend -= EddyDiff4 * HypTmp / Area` | `TracerTend(L, ICell, K)` |
| — | `TracerHorzAdvOnCell` non-FCT (`TendencyTerms.h:648,706`) | No | `TracerArray`, `FluxPseudoThickEdge`, `NormalTransportVelocity`, `AdvCoefs`, `AdvCoefs3rd`, `DvEdge`, `AreaCell`, `EdgeSignOnCell` | High/low-order edge flux + cell divergence | `HighOrderFlxHorz`, `TracerTend` |
| — | `FCTComputeBudgetAdvectionEdgeFlux` (`TendencyTerms.h:998`) | No | `LowOrderFlx`, `HighOrderFlx`, `DvEdge` | `(LowOrderFlx + HighOrderFlx) / DvEdge` | `ActiveTracerHorizontalAdvectionEdgeFlux` |
| — | `SurfaceTracerRestoringOnCell` (`TendencyTerms.h:1342`) | No | `PistonVelocity`, `TracersMonthlySurfClimoCell`, `TracerArray` | `Tend += PistonVelocity * (Climo - Tracer)` | `TracerTend(L, ICell, KMin)` |
| — | `SfcTracerForcingOnCell` (`TendencyTerms.h:551`) | No | Surface heat/mass fluxes, `TracerArray`, `Cp0Sw`, `LatIce`, `HFluxFac`, `SFluxFac` | Enthalpy + heat flux sum, salt flux | `TracerTend`, `SurfaceTracerFlux`, `ExtraEnergy` |
| — | `KPPNonLocalTracerFluxOnCell` & diags (`TendencyTerms.h:1170`, `Tendencies.cpp:1416`) | No (disabled via SfcTracerForcing=false) | `SurfaceTracerFlux`, `VertNonLocalFlux` | `SurfaceTracerFlux * (VertNonLocalFlux(K) - VertNonLocalFlux(K+1))` | `TracerTend`, `KPPNonLocalTracerTempTendDiag`, `ColumnSumDiag` |
| — | `PenetratingShortwaveOnCell` (`TendencyTerms.h:1272`) | No | `GeomZInterface`, `ShortWaveHeatFlux`, `ExtinctionCoeffRed/Blue`, `HFluxFac` | 3-band exponential attenuation + layer flux divergence | `TracerTend(TempIndex, ICell, K)` |

*(Note: `VAdv->computeTracerVAdvTend` is in `VertAdv`.)*
