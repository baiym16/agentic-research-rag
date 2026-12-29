# Multi-Objective Bayesian Optimization (qEHVI) Campaign Notes

Date: 2026-02-05
Project: sdl_perovskite_photovoltaics

## Optimization Objectives
The closed-loop controller applies parallel expected hypervolume improvement (qEHVI) across three competing objectives: maximizing PCE (%), maximizing ISOS-L-1 T80 stability (h), and minimizing solvent environmental hazard score (0 to 10 scale).

## Green Solvent Trade-Off Findings
Replacing toxic dimethylformamide (DMF) with a greener DMSO/GBL binary solvent mixture lowered the composite environmental hazard score by 65% while incurring only a 0.6 percentage-point reduction in champion PCE relative to DMF baselines. Pareto-optimal formulations clustered near DMSO:GBL volume ratios of 70:30 to 65:35 annealed at 105 to 112 °C.

## FAIR Provenance Architecture
Every candidate formulation proposed by the qEHVI acquisition loop is assigned a persistent UUID linking the proposed parameter dictionary, actual liquid-handler execution logs, optical PL spectra, and final photovoltaic JV curves into a machine-readable research memory.
