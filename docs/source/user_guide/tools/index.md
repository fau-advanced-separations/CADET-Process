(tools_guide)=
# Tools

**CADET-Process** provides various tools that can be used for pre- and postprocessing.

## Model Builder

The {mod}`~CADETProcess.modelBuilder` module simplifies the setup of compartment models for bioreactors and zonal rate models for membrane chromatography.
It also supports carousel and simulated moving bed (SMB) systems, where column positions change during operation.

```{toctree}
:maxdepth: 2

carousel_builder
smb_design
compartment_builder
zonal_rate_model_builder
```

## Buffer equlibria and pH

The {mod}`~CADETProcess.equilibria` module contains methods to calculate buffer capacity and simulate pH using deprotonation reactions.
These tools are essential for the optimization of bioprocesses and the design of chromatographic separation processes, where accurate pH control is critical for efficient separation.

```{toctree}
:maxdepth: 2

deprotonation_reactions
buffer_capacity
```
