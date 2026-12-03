"""Physical placements and supported boundaries for finite-height, single-frequency Meep observations."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class GuideModel(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False,strict=True)


class GuideSource(GuideModel):
    kind: Literal["electric-dipole","guided-mode"]
    x_um: float
    y_um: float=0.
    z_um: float=0.
    amplitude: float=Field(default=1.,ge=-10.,le=10.)
    component: Literal["Ex","Ey","Ez"] | None = None
    band: int | None = Field(default=None,ge=1,le=4)
    direction: Literal[-1,1] | None = None

    @model_validator(mode="after")
    def physical(self):
        if self.amplitude==0:
            raise ValueError("Set a nonzero signed source amplitude.")
        if self.kind=="electric-dipole":
            if self.component is None or self.band is not None or self.direction is not None:
                raise ValueError("A dipole needs an electric component. Remove modal band and direction.")
        elif self.band is None or self.direction is None or self.component is not None or self.y_um!=0 or self.z_um!=0:
            raise ValueError("A guided-mode source needs a band, signed X direction and centered transverse aperture.")
        return self


class GuideSheetSource(GuideModel):
    mode_band: Literal[1,2] | None = Field(default=None,exclude_if=lambda value:value is None)
    x_um: float
    component: Literal["Ey","Ez"] = "Ey"
    amplitude: float = Field(default=1.,ge=-10.,le=10.)
    direction: Literal["+","-"] | None = Field(default=None,exclude_if=lambda value:value is None)

    @model_validator(mode="after")
    def nonzero(self):
        if self.mode_band and self.component!="Ey":
            raise ValueError("The guided-mode source supports the quasi-TE family.")
        if self.amplitude == 0.:
            raise ValueError("Set a nonzero signed sheet amplitude.")
        return self


class GuidePoint(GuideModel):
    x_um: float
    y_um: float
    z_um: float


class GuideExperiment(GuideModel):
    sources: list[GuideSource]=Field(min_length=1,max_length=4)
    monitor_x_um: list[float]=Field(min_length=1,max_length=4)
    bands: list[int]=Field(min_length=1,max_length=4)
    field_probes_um: list[GuidePoint]=Field(default_factory=list,max_length=4,exclude_if=lambda v:not v)
    y_boundary: Literal["pml","periodic"]="pml"
    z_boundary: Literal["pml","periodic"]="pml"

    @model_validator(mode="after")
    def distinct(self):
        coords=[(p.x_um,p.y_um,p.z_um) for p in self.field_probes_um]
        if len(set(coords))!=len(coords):
            raise ValueError("Select distinct 3D field-probe locations.")
        if len(set(self.monitor_x_um))!=len(self.monitor_x_um):
            raise ValueError("Use distinct monitor planes.")
        if sorted(set(self.bands))!=self.bands or min(self.bands)<1 or max(self.bands)>4:
            raise ValueError("Select increasing, distinct MPB band numbers in the range 1–4.")
        return self

    def check_domain(self,study):
        if study.solver!="meep" or study.device!="cpu":
            raise ValueError("Configurable 3D sources and modal readout require Meep CPU.")
        if self.z_boundary=="periodic" and study.substrate:
            raise ValueError("A repeated substrate-to-air seam would change this guide. Use absorbing Z or a symmetric-clad guide.")
        guard=1/study.resolution
        limits={k:getattr(study.geometry.domain,k)/2-(study.pml_um if b=="pml" else 0)-guard
                for k,b in (("x","pml"),("y",self.y_boundary),("z",self.z_boundary))}
        if any(abs(getattr(s,k+"_um"))>bound for s in self.sources for k,bound in limits.items()):
            raise ValueError("Move every source into the physical domain, at least one cell from its boundary or absorber.")
        if any(abs(getattr(p,k+"_um"))>bound for p in self.field_probes_um for k,bound in limits.items()):
            raise ValueError("Move each field probe at least one cell inside the nonabsorbing region.")
        if any(abs(x)>limits["x"] for x in self.monitor_x_um):
            raise ValueError("Modal monitors must lie at least one cell inside the nonabsorbing region.")
        if any(abs(x-y)<guard for i,x in enumerate(self.monitor_x_um) for y in self.monitor_x_um[i+1:]):
            raise ValueError("Leave at least one grid cell between monitor planes.")
        if any(abs(x-s.x_um)<guard for x in self.monitor_x_um for s in self.sources):
            raise ValueError("Separate the modal planes from sources by at least one cell.")
        if study.duration_fs*.299792458 < 2*4/(.6/study.wavelength_um)+study.wavelength_um:
            raise ValueError("Increase duration so the Gaussian drive ends at least one optical cycle before readout.")
