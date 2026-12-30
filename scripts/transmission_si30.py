"""Bind pre-existing passively fitted and tabulated silicon predictions without the target."""
from decimal import Decimal as D, localcontext
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

from scripts import check_silicon_intersections as prior

DOC = prior.DOC
PLAN = "3a8bbc913918df35ce9a8ebcabd247f15eb69898806c2b00cdd98a5cae58e432"
NM = range(740, 850, 10)
PI = D("3.1415926535897932384626433832795028841971693993751")


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def coeffs(raw):
    with ZipFile(io.BytesIO(raw)) as src:
        lines = src.read("alphaSi_data.txt").decode("latin1").splitlines()
    ct = {}
    for line in lines[lines.index("lambda [nm]\tcT [1/K]")+1:]:
        columns = line.split()
        if columns and columns[0].isdigit() and int(columns[0]) in NM:
            if len(columns) != 2 or int(columns[0]) in ct:
                raise ValueError("Repeated or invalid temperature entry")
            ct[int(columns[0])] = D(columns[1])
    if sorted(ct) != list(NM):
        raise ValueError("Temperature grid changed")
    return ct


def forecast(base):
    plan = json.loads(prior.checked(DOC/"transmission-si30-protocol.json", PLAN))
    prior.checked(Path(prior.__file__), plan["loader"])
    old = json.loads(prior.checked(prior.PLAN, plan["prior"]))
    raw, fits, _ = prior.inputs(base, old)
    mid = json.loads(prior.checked(DOC/"silicon-midpoints-protocol.json",
                                  old["inputs"]["silicon-midpoints-protocol.json"]))
    ct = coeffs(prior.checked(base/"independent-silicon-observations/isfh-alpha.zip", mid["isfh"]))
    historical = {}
    data = prior.checked(base/"local-qualification-inputs/silicon-source-tables/Green-2008.yml", mid["green"])
    for line in data.decode().split("data: |")[1].splitlines():
        if line.startswith("        "):
            um, _, k = map(D, line.split())
            if 1000*um in NM:
                historical[int(1000*um)] = k
    if sorted(historical) != list(NM):
        raise ValueError("Incomplete dependence check")

    result = {}
    with localcontext() as ctx:
        ctx.prec = 42
        for key, table in raw.items():
            factor = PI if key == "S" else D(1)
            result[key] = {nm: tuple(D(x.numerator)/x.denominator/factor for x in table[nm]) for nm in NM}
        result["S300"] = {nm: tuple(v*(D(300)/295)**(295*ct[nm]) for v in result["S"][nm]) for nm in NM}
    for name, key in (("jellison-room-temperature", "J_fit"), ("silicon-295K", "S_fit")):
        row = fits["transfer"][name+".json"]
        if row["nm"] != list(NM if key == "J_fit" else NM[6:]):
            raise ValueError("Unexpected passive forecast support")
        result[key] = {nm: (D(str(v)),) for nm, v in zip(row["nm"], row["scores"]["predicted_k"], strict=True)}
    return result, historical


if __name__ == "__main__":
    predictions, dependent = forecast(prior.ROOT/"datasets")
    print(json.dumps(dict(plan=PLAN, generator=sha256(Path(__file__).read_bytes()).hexdigest(),
                          forecasts=digest(predictions), dependent=digest(dependent)), indent=1))
