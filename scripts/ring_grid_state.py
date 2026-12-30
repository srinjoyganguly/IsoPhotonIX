"""Rolling Yee state and signed prefixes for a single loaded, matched-wall ring."""
import hashlib
import json
import math
import time

import numpy as np

from scripts.metric_native_checkpoint import Checkpoint, durable_json, known_file, sha


def signatures(state,observations):
    import jax
    tree = jax.tree_util.tree_leaves((state[1].fields,state[1].detector_states,observations))
    return [(str(a.dtype),list(a.shape),hashlib.sha256(np.ascontiguousarray(a)).hexdigest()) for a in tree]


def validate(manifest,binding):
    if manifest["binding"]!=binding:
        raise ValueError("Ring restart has different inputs or placement")
    n = binding["stride"]*binding["interval"]
    end = 0
    for row in manifest["windows"]:
        perf = row["performance"]
        if (row["start"]!=end or row["end"]!=end+n or perf["steps"]!=n
                or perf["step_batches"]*binding["chunk"]!=binding["interval"]
                or row["file"]!=f"window-{end+n}.npz"
                or not all(0<x<math.inf for x in (perf["synchronized"],perf["events"]))):
            raise ValueError("Discontinuous signed ring prefix or missing GPU clock")
        end+=n
    if (not end or manifest["end"]!=end or end>=binding["samples"]*binding["stride"]
            or manifest["state_file"]!=f"yee-{end}.npz"):
        raise ValueError("Inconsistent ring restart step")


class RingState(Checkpoint):
    def __init__(self,root,target,metadata,stride,chunk,size,timer):
        self.root = root
        root.mkdir(exist_ok=True)
        if root.is_symlink():
            raise ValueError("Unsafe ring checkpoint location")
        self.file = known_file(root,"resume.json")
        self.witness = known_file(root,"pilot.json")
        self.timer = timer
        self.target = target
        self.binding = dict(source=metadata,device=str(target),model=target.device_kind,
                            stride=stride,chunk=chunk,interval=128*chunk,samples=size)
        self.manifest = None
        self.start = 0
        self.prefix = ([],[],[],[])
        self.prev = (0.,0.,0)
        if not self.file.exists():
            if any(root.iterdir()):
                raise ValueError("Uncommitted restart files need review")
            return
        self.manifest = json.loads(self.file.read_bytes())
        validate(self.manifest,self.binding)
        self.proof()
        for row in self.manifest["windows"]:
            path = known_file(root,row["file"])
            if sha(path)!=row["sha256"]:
                raise ValueError("Changed native ring observation prefix")
            with np.load(path,allow_pickle=False) as raw:
                if any(len(raw[k])!=self.binding["interval"] for k in ("projections","probes")):
                    raise ValueError("Incomplete signed sample prefix")
                self.prefix[0].append(raw["projections"])
                self.prefix[1].append(raw["probes"])
                self.prefix[2][:] = list(raw["snapshots"])
                self.prefix[3][:] = raw["times"].tolist()
        self.start = self.manifest["end"]//stride

    def proof(self):
        first = self.manifest["windows"][0]
        report = json.loads(self.witness.read_bytes())
        if (report["source"]!=self.binding or report["step"]!=first["end"]
                or report["observations"]!=first["sha256"] or not report["direct"]
                or report["direct"]!=report["reloaded"]):
            raise ValueError("No matching GPU restart equivalence pilot")
        return sha(self.witness)

    def begin(self,initial):
        if not self.start:
            return initial
        # Accumulate completed native step scopes only. Each process retains
        # its own compilation, launch, wall time and hardware observations.
        restored = self.restore(initial,self.target)
        for row in self.manifest["windows"]:
            p = row["performance"]
            self.timer.step_s+=p["synchronized"]
            self.timer.event_s+=p["events"]
            self.timer.step_calls+=p["step_batches"]
        self.prev = self.counters()
        return restored

    def counters(self):
        t=self.timer
        if t.event_s is None:
            raise ValueError("Missing native clock during checkpoint")
        return t.step_s,t.event_s,t.step_calls

    def close_window(self,state,observations,advance,links):
        import jax
        step = int(state[0])
        n = self.binding["interval"]
        stride = self.binding["stride"]
        if not step or step%(stride*n) or step>=self.binding["samples"]*stride:
            return state
        trace,probe,frames,times = observations
        signed = dict(projections=np.concatenate(trace)[-n:],probes=np.concatenate(probe)[-n:],
                      snapshots=np.stack(frames),times=np.array(times))
        now = self.counters()
        wall,event,calls = [a-b for a,b in zip(now,self.prev)]
        self.prev = now
        self.save(state,signed,dict(steps=n*stride,synchronized=wall,events=event,
                  step_batches=calls,acquisition=self.timer.stage_id))
        validate(self.manifest,self.binding)
        print("checkpoint",step,"events",event,flush=True)
        if step==n*stride:
            # Run one extra batch outside timer.step(), then restore the saved
            # native state and let the main loop repeat the batch for scoring.
            t0=time.monotonic()
            ahead,direct=advance(state,links)
            jax.block_until_ready((ahead,direct))
            self.pilot=(signatures(ahead,direct),time.monotonic()-t0)
            state=self.restore(ahead,self.target)
        return state

    def confirm(self,state,signal,probe):
        if not hasattr(self,"pilot"):
            return
        direct,elapsed = self.pilot
        m = self.manifest
        durable_json(self.witness,dict(source=self.binding,step=m["end"],observations=m["windows"][0]["sha256"],
            state=m["state_sha256"],direct=direct,reloaded=signatures(state,(signal,probe)),
            extra_steps=self.binding["stride"]*self.binding["chunk"],pilot_wall_s=elapsed))
        self.proof()
        del self.pilot

    def report(self):
        return dict(resumed_at_sample=self.start,completed_windows=len(self.manifest["windows"]),
                    manifest=sha(self.file),pilot=self.proof(),
                    clock_scope="Main step timings include any restored windows. Process wall and compilation refer to the final process. Pilot overhead is outside step timing.")
