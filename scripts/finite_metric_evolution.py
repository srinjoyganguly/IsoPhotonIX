"""Checkpoint bounded intervals of native FDTDX propagation and add their measured CPU/CUDA durations."""
import numpy as np

from scripts.gpu_timing import StageTiming
from scripts.metric_native_checkpoint import Checkpoint


def advance(compiled,initial,target,metadata,coords,ends,directory,observe,compile_seconds,max_new_windows=None,duration=None):
    import jax
    import jax.numpy as jnp

    checkpoint=Checkpoint(directory,metadata,target,ends)
    # An interruption can occur after saving a window but before checking it.
    if checkpoint.manifest and hasattr(duration,"validate_resume"):
        duration.validate_resume(checkpoint)
    if checkpoint.manifest and target.platform=='gpu':
        # Restoring can transiently retain both the newly initialized and recorded dynamic fields.
        from scripts.finite_metric_admission import free_gpu
        arrays=initial[1]
        temporary=sum(v.size*v.dtype.itemsize for v in jax.tree.leaves((arrays.fields,arrays.detector_states)))/2**20
        if free_gpu()['free_mib']<1.2*temporary+1024:
            raise RuntimeError('CUDA restart is waiting for space for the verified dynamic field copy.')
    state=checkpoint.restore(initial,target)
    previous=int(state[0])
    new=0
    for end in ends:
        if checkpoint.manifest and checkpoint.manifest.get('settled'):
            break
        if end<=previous:
            continue
        timer=StageTiming(target)
        timer.compile_s=compile_seconds if new==0 else 0.
        timer.begin_steps()
        with timer.step():
            state=compiled(state,jnp.asarray(end,dtype=jnp.int32))
            jax.block_until_ready(state)
        timer.end_steps()
        if state[1].fields.E.device!=target or int(state[0])!=end:
            raise ValueError('Native propagation did not reach its registered device and step.')
        perf=timer.report(shape=metadata['half_y_shape'],steps=end-previous,dt_seconds=metadata['dt_seconds'],
             spacing_um=min(np.min(np.diff(coords[k])) for k in ('edges_x_um','edges_y_um','edges_z_um')),pml_cells=metadata['pml']['thickness_grid_minz'])
        checkpoint.save(state,observe(state),perf)
        previous=end
        new+=1
        print(f"Saved native step {end}/{ends[-1]} with {perf['synchronized_step_seconds']:.3f} s synchronized propagation.",flush=True)
        if duration is not None and duration.evaluate(checkpoint)['qualified']:
            checkpoint.mark_settled()
            break
        if max_new_windows is not None and new>=max_new_windows and end<ends[-1]:
            return None,None,checkpoint
    records=checkpoint.summaries()
    chunks=[r['performance'] for r in records]
    combined=dict(chunks[-1])
    total=checkpoint.manifest['end']
    for key in ('compile_seconds','synchronized_step_seconds','step_batches','stage_through_steps_seconds'):
        combined[key]=sum(r[key] for r in chunks)
    combined['cuda_event_elapsed_seconds']=(sum(r['cuda_event_elapsed_seconds'] for r in chunks)
          if all(r['cuda_event_elapsed_seconds'] is not None for r in chunks) else None)
    combined.update(steps=total,simulated_time_fs=total*metadata['dt_seconds']*1e15,
                    million_cell_steps_per_second=combined['cells']*total/(1e6*combined['synchronized_step_seconds']),
                    cumulative=True,measured_windows=records,resumed_after_step=int(initial[0]) if not records else
                    max((r['start'] for r in records if r['performance']['compile_seconds']>0),default=0))
    return checkpoint.all_fields(),combined,checkpoint
