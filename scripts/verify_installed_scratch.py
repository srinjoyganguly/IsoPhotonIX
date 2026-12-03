"""Verify the installed CLI's scoped cleanup against scratch created by its installed runtime."""
import json
import os
from pathlib import Path
import subprocess
import sys


def verify(state, launcher):
    from isophotonix._resources import activate_backend
    activate_backend()
    from backend.storage import artifact, NAMESPACE
    def command(*args):
        return json.loads(subprocess.check_output([str(launcher),*args,'--data-dir',str(state)],text=True))
    def abandoned(kind):
        child=os.fork()
        if child==0:
            try:
                with artifact(state,kind) as stream:
                    stream.write(b'abandoned acquisition scratch'*4096);stream.flush();os._exit(0)
            except BaseException:
                os._exit(2)
        assert os.waitpid(child,0)[1]==0
        return next((state/NAMESPACE).glob(kind+'-*'))
    scratch=abandoned('temporary');build=abandoned('builds')
    plain=state/NAMESPACE/'user-notes';plain.write_text('Keep local notes.')
    with artifact(state,'temporary') as live:
        live.write(b'open result export'*1024);live.flush()
        states=lambda report:sorted(e['status'] for e in report['entries'])
        preview=command('clean','--dry-run','--temporary')
        assert states(preview)==['active','eligible','out-of-scope','protected']
        assert scratch.exists() and build.exists() and plain.exists()
        assert states(command('cache','inspect','--temporary'))==states(preview)
        removed=command('clean','--temporary')
        assert states(removed)==['active','out-of-scope','protected','removed']
        assert not scratch.exists() and build.exists() and os.fstat(live.fileno()).st_nlink==1
        assert preview['eligible_bytes']==removed['removed_bytes']>0
    assert plain.read_text()=='Keep local notes.'
    final=command('cache','prune','--builds');assert states(final)==['protected','removed']
    assert not build.exists() and plain.exists()
    return {'dry_run_eligible_bytes':preview['eligible_bytes'],'removed_temporary_bytes':removed['removed_bytes'],
            'removed_build_bytes':final['removed_bytes'],'unrecognized_notes_preserved':True,'active_export_lease_preserved':True,
            'dry_run_statuses':states(preview),'final_statuses':states(final)}


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2]))))
