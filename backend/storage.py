"""WSL/Linux storage accounting and ownership of transient workbench files."""
from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import uuid

NAMESPACE = '.isophotonix-scratch-v1'
ATTRIBUTE = 'user.isophotonix.artifact-v1'
KINDS = ('temporary', 'builds')
FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _mount_id(fd):
    for line in Path(f'/proc/self/fdinfo/{fd}').read_text().splitlines():
        if line.startswith('mnt_id:'):
            return int(line.split()[1])
    raise OSError('Cannot establish filesystem mount identity.')


@contextmanager
def _namespace(state, *, create=False):
    """Pin every directory component. Never create a caller-specified data path."""
    state = Path(state).absolute()
    if '..' in state.parts:
        raise ValueError('The state path must be canonical.')
    fd = os.open('/', FLAGS)
    try:
        for part in state.parts[1:]:
            child = os.open(part, FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        if create:
            try:
                os.mkdir(NAMESPACE, 0o700, dir_fd=fd)
            except FileExistsError:
                pass
        child = os.open(NAMESPACE, FLAGS, dir_fd=fd)
        try:
            info = os.fstat(child)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077 or _mount_id(child) != _mount_id(fd):
                raise ValueError('Managed scratch must be a private, user-owned directory on the data mount.')
            yield child
        finally:
            os.close(child)
    finally:
        os.close(fd)


def _identity(name, info):
    return f'{name}/{info.st_dev}/{info.st_ino}'.encode('ascii')


def _same_entry(directory, name, opened):
    current = os.stat(name, dir_fd=directory, follow_symlinks=False)
    return os.path.samestat(current, opened) and current.st_nlink == 1


@contextmanager
def artifact(state, kind):
    """Hold an exclusive lease from creation through the last consumer."""
    if kind not in KINDS:
        raise ValueError('Unsupported scratch artifact.')
    name = f'{kind}-{uuid.uuid4().hex}'
    with _namespace(state, create=True) as directory:
        fcntl.flock(directory, fcntl.LOCK_EX)
        with os.fdopen(os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                               0o600, dir_fd=directory), 'w+b') as stream:
            fd = stream.fileno()
            opened = os.fstat(fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                os.setxattr(fd, ATTRIBUTE, _identity(name, opened))
                fcntl.flock(directory, fcntl.LOCK_UN)
                yield stream
            finally:
                fcntl.flock(directory, fcntl.LOCK_EX)
                if _same_entry(directory, name, opened):
                    os.unlink(name, dir_fd=directory)


def _inspect(directory, name, entry, kinds, apply):
    info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
        return
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        info = os.fstat(fd)
        if not _same_entry(directory, name, info) or _mount_id(fd) != _mount_id(directory):
            return
        try:
            mark = os.getxattr(fd, ATTRIBUTE)
        except OSError as e:
            if e.errno == errno.ENODATA:
                return
            raise
        if mark != _identity(name, info):
            return
        entry['allocated_bytes'] = info.st_blocks * 512
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            entry['status'] = 'active'
            return
        if entry['kind'] in kinds:
            entry['status'] = 'eligible'
            if apply:
                os.unlink(name, dir_fd=directory)
                entry['status'] = 'removed'
        else:
            entry['status'] = 'out-of-scope'
    finally:
        os.close(fd)


def plan(state, kinds=KINDS, *, apply=False):
    """Only files carrying an original inode-bound ownership record can be removed."""
    if set(kinds) - set(KINDS):
        raise ValueError('Unknown scratch scope.')
    root = Path(state).absolute() / NAMESPACE
    entries = []
    try:
        with _namespace(state) as directory:
            fcntl.flock(directory, fcntl.LOCK_EX)
            for name in sorted(os.listdir(directory)):
                entry = {'path': str(root/name), 'kind': None, 'allocated_bytes': 0, 'status': 'protected'}
                match = re.fullmatch(r'(temporary|builds)-[0-9a-f]{32}', name)
                if match:
                    entry['kind'] = match[1]
                    _inspect(directory, name, entry, kinds, apply)
                entries.append(entry)
    except FileNotFoundError:
        # Missing data or scratch is the normal fresh-install case. A changed
        # entry in an existing namespace must not masquerade as an empty plan.
        if root.exists() or root.is_symlink():
            raise
    return {'root': str(root), 'applied': apply, 'entries': entries,
            'eligible_bytes': sum(e['allocated_bytes'] for e in entries if e['status'] == 'eligible'),
            'removed_bytes': sum(e['allocated_bytes'] for e in entries if e['status'] == 'removed')}


def _directory_usage(fd):
    # Keep handles to the actual entries while testing mounts. Never follow links.
    mount = _mount_id(fd)
    seen = set()
    allocated = apparent = skipped = 0

    def walk(directory):
        nonlocal allocated, apparent, skipped
        info = os.fstat(directory)
        if info.st_ino in seen:
            return
        seen.add(info.st_ino)
        allocated += info.st_blocks * 512
        apparent += info.st_size
        for name in os.listdir(directory):
            try:
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(name, FLAGS, dir_fd=directory)
                    try:
                        if _mount_id(child) == mount:
                            walk(child)
                        else:
                            skipped += 1
                    finally:
                        os.close(child)
                elif info.st_ino not in seen:
                    seen.add(info.st_ino)
                    allocated += info.st_blocks * 512
                    apparent += info.st_size
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                skipped += 1
    walk(fd)
    return allocated, apparent, skipped


def usage(state):
    """Inspect fixed state scopes, including explicit counts of skipped entries."""
    state = Path(state).absolute()
    if '..' in state.parts or state.resolve(strict=False) != state:
        raise ValueError('Storage inspection requires a canonical state path.')
    try:
        state_fd = os.open(state, FLAGS)
    except FileNotFoundError:
        state_mount = None
    else:
        try:
            state_mount = _mount_id(state_fd)
        finally:
            os.close(state_fd)
    groups = []
    for name in ('runs', '.local', 'datasets', NAMESPACE):
        path = state/name
        allocated = apparent = skipped = 0
        try:
            fd = os.open(path, FLAGS)
        except FileNotFoundError:
            pass
        except (NotADirectoryError, PermissionError):
            skipped = 1
        else:
            try:
                if _mount_id(fd) == state_mount:
                    allocated, apparent, skipped = _directory_usage(fd)
                else:
                    skipped = 1
            finally:
                os.close(fd)
        groups.append(dict(name=name, path=str(path), allocated_bytes=allocated,
                           apparent_bytes=apparent, skipped_entries=skipped))
    return {'state_path': str(state), 'groups': groups, 'managed': plan(state)}


def add_cli(commands):
    usage_cmd = commands.add_parser('disk-usage', help='inspect run, runtime and scratch storage')
    clean = commands.add_parser('clean', help='preview or remove abandoned owned artifacts')
    cache = commands.add_parser('cache', help='inspect or prune managed scratch')
    cache.add_argument('operation', choices=('inspect', 'prune'))
    for cmd in (clean, cache):
        cmd.add_argument('--dry-run', action='store_true')
        cmd.add_argument('--temporary', action='store_true', help='abandoned export scratch')
        cmd.add_argument('--builds', action='store_true', help='abandoned reproducible program-build scratch')
    for cmd in (usage_cmd, clean, cache):
        cmd.add_argument('--data-dir', type=Path)


def storage_command(args, state):
    if args.command == 'disk-usage':
        result = usage(state)
    else:
        kinds = [kind for kind in KINDS if getattr(args, kind)]
        apply = bool(kinds and not args.dry_run and getattr(args, 'operation', 'prune') == 'prune')
        result = plan(state, kinds or KINDS, apply=apply)
    print(json.dumps(result, indent=2))
