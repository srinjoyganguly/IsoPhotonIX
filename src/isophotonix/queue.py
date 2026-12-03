"""Control the project study queue on a running loopback Studio service."""
import http.client
import json
from pathlib import Path
from urllib.parse import quote, urlencode


def add_commands(commands):
    group = commands.add_parser('queue', help='run a project study through the local persistent queue')
    actions = group.add_subparsers(dest='operation', required=True)
    submit = actions.add_parser('submit', help='schedule a saved project study')
    submit.add_argument('project', type=Path)
    submit.add_argument('--study', help='study ID, required when the project has multiple studies')
    submit.add_argument('--priority', choices=['high', 'normal', 'low'], default='normal')
    submit.add_argument('--after', action='append', default=[], metavar='JOB_ID', help='require a successful prior project run')
    status = actions.add_parser('status', help='show running and waiting jobs')
    cancel = actions.add_parser('cancel', help='cancel one waiting or running job')
    cancel.add_argument('job_id')
    for action in (submit, status, cancel):
        action.add_argument('--port', type=int, metavar='PORT', default=8000)
        action.add_argument('--json', action='store_true')


def call(method, path, port, document=None):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=90)
    try:
        body = json.dumps(document, allow_nan=False).encode() if document is not None else None
        connection.request(method, path, body=body, headers={'Content-Type':'application/json'} if body else {})
        response = connection.getresponse()
        data = json.loads(response.read(16*1024*1024+1))
        if not 200 <= response.status < 300:
            raise ValueError(f"Local Studio returned {response.status}: {data.get('detail', data)}")
        return data
    finally:
        connection.close()


def command(args):
    if not 1 <= args.port <= 65535:
        raise ValueError("Choose a local Studio port between 1 and 65535.")
    if args.operation == 'status':
        value = call('GET', '/api/queue', args.port)
        if not args.json:
            print(f"{len(value['jobs'])} waiting or running. Concurrent workers: {value['concurrent_workers']}.")
            for job in value['jobs']:
                print(f"{job['id']}  {job['status']}  {job['solver']}/{job['device']}  {job['priority']}  {job.get('waiting_for', '')}")
            return
    elif args.operation == 'cancel':
        value = call('POST', '/api/jobs/' + quote(args.job_id, safe='') + '/cancel', args.port)
    else:
        from .project import read_project
        project = read_project(args.project)
        study = args.study
        if study is None:
            if len(project.studies) != 1:
                raise ValueError('Choose an existing study with --study.')
            study = project.studies[0].id
        query = urlencode({'priority': args.priority, 'after': args.after}, doseq=True)
        value = call('POST', '/api/projects/' + quote(study, safe='') + '/queue?' + query, args.port, project.model_dump())
    print(json.dumps(value, indent=2) if args.json else f"{value['id']}  {value['status']}")
