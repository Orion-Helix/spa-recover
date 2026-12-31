"""SPA Recover release entry point. All relative paths resolve against this file."""
import argparse
from pathlib import Path
import subprocess
import sys
import os

BASE=Path(__file__).resolve().parent

def execute(*args):
    print('> python',*args,flush=True)
    subprocess.run([sys.executable,'-u',*args],cwd=BASE,env=dict(os.environ,PYTHONUTF8='1'),check=True)

def main():
    parser=argparse.ArgumentParser(description='SPA Recover 3.8')
    parser.add_argument('command',nargs='?',default='summary',
        choices=['summary','verify','test','test-archive','report','train','offline','device'])
    parser.add_argument('--resume',action='store_true',help='continue a matching train or device run')
    args=parser.parse_args()
    if args.resume and args.command not in ('train','device'):parser.error('--resume is for train or device')
    resume=['--resume'] if args.resume else []
    if args.command=='summary':
        execute('summary.py')
        return
    if args.command=='test':
        execute('-m','unittest','test_public')
        return
    required = BASE/'runs'/'v37'/'diagnostic.json'
    if not required.is_file():
        parser.error('Local experiment artifacts required. See v38/README.md or use python spa.py summary.')
    if args.command=='verify':
        execute('v38/audit38.py')
    elif args.command=='test-archive':
        execute('v38/test38.py')
    elif args.command=='report':
        execute('v38/report38.py')
    elif args.command=='offline':
        execute('v38/eval38.py')
    elif args.command=='train':
        execute('v38/spec38.py')
        execute('v38/train38.py',*resume)
        execute('v38/prevent38.py')
        execute('v38/eval38.py')
    elif args.command=='device':
        # Launch and shutdown are explicit so this command never kills an existing AVD.
        execute('v38/live38.py',*resume)

if __name__=='__main__':main()
