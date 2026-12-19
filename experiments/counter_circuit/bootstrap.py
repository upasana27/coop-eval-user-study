"""Fetch a pinned backend and install the one new layout."""
import argparse
import ast
import shutil
import subprocess
from pathlib import Path
from .common import HERE, COMMIT, UPSTREAM, LAYOUT, backend_path


def install(backend):
    config = backend/'zsceval/overcooked_config.py'
    original = config.read_text()
    nodes = [n for n in ast.parse(original).body if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=='OLD_LAYOUTS' for t in n.targets)]
    if len(nodes)!=1 or not isinstance(nodes[0].value,ast.List):
        raise ValueError('Unexpected OLD_LAYOUTS format')
    node=nodes[0].value
    updated=original
    if LAYOUT not in ast.literal_eval(node):
        lines=original.splitlines(keepends=True)
        if lines[node.end_lineno-1].strip()!=']':
            raise ValueError('Unexpected OLD_LAYOUTS list closing bracket')
        lines.insert(node.end_lineno-1, '    "%s",\n' % LAYOUT)
        updated=''.join(lines)
    target=backend/'zsceval/envs/overcooked/overcooked_ai_py/data/layouts'/(LAYOUT+'.layout')
    source=HERE/'layouts'/(LAYOUT+'.layout')
    if target.exists() and target.read_bytes()!=source.read_bytes():
        raise ValueError('Existing layout differs: %s' % target)
    if updated!=original:
        config.write_text(updated)
    shutil.copyfile(source,target)


def verify(backend):
    head=subprocess.check_output(['git','-C',str(backend),'rev-parse','HEAD'],text=True).strip()
    if head!=COMMIT:
        raise ValueError('Backend HEAD is %s, expected %s' % (head,COMMIT))
    # Only our registration edit and untracked layout/cache files are permitted.
    changes=subprocess.check_output(['git','-C',str(backend),'diff','--name-only','HEAD'],text=True).splitlines()
    if set(changes)-{'zsceval/overcooked_config.py'}:
        raise ValueError('Backend has other tracked modifications: %s' % changes)
    if 'zsceval/overcooked_config.py' in changes:
        clean=subprocess.check_output(['git','-C',str(backend),'show','HEAD:zsceval/overcooked_config.py'],text=True)
        current=(backend/'zsceval/overcooked_config.py').read_text()
        if current.replace('    "%s",\n' % LAYOUT,'')!=clean:
            raise ValueError('Unexpected backend configuration changes')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',type=Path)
    args=parser.parse_args();backend=backend_path(args.backend)
    if not backend.exists():
        backend.mkdir(parents=True)
        subprocess.run(['git','init',str(backend)],check=True)
        subprocess.run(['git','-C',str(backend),'remote','add','origin',UPSTREAM],check=True)
        subprocess.run(['git','-C',str(backend),'fetch','--depth','1','origin',COMMIT],check=True)
        subprocess.run(['git','-C',str(backend),'checkout','--detach',COMMIT],check=True)
    verify(backend);install(backend)
    print('Pinned ZSC-Eval backend ready: %s' % backend)


if __name__=='__main__':
    main()
