"""Source fallback: install privately, then run the terminal console."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--install-only',action='store_true')
    parser.add_argument('--mac-vision',action='store_true')
    args=parser.parse_args()
    if not (3,11)<=sys.version_info[:2]<(3,13):
        raise RuntimeError('Please install Python 3.11 or 3.12, then launch ECHO again.')
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    env=root/'.echo-venv';python=env/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not python.exists():venv.EnvBuilder(with_pip=True).create(env)
    wheels=list((root/'wheels').glob('batch_color_standardizer-*.whl'))
    version=__import__('tomllib').loads((root/'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    probe=subprocess.run([str(python),'-c','import batch_color; print(batch_color.__version__)'],capture_output=True,text=True)
    if probe.returncode or probe.stdout.strip()!=version:
        subprocess.run([str(python),'-m','pip','install',str(wheels[0]) if len(wheels)==1 else str(root)],check=True)
    if args.mac_vision:
        if sys.platform!='darwin':raise RuntimeError('Mac Vision requires macOS.')
        subprocess.run(['/bin/zsh',str(root/'scripts/build_person_mask.sh')],check=True)
        subprocess.run(['/bin/zsh',str(root/'scripts/build_fast.sh')],check=True)
    helper=root/'tools/person_mask/bin/batch-color-person-mask'
    child_env=os.environ.copy()
    if helper.is_file():child_env['BATCH_COLOR_PERSON_MASK_BIN']=str(helper)
    for component in ('render','vision'):
        library=root/'tools/fast_render/bin'/f'libecho_{component}.dylib'
        if library.is_file():
            child_env.setdefault(f'ECHO_{component.upper()}_LIBRARY',str(library))
    subprocess.run([str(python),'-m','batch_color','doctor'],check=True,env=child_env)
    if not args.install_only:
        subprocess.run([str(python),str(root/'desktop/mac_console.py')],check=True,env=child_env)


if __name__=='__main__':
    try:main()
    except (OSError,RuntimeError,subprocess.SubprocessError) as error:
        print(f'\nECHO could not start: {error}\nSee START_HERE.md for setup instructions.',file=sys.stderr)
        raise SystemExit(1)
