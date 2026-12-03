"""Build public artifacts from a committed snapshot, never the working folder."""
from __future__ import annotations

import hashlib
import getpass
from io import BytesIO
import json
import platform
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def public_path(name):
    path=Path(name)
    if path.is_absolute() or '..' in path.parts or '__pycache__' in path.parts:return False
    if path.parts[0] in {'data','models','photoshop','build','dist','deliverables','.git','.venv','.echo-venv'}:
        return name=='models/README.md'
    if name.startswith('src/batch_color/photoshop/'):return False
    if name in {'docs/UPGRADE_PLAN_SKIN_PRECISION_20261101.md','tests/test_photoshop.py',
                'scripts/build_photoshop.py','scripts/repair_product_truth_edges.py',
                'scripts/verify_photoshop_photo.py','scripts/start_photoshop_bridge.command'}:return False
    if path.parts[0]=='assets':return name=='assets/readme-color-match-demo.jpg'
    return path.suffix.lower() in {'.py','.md','.txt','.toml','.json','.sh','.command','.bat','.swift','.example','.yml','.yaml'} or name in {'.gitignore','LICENSE'}


def main():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    raw=subprocess.check_output(['git','archive','--format=zip',commit],cwd=ROOT)
    with zipfile.ZipFile(BytesIO(raw)) as snapshot:
        files={i.filename:snapshot.read(i) for i in snapshot.infolist() if not i.is_dir() and public_path(i.filename)}
        modes={i.filename:(i.external_attr>>16)&0o777 for i in snapshot.infolist() if i.filename in files}
    version=tomllib.loads(files['pyproject.toml'].decode())['project']['version']
    required={'START_HERE.md','desktop/launch.py','desktop/mac_console.py','Start-ECHO.command',
              'src/batch_color/console.py','comfyui_echo/nodes.py','tools/person_mask/main.swift','LICENSE'}
    if not required<=files.keys():raise ValueError('Committed distribution files are missing')
    # Reject private identifiers before creating any public artifact.
    for name,data in files.items():
        if name.startswith('assets/'):continue
        patterns=(rb'/Users/[A-Za-z0-9_.-]+/',rb'C:\\Users\\[A-Za-z0-9_.-]+\\',
                  rb'wxid_[A-Za-z0-9]{6,}',rb'gh[pousr]_[A-Za-z0-9]{20,}',rb'-----BEGIN [A-Z ]*PRIVATE KEY-----')
        if any(re.search(p,data) for p in patterns) or getpass.getuser().casefold().encode() in data.lower():
            raise ValueError(f'Private marker in {name}')
    output=ROOT/'dist'/f'ECHO-{version}';output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='echo-release-') as temporary:
        source=Path(temporary)/'source';source.mkdir()
        for name,data in files.items():
            p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
            p.chmod(modes[name] or 0o644)
        subprocess.run([sys.executable,'-m','build','--wheel','--sdist','--no-isolation','--outdir',str(output)],cwd=source,check=True)
        if platform.system()!='Darwin':raise ValueError('Build the Mac terminal distribution on macOS')
        native=source/'native';native.mkdir()
        subprocess.run(['xcrun','swiftc','-O','-parse-as-library','-target',platform.machine()+'-apple-macos14.0',
                        str(source/'tools/person_mask/main.swift'),'-o',str(native/'batch-color-person-mask')],check=True)
        command=[sys.executable,'-m','PyInstaller','--noconfirm','--clean','--console','--onedir','--name','ECHO',
                 '--distpath',str(source/'frozen'),'--workpath',str(source/'freeze-work'),'--specpath',str(source),
                 '--paths',str(source/'src'),'--add-binary',str(native/'batch-color-person-mask')+':native',
                 '--add-data',str(source/'src/batch_color')+':batch_color',
                 '--copy-metadata','numpy','--copy-metadata','Pillow',
                 '--osx-bundle-identifier','org.echo.color.console']
        for module in ('tkinter','mediapipe','scipy','torch','transformers','cv2','pymatting','matplotlib'):
            command+=['--exclude-module',module]
        command.append(str(source/'desktop/mac_console.py'))
        subprocess.run(command,cwd=source,check=True)
        # ditto preserves the framework symlinks and executable modes in the Mac bundle.
        package=source/f'ECHO-{version}-Mac';package.mkdir()
        (package/'Start-ECHO.command').write_bytes(files['Start-ECHO.command']);(package/'Start-ECHO.command').chmod(0o755)
        (package/'START_HERE.md').write_bytes(files['START_HERE.md'])
        (package/'LICENSE').write_bytes(files['LICENSE'])
        (package/'docs').mkdir();(package/'docs/PRECISION_0.8.0.md').write_bytes(files['docs/PRECISION_0.8.0.md'])
        (source/'frozen/ECHO').rename(package/'engine')
        licenses=package/'licenses';licenses.mkdir()
        import importlib.metadata
        for dist in ('numpy','Pillow','pyinstaller'):
            distribution=importlib.metadata.distribution(dist)
            for item in distribution.files or []:
                if any(part.casefold() in {'licenses','license','copying'} for part in item.parts) or item.name.upper().startswith(('LICENSE','COPYING')):
                    path=distribution.locate_file(item)
                    if path.is_file():(licenses/(dist+'-'+item.name)).write_bytes(path.read_bytes())
        python_license=Path(sys.base_prefix)/'LICENSE.txt'
        if python_license.is_file():(licenses/'Python-LICENSE.txt').write_bytes(python_license.read_bytes())
        subprocess.run(['ditto','-c','-k','--keepParent',str(package),str(output/f'ECHO-{version}-Mac-{platform.machine()}.zip')],check=True)
    wheels=list(output.glob('*.whl'))
    if len(wheels)!=1:raise ValueError('Expected one built wheel')
    with zipfile.ZipFile(wheels[0]) as wheel:
        if 'batch_color/console.py' not in wheel.namelist() or any('/photoshop/' in n for n in wheel.namelist()):
            raise ValueError('Unexpected wheel contents')
    manifest={'version':version,'commit':commit,'files':{n:hashlib.sha256(d).hexdigest() for n,d in files.items()},
              'status':'review_required','contains_private_photos':False,'bundled_python':False}
    manifest_bytes=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    for kind in ('source',):
        path=output/f'ECHO-{version}-{kind}.zip'
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for name,data in files.items():
                info=zipfile.ZipInfo(f'ECHO-{version}/'+name);info.compress_type=zipfile.ZIP_DEFLATED
                info.external_attr=(0o100000|(modes[name] or 0o644))<<16
                archive.writestr(info,data)
            archive.writestr(f'ECHO-{version}/RELEASE-MANIFEST.json',manifest_bytes)
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:raise ValueError('Corrupt release archive')
    (output/'RELEASE-MANIFEST.json').write_bytes(manifest_bytes)
    sums=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(output.iterdir()) if p.is_file())
    (output/'SHA256SUMS.txt').write_text(sums,encoding='utf-8')
    print(output)


if __name__=='__main__':main()
