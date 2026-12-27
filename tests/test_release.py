from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.build_release import MAC_FILES, local_mac_files, public_path


class ReleaseTests(unittest.TestCase):
    def test_private_data_and_experimental_plugin_are_never_packaged(self):
        for name in ('data/input/photo.png','data/cache/token.json','models/weights.pt',
                     'photoshop/uxp/panel.js','src/batch_color/photoshop/server.py',
                     'tools/debug.c','scripts/private.sh','tools/fast_render/bin/libecho_render.dylib',
                     '.echo-venv/bin/python','../secret.py','build/lib/batch_color/a.py',
                     'assets/readme-color-match-demo.jpg'):
            self.assertFalse(public_path(name),name)

    def test_launchers_and_existing_workflows_are_included(self):
        for name in ('desktop/launch.py','desktop/mac_console.py','START_HERE.md','Start-ECHO.command',
                     '__init__.py','comfyui_echo/nodes.py','requirements.txt',
                     'tools/fast_render.c','tools/fast_edge.c','scripts/build_fast.sh','tools/vision_alpha.swift',
                     'examples/ECHO_reference_match_workflow.json','tools/person_mask/main.swift'):
            self.assertTrue(public_path(name),name)

    def test_local_preview_excludes_untracked_code_and_rejects_linked_inputs(self):
        tracked = 'src/batch_color/cli.py\nsrc/batch_color/photoshop/server.py\n'
        with tempfile.TemporaryDirectory() as directory, patch(
            'scripts.build_release.subprocess.check_output', return_value=tracked
        ):
            root = Path(directory).resolve()
            for name in MAC_FILES | {'src/batch_color/cli.py', 'src/batch_color/private.py'}:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('stub')
            self.assertEqual(set(local_mac_files(root)), MAC_FILES | {'src/batch_color/cli.py'})
            script = root / 'src/batch_color/cli.py'
            script.unlink()
            script.symlink_to('private.py')
            with self.assertRaisesRegex(ValueError, 'linked'):
                local_mac_files(root)


if __name__=='__main__':unittest.main()
