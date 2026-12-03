import unittest
from scripts.build_release import public_path


class ReleaseTests(unittest.TestCase):
    def test_private_data_and_experimental_plugin_are_never_packaged(self):
        for name in ('data/input/photo.png','data/cache/token.json','models/weights.pt',
                     'photoshop/uxp/panel.js','src/batch_color/photoshop/server.py',
                     '.echo-venv/bin/python','../secret.py','build/lib/batch_color/a.py',
                     'assets/readme-color-match-demo.jpg'):
            self.assertFalse(public_path(name),name)

    def test_launchers_and_existing_workflows_are_included(self):
        for name in ('desktop/launch.py','desktop/mac_console.py','START_HERE.md','Start-ECHO.command',
                     '__init__.py','comfyui_echo/nodes.py','requirements.txt',
                     'examples/ECHO_reference_match_workflow.json','tools/person_mask/main.swift'):
            self.assertTrue(public_path(name),name)


if __name__=='__main__':unittest.main()
