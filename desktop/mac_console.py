"""Frozen command-line runner with its bundled native mask helper."""
import os
from pathlib import Path
import sys

if getattr(sys,'frozen',False):
    helper=Path(sys._MEIPASS)/'native/batch-color-person-mask'
    if helper.is_file():os.environ['BATCH_COLOR_PERSON_MASK_BIN']=str(helper)

try:
    if len(sys.argv)>1 and sys.argv[1]=='--cli':
        from batch_color.cli import main
        raise SystemExit(main(sys.argv[2:]))
    from batch_color.console import main
    main()
except (OSError,ValueError,RuntimeError) as error:
    print(f'\n无法完成：{error}',file=sys.stderr)
    raise SystemExit(1)
except (KeyboardInterrupt,EOFError):
    print('\n已停止。已完成的结果保留，原图不变。')
    raise SystemExit(130)
