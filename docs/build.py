#!/usr/bin/env python3
"""
Builds the PyFock documentation.

    python3 docs/build.py               writes the site to docs/site
    python3 docs/build.py --serve       writes it and shows it on http://localhost:8000
    python3 docs/build.py --zip         writes docs/site.zip as well, to upload and unpack on the web server

Only the Python standard library is needed; PyFock itself does not have to be installed. docs/README.md describes
where the text of the pages is and how to add one.
"""

import argparse
import functools
import http.server
import shutil
import sys
import time
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS))

from docgen.site import Site    # noqa: E402  (needs the path above)

REPOSITORY = 'https://github.com/manassharma07/PyFock'


def main():
    parser = argparse.ArgumentParser(description='Builds the PyFock documentation.')
    parser.add_argument('--output', type=Path, default=DOCS / 'site', help='folder to write (default: docs/site)')
    parser.add_argument('--zip', action='store_true', help='also write the site as one zip file')
    parser.add_argument('--serve', action='store_true', help='show the site on a local web server')
    parser.add_argument('--port', type=int, default=8000, help='port of the local web server')
    options = parser.parse_args()

    start = time.perf_counter()
    site = Site(DOCS, options.output, REPOSITORY)
    problems = site.build()
    print(f'{len(site.pages)} pages written to {options.output} in {time.perf_counter() - start:.1f} s')
    if options.zip:
        print('Archive:', shutil.make_archive(str(options.output), 'zip', options.output))
    if problems:
        print(f'\n{len(problems)} problems:')
        for problem in problems:
            print('  ' + problem)
    if options.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(options.output))
        print(f'http://localhost:{options.port}  (stop with Ctrl+C)')
        try:
            http.server.ThreadingHTTPServer(('127.0.0.1', options.port), handler).serve_forever()
        except KeyboardInterrupt:
            pass
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
