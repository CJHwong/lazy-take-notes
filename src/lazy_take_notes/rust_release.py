"""The Rust build the launcher runs. `scripts/pin_rust_release.py <tag>` writes this file.

TAG None means no release is pinned: the launcher exits with the setup.sh line.
"""

TAG: str | None = 'v0.6.0'

# (platform.system(), platform.machine()) -> (release asset name, SHA-256 of the asset)
ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ('Darwin', 'arm64'): (
        'lazy-take-notes-arm64-macos.tar.gz',
        'da3a331ffe36ed1c46fc2dae9615e3c99d85ddecd8f5732d8bc862ddd275a0b6',
    ),
    ('Linux', 'aarch64'): (
        'lazy-take-notes-arm64-linux.tar.gz',
        '7e7983b55b764a3797acaa068b6a37350e6b4a6ac38dd23578ae027a84c07ba4',
    ),
    ('Linux', 'x86_64'): (
        'lazy-take-notes-x86_64-linux.tar.gz',
        '83109016b60fe8aac940ce14efac1cc19e2fc8dd27925d3232e765f81ff5c731',
    ),
    ('Windows', 'AMD64'): (
        'lazy-take-notes-x86_64-windows.zip',
        '7b13be7bddd483e4859457987e6ec6c2a627ebdeb531a6df0cc2ba3c0c5a2dfb',
    ),
}
